"""Core session class for the MNE-RT.

This module provides :class:`RTStream`, the top-level object that
orchestrates LSL streaming, artifact rejection, feature extraction, and
real-time M/EEG signal processing, feature extraction, and visualisation.

Typical workflow
----------------
::

    nf = RTStream(subject_id="sub01", session="01",
                    subjects_dir="/data/subjects", montage="easycap-M1")
    nf.connect_to_lsl()
    nf.record_baseline(baseline_duration=120)
    nf.record_main(duration=600, modality=["sensor_power", "erd_ers"])

Classes
-------
RTStream
    Main session controller — inherits all feature-extraction methods from
    :class:`~mne_rt.modalities.ModalityMixin`.
"""

from __future__ import annotations

import datetime
import functools
import gc
import json
import math
import queue as _queue
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional, Sequence, Union
from warnings import warn

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne import (
    Report,
    compute_raw_covariance,
    write_cov,
    write_forward_solution,
    write_source_spaces,
)
from mne.channels import read_dig_captrak
from mne.io import RawArray
from mne.minimum_norm import (
    apply_inverse_raw,
    write_inverse_operator,
)
from mne_lsl.lsl import local_clock
from mne_lsl.player import PlayerLSL as Player
from mne_lsl.stream import StreamLSL as Stream
from scipy.signal import sosfilt, sosfilt_zi

from mne_rt import _record_options
from mne_rt._logging import logger, set_log_level, verbose
from mne_rt._montage import builtin_montage
from mne_rt._naming import MODALITY_SEP, osc_address_name, parse_modality, split_modality
from mne_rt._stats import (
    discounted_welford,
    discounted_welford_seed,
    discounted_welford_std,
    zscore,
)
from mne_rt.combiners import GeometricMeanCombiner, ZScoredNormCombiner
from mne_rt.decoding import RTDecode
from mne_rt.modalities import EdgeValues, ModalityMixin
from mne_rt.protocols._utils import evaluate_protocol, judged_threshold, needs_two_values
from mne_rt.tools import (
    _compute_inv_operator,
    create_blink_template,
    get_params,
)
from mne_rt.tools.adaptive_gedai import AdaptiveMultibandGEDAIDenoiser, _CausalGEDAIWindow
from mne_rt.tools.asr import ASRDenoiser
from mne_rt.tools.bids_io import _build_bids_stem, describe_nf_columns, write_nf_beh_tsv
from mne_rt.tools.gedai import GEDAIDenoiser
from mne_rt.tools.lms import AdaptiveLMSFilter
from mne_rt.tools.maxwell import RTMaxwellFilter
from mne_rt.tools.orica import ORICA
from mne_rt.viz._brain_data import N_ICO5, to_display

if TYPE_CHECKING:  # the viewers need Qt: imported where record_main opens them
    from mne_rt.viz import (
        BrainPlot,
        ConnectivityPlot,
        NFPlot,
        OperatorPanel,
        PSDPlot,
        RawPlot,
        SpectrogramPlot,
        TopomapPlot,
    )

# The report's axis labels come from the same tables the live NF window uses, so
# the two cannot describe the same modality differently.
from mne_rt.viz._labels import _label_for, _unit_for
from mne_rt.viz._layout import tile_windows
from mne_rt.viz._pacing import LoadShedder

_PKG_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _PKG_DIR.parent.parent  # src/mne_rt → src → repo root
# The modalities whose value comes from connection pairs (show_connectivity).
_CONNECTIVITY_MODALITIES = frozenset(
    {
        "sensor_connectivity",
        "source_connectivity",
        "connectivity_ratio",
        "sensor_graph",
        "source_graph",
    }
)


def _edge_snapshot(value: EdgeValues, t: float) -> dict:
    """A connectivity value's pairs, as plain data for the viewer's thread."""
    return {
        "time": float(t),
        "value": float(value),
        "edges": value.edges.copy(),
        "labels": value.labels,
        "metric": value.metric,
        "signed": value.signed,
        "space": value.space,
        "nodes": value.nodes,
        "sides": value.sides,
    }


# How long record_main waits, past the end of a run, for the acquisition thread
# to stop before it saves the session without it.
_ACQ_STOP_TIMEOUT = 10.0
# The windows a SessionMonitor serves for each feature's trace.
_MONITOR_RECENT = 120
# How long a baseline waits for a stream that has stopped sending samples.
_BASELINE_GRACE = 10.0
# At most this many baseline windows, and this many seconds in all, give the
# features' reference: enough for a mean and spread, and a bounded wait at the end.
_BASELINE_REF_WINDOWS = 60
_BASELINE_REF_SECONDS = 5.0

# How many times faster than real time the in-memory streams, and sessions on
# them, run. Always 1 in use; the test suite raises it (the `fast_clock` fixture).
_SPEED = 1.0
_CLOCK_ORIGIN = 0.0


def _clock() -> float:
    """The in-memory streams' clock: LSL's ``local_clock``, ``_SPEED`` times faster."""
    return _CLOCK_ORIGIN + (local_clock() - _CLOCK_ORIGIN) * _SPEED


def _sleep(seconds: float) -> None:
    """Sleep ``seconds`` on the in-memory streams' clock."""
    time.sleep(seconds / _SPEED)


def _frees_its_windows(func):
    """Free the windows a session opened as soon as it returns.

    Closed, they stay alive in reference cycles until the cyclic garbage
    collector runs, at a moment of its choosing: inside a later session's
    event loop, or on the stream's own thread, where freeing a Qt widget
    crashes (segfaults in ``app.exec()`` on CI). Collected here, they are
    freed on the main thread, outside any event loop.
    """

    @functools.wraps(func)
    def wrapper(self, *args, **kwargs):
        self._opened_windows = False
        try:
            return func(self, *args, **kwargs)
        except BaseException as exc:
            if self._opened_windows:
                # Its traceback holds record_main's frame, and so the windows:
                # cleared, they can be collected below.
                tb = exc.__traceback__
                while tb is not None:
                    if tb.tb_frame.f_code is func.__code__:
                        tb.tb_frame.clear()
                        break
                    tb = tb.tb_next
            raise
        finally:
            if self._opened_windows and threading.current_thread() is threading.main_thread():
                _free_closed_windows()
            self._opened_windows = False

    return wrapper


def _free_closed_windows() -> None:
    """Collect closed windows, and run the deletions Qt deferred."""
    from qtpy.QtCore import QCoreApplication, QEvent

    t0 = time.perf_counter()
    gc.collect()
    if QCoreApplication.instance() is not None:
        # Outside an event loop, processEvents() leaves deferred deletions queued
        # for the next one: a later session's.
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        QCoreApplication.processEvents()
    logger.debug("Freed the session's windows in %.0f ms.", (time.perf_counter() - t0) * 1e3)


_OPEN_ATTEMPT = 4.0  # s; a mock stream opens in about 1-2 s


def _connect_own_stream(make, timeout: float, **connect_kwargs):
    """Connect to a stream this session's mock player publishes, within ``timeout``.

    liblsl can leave an inlet's opening hanging (about one in five here) while a
    new inlet opens at once. The player is known to be running, so an attempt
    that hangs is given up for a fresh one until the time runs out.
    """
    deadline = time.monotonic() + timeout
    while True:
        stream = make()
        left = deadline - time.monotonic()
        try:
            stream.connect(timeout=max(0.1, min(left, _OPEN_ATTEMPT)), **connect_kwargs)
            return stream
        except (TimeoutError, RuntimeError) as err:
            # Not found yet (mne-lsl's RuntimeError) is waited for as a hang is.
            if isinstance(err, RuntimeError) and "0 were found" not in str(err):
                raise
            if deadline - time.monotonic() <= 0.5:
                raise
            logger.debug("Opening %r failed (%s); trying again.", stream.name, err)
            # Destroyed before the next opens: while a hung inlet lives, a new one
            # hangs too. mne-lsl's own destructor, safe to call twice.
            inlet = getattr(stream, "_inlet", None)
            if inlet is not None:
                try:
                    inlet._del()
                except Exception:
                    logger.debug("Destroying a hung inlet failed.", exc_info=True)
        del stream
        gc.collect()


def _wait_until_visible(name: str, source_id: str, timeout: float) -> None:
    """Wait until a stream can be resolved, at most ``timeout`` seconds.

    LSL's multicast takes a moment to start, and a player to advertise: about
    a second, often less. A fixed 3 s sleep made every mock connection take 3 s.
    """
    from mne_lsl.lsl import resolve_streams

    # Every stream, filtered here: by name and source_id in resolve_streams,
    # another stream sharing one of them (the player's annotations share its
    # source_id) can fill the scan and hide this one.
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        for info in resolve_streams(timeout=0.2):
            if info.name == name and info.source_id == source_id:
                return
    logger.debug("Stream %r not visible after %.1f s; connecting anyway.", name, timeout)


def _combiner_parts(combiner, values: dict, mods: list) -> Optional[list]:
    """``combiner.contributions(values)`` as one part per modality, in order,
    or ``None``: what NFPlot draws under the combined trace. A part no
    modality has (an intercept) is left to NFPlot, as the trace's remainder."""
    contributions = getattr(combiner, "contributions", None)
    if contributions is None:  # a combiner not derived from FeatureCombiner
        return None
    try:
        parts = contributions(values)
        if parts is None:
            return None
        return [float(parts.get(m, 0.0)) for m in mods]
    except Exception:  # user code: the feedback must go on without the parts
        logger.debug("%s.contributions() failed.", type(combiner).__name__, exc_info=True)
        return None


def _session_timing(stream) -> tuple:
    """The ``(now, sleep)`` a session on ``stream`` runs on.

    The in-memory streams' clock for an :class:`ArrayStream`; LSL's for a real
    stream, which stamps its samples on it, so a sped-up clock cannot reach it.
    """
    if isinstance(stream, ArrayStream):
        return _clock, _sleep
    return local_clock, time.sleep


class _MarkerReader:
    """Reads each marker of a marker stream once, in time order.

    A stream's ``get_data`` returns its whole buffer every time; the high-water
    mark (a timestamp, and how many markers at it were already read) is what
    stops a marker being read twice. Equal timestamps are legitimate (a pushed
    chunk, or the ``monotize`` flag), so they are told apart by count.
    """

    def __init__(self, stream: Any, ch: int, labels: dict, one_hot: bool = False) -> None:
        self.stream = stream
        self.ch = int(ch)
        self.labels = dict(labels)
        # An annotations stream (mne-lsl's player): one channel per description,
        # non-zero on the one a marker stands for; its code is that channel + 1.
        self.one_hot = one_hot
        self.hwm = 0.0  # 0.0 also skips the buffer's zero-fill
        self.hwm_n = 0
        self.start_time: Optional[float] = None  # of the marker mark_start() returns
        # An annotation's condition ends at onset + duration; other markers run
        # until the next one.
        self.ends: dict = {}
        self.start_end = np.inf
        self._warned_failed = False
        self._warned_overflow = False

    def label(self, code: int) -> str:
        """The condition a code stands for; an unlabelled code is its own label."""
        return self.labels.get(code, str(code))

    def mark_start(self) -> Optional[str]:
        """Skip every marker already in the buffer; return the last one's label.

        That label is the condition running as a run starts, so a paradigm that
        announced the block before the run began is not treated as silent.
        """
        last = None
        for ts, code in self.poll(check_overflow=False):
            last, self.start_time = self.label(code), ts
            self.start_end = self.end_of((ts, code))
        return last

    def end_of(self, marker: tuple) -> float:
        """When the condition a ``(timestamp, code)`` marker started ends."""
        return self.ends.get(marker, np.inf)

    def poll(self, check_overflow: bool = True) -> list:
        """The markers that arrived since the last call, as ``(timestamp, code)``."""
        if self.stream is None:
            return []
        try:
            # Before get_data, which resets the counter to zero.
            n_new = int(getattr(self.stream, "n_new_samples", 0))
            mdata, mts = self.stream.get_data()
        except Exception:
            # A raise here would end the caller's acquisition loop.
            if not self._warned_failed:
                self._warned_failed = True
                logger.warning(
                    "Reading the marker stream failed; continuing without markers.",
                    exc_info=True,
                )
            return []
        if check_overflow and n_new >= mts.size and mts.size and not self._warned_overflow:
            self._warned_overflow = True
            logger.warning(
                "The marker buffer (%d) filled between polls, so markers were "
                "overwritten before they could be read. Increase `bufsize` on "
                "connect_marker_stream().",
                mts.size,
            )
        mark, seen_at_mark = self.hwm, self.hwm_n
        n_at_mark = 0
        new = []
        for i in range(mts.size):
            ts = float(mts[i])
            if ts <= 0.0 or ts < mark:  # preallocated, never written; or read
                continue
            if ts == mark:
                n_at_mark += 1
                if n_at_mark <= seen_at_mark:
                    continue
            if self.one_hot:
                # Channels left out of the labels (BAD_, EDGE) are not conditions.
                hot = [h for h in np.flatnonzero(mdata[:, i]) if h + 1 in self.labels]
                if not hot:
                    continue
                code = int(hot[0]) + 1
                if mdata[hot[0], i] > 0:  # the duration; -1 when it has none
                    self.ends[(ts, code)] = ts + float(mdata[hot[0], i])
            else:
                code = int(round(float(mdata[self.ch, i])))
            new.append((ts, code))
            if ts > self.hwm:
                self.hwm, self.hwm_n = ts, 1
            elif ts == self.hwm:
                self.hwm_n += 1
        return new


def _version_tuple(version: str) -> tuple:
    """``"1.9.0rc1"`` as ``(1, 9, 0)``."""
    import re

    return tuple(int(p) for p in re.findall(r"\d+", version)[:3])


# Start of the name of the stream a mock player publishes; its annotations
# stream is "<name>-annotations", with the same source_id.
_MOCK_STREAM_NAME = "MNE-RT-mock"
# Annotations that mark the data, not a condition: MNE's bad spans and edges.
_NOT_CONDITIONS = ("BAD", "EDGE")

#: dsi2lsl inputs that are not scalp EEG: trigger, auxiliary and ear-reference channels.
_DSI_CHANNEL_TYPES = {
    "TRG": "stim",
    "X1": "misc",
    "X2": "misc",
    "X3": "misc",
    "A1": "misc",
    "A2": "misc",
}


def _setup_dsi_channels(stream: Any) -> None:
    """Make a Wearable Sensing DSI stream (from ``dsi2lsl``) usable by MNE.

    ``dsi2lsl`` names every channel after its reference, e.g.
    ``"O1-A1/2-A2/2"``, which matches no montage, and declares its trigger and
    auxiliary inputs as EEG. Strip the reference suffix and retype those
    inputs, so a standard montage applies and ``pick_types="eeg"`` keeps only
    scalp channels.
    """
    names = list(stream.info["ch_names"])
    mapping = {ch: ch.split("-", 1)[0] for ch in names if "-" in ch}
    renamed = [mapping.get(ch, ch) for ch in names]
    if mapping:
        if len(set(renamed)) != len(renamed):
            raise RuntimeError(
                "Cannot strip the DSI reference suffix: the plain channel names "
                f"would not be unique ({names})."
            )
        stream.rename_channels(mapping)
    types = {
        ch: _DSI_CHANNEL_TYPES[ch.upper()] for ch in renamed if ch.upper() in _DSI_CHANNEL_TYPES
    }
    if types:
        # TRG goes from V to no unit; that is the point of the retype.
        stream.set_channel_types(types, on_unit_change="ignore")


def _si_scale(info: Any) -> Optional[np.ndarray]:
    """Per-channel factor taking a stream's declared units to SI, or None.

    LSL outlets may declare µV, mV, …, and mne-lsl records that in ``unit_mul``
    but leaves the samples as sent. Everything downstream — artifact
    thresholds, feature scales, saved FIF files — assumes SI units.
    """
    mul = np.array([ch["unit_mul"] for ch in info["chs"]], dtype=float)
    return 10.0**mul if np.any(mul) else None


def _find_signal_stream(timeout: float) -> dict:
    """``name`` and ``source_id`` of the only regular-rate LSL stream around.

    Irregular-rate streams are left out: they are marker outlets (PsychoPy,
    a paradigm), which commonly run next to the EEG and are never what a
    connection without an identifier means.
    """
    from mne_lsl.lsl import resolve_streams

    # Polled in short scans, since without an identifier liblsl waits the whole
    # of each one: the first scan that finds a stream ends the wait, and an
    # outlet started a few seconds late is still found within `timeout`.
    deadline = local_clock() + timeout
    while True:
        found = [s for s in resolve_streams(timeout=1.0) if s.sfreq > 0]
        if found or local_clock() >= deadline:
            break
    if len(found) != 1:
        listed = ", ".join(f"{s.name!r} ({s.stype})" for s in found) or "none"
        raise RuntimeError(
            f"Expected one LSL signal stream on the network, found {len(found)}: "
            f"{listed}. Pass `stream_name` or `stream_source_id` to choose one."
        )
    return {"name": found[0].name, "source_id": found[0].source_id}


def _brain_source_values(
    kernel: np.ndarray,
    window: np.ndarray,
    band: Optional[tuple[float, float]],
    sfreq: float,
    sos_cache: dict,
) -> tuple[np.ndarray, float]:
    """One value per source for the brain display, scaled to its 98th percentile.

    Source power in ``band``, or with ``None`` the mean amplitude
    (activation). ``kernel`` is the inverse as a matrix (see
    ``RTStream._brain_kernel``); filters are cached in ``sos_cache`` by band.
    Returned with the scale they were divided by, which the parcels' time
    courses multiply back.
    """
    from scipy.signal import butter, sosfiltfilt

    if band is not None:
        sos = sos_cache.get(band)
        if sos is None:
            hi = min(band[1], 0.99 * sfreq / 2)  # below Nyquist
            if band[0] >= hi:
                raise ValueError(
                    f"The brain display's band {band} Hz is above what a {sfreq:g} Hz "
                    "recording holds; choose a lower one."
                )
            sos = sos_cache[band] = butter(
                4, (band[0], hi), btype="bandpass", fs=sfreq, output="sos"
            )
        # Padding capped to the window, as MNE's IIR filter did: the default
        # (27 samples here) is longer than a very short window.
        padlen = min(3 * (2 * len(sos) + 1), window.shape[1] - 1)
        window = sosfiltfilt(sos, window, axis=1, padlen=padlen)
    src = kernel @ window  # (n_sources, n_times): the inverse, in one product
    vals = np.mean(src**2, axis=1) if band is not None else np.abs(src.mean(axis=1))
    # Relative to the 98th percentile, so the display's clim [0, 0.6] gives
    # spatial contrast. Over finite values only: one NaN made every value NaN,
    # through the percentile.
    finite = vals[np.isfinite(vals)]
    scale = float(np.percentile(finite, 98)) if finite.size else 0.0
    if scale <= 0:
        return vals, 1.0
    return vals / scale, scale


def _make_demo_raw_fif(
    sfreq: float = 256.0,
    duration: float = 300.0,
    n_channels: int = 64,
) -> Path:
    """Generate a synthetic 64-ch EEG FIF file for mock LSL streaming.

    Used as the default mock source when the bundled BrainVision sample file
    is not present (i.e. non-editable installs).  The file is written to a
    temporary directory and its path returned.
    """
    import tempfile

    import mne

    montage = mne.channels.make_standard_montage("biosemi64")
    info = mne.create_info(
        ch_names=montage.ch_names[:n_channels],
        sfreq=sfreq,
        ch_types="eeg",
    )
    info.set_montage(montage)

    rng = np.random.default_rng(42)
    n_samples = int(duration * sfreq)
    t = np.arange(n_samples) / sfreq
    # Alpha (~10 Hz) + broadband noise
    alpha = 1e-6 * np.sin(2 * np.pi * 10.0 * t)
    data = rng.standard_normal((n_channels, n_samples)) * 5e-7 + alpha

    raw = mne.io.RawArray(data, info, verbose=False)
    tmp_dir = Path(tempfile.mkdtemp(prefix="ant_mock_"))
    fif_path = tmp_dir / "demo-raw.fif"
    raw.save(fif_path, overwrite=True, verbose=False)
    return fif_path


_BASELINE_ID = "mne-rt baseline "


def _baseline_id(raw) -> Optional[str]:
    """The id record_baseline gave this baseline, ``None`` for one set by hand."""
    desc = (raw.info.get("description") or "") if raw is not None else ""
    return desc[len(_BASELINE_ID) :] if desc.startswith(_BASELINE_ID) else None


def _notch_band(freq: float) -> tuple[float, float]:
    """A notch as StreamLSL.notch_filter designs it: a band-stop of width f / 200
    plus a 1 Hz transition, as ``(l_freq, h_freq)`` with ``l_freq > h_freq``."""
    return (freq + freq / 400 + 0.5, freq - freq / 400 - 0.5)


def _filter_causal(data: np.ndarray, sfreq: float, bands: list) -> np.ndarray:
    """``data`` (channels, times) through each ``(l_freq, h_freq)`` in turn, as
    StreamLSL.filter does: 4th-order Butterworth, forward only, each started at
    the data's level so it opens without a step."""
    start = data[:, : max(1, int(0.1 * sfreq))].mean(axis=1)
    for l_freq, h_freq in bands:
        if l_freq is None and h_freq is None:
            continue
        sos = mne.filter.create_filter(
            None,
            sfreq,
            l_freq,
            h_freq,
            method="iir",
            iir_params=dict(order=4, ftype="butter", output="sos"),
            phase="forward",
            verbose=False,
        )["sos"]
        zi = sosfilt_zi(sos)[:, np.newaxis, :] * start[np.newaxis, :, np.newaxis]
        data, _ = sosfilt(sos, data, zi=zi, axis=-1)
        start = data[:, : max(1, int(0.1 * sfreq))].mean(axis=1)
    return data


class ArrayStream:
    """Simulate a live LSL stream from an in-memory numpy array.

    Duck-types the subset of :class:`mne_lsl.stream.StreamLSL`'s public
    interface that :class:`RTStream` relies on (``get_data``,
    ``n_new_samples``, ``connected``, ``info``, ``disconnect``, ``pick``,
    ``filter``, ``notch_filter``, ``set_montage``, ``set_meas_date``), so an
    :class:`RTStream` session can be driven by a plain numpy array instead of
    live hardware or a recorded file replayed over LSL. Returned by
    :meth:`RTStream.connect_to_array` — not normally instantiated directly.

    Parameters
    ----------
    data : array of shape (n_channels, n_samples)
        The full recording to stream.
    info : mne.Info
        Channel/sampling-rate metadata; ``info["nchan"]`` must equal
        ``data.shape[0]``.
    bufsize : float, default 3.0
        Ring-buffer size in seconds, mirroring ``StreamLSL(bufsize=...)``.
    chunk_size : int, default 10
        Number of samples released into the buffer per acquisition tick,
        mirroring :class:`mne_lsl.player.PlayerLSL`'s ``chunk_size``.
    n_repeat : int | float, default 1
        Number of times to loop over ``data`` once exhausted. Use
        ``np.inf`` for an open-ended session.

    Notes
    -----
    :meth:`filter` and :meth:`notch_filter` filter the whole array at once, but
    causally, with the filters :class:`mne_lsl.stream.StreamLSL` applies to a
    live stream (4th-order Butterworth, forward only): a simulated session has
    the delay a live one has. If called while already streaming (as
    :meth:`~mne_rt.RTStream.record_main` does), samples already pushed into
    the ring buffer stay unfiltered until they age out — the buffer is fully
    refreshed, and the transient gone, within one ``bufsize`` window.

    .. versionchanged:: 1.4.0
       Causal, as a live stream's; the array was filtered zero-phase before.

    If ``n_repeat`` is exhausted before the caller stops requesting data,
    streaming simply stops advancing: :attr:`n_new_samples` stays at 0 and
    :meth:`get_data` keeps returning the final buffered window.

    See Also
    --------
    MarkerArrayStream : The marker-side equivalent.
    RTStream.connect_to_array : Builds, connects and attaches one of these.

    Examples
    --------
    A session usually makes one through :meth:`RTStream.connect_to_array`.
    Used directly, it reads like a live stream:

    >>> import mne, numpy as np
    >>> info = mne.create_info(8, 250.0, "eeg")
    >>> stream = ArrayStream(np.random.randn(8, 2500) * 1e-5, info).connect()
    >>> data, ts = stream.get_data(winsize=1.0)  # the last second
    >>> data.shape
    (8, 250)
    >>> stream.disconnect()
    """

    def __init__(
        self,
        data: np.ndarray,
        info: mne.Info,
        *,
        bufsize: float = 3.0,
        chunk_size: int = 10,
        n_repeat: Union[int, float] = 1,
    ) -> None:
        self._source = np.ascontiguousarray(data, dtype=np.float64)
        self._info = info.copy()
        self._bufsize = bufsize
        self._chunk_size = chunk_size
        self._n_repeat = n_repeat

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._connected = False
        self._buffer = np.empty((0, 0))
        self._timestamps = np.empty(0)
        self._last_sample_timestamp: Optional[float] = None
        self._n_new_samples = 0

    def __repr__(self) -> str:
        state = "connected" if self._connected else "disconnected"
        return f"<ArrayStream | {self._info['nchan']} channels, {state}>"

    # Connection lifecycle

    def connect(self) -> "ArrayStream":
        """Start streaming the array in real time, from its first sample.

        The buffer starts filled with zeros, as a live stream's does, and is
        refilled by ``chunk_size`` samples at the array's sampling rate.
        Connecting again restarts from the first sample.

        Returns
        -------
        self : ArrayStream
        """
        if self._connected:
            self.disconnect()
        sfreq = self._info["sfreq"]
        n_buf = max(1, int(np.ceil(self._bufsize * sfreq)))
        self._buffer = np.zeros((self._info["nchan"], n_buf))
        self._timestamps = np.zeros(n_buf)
        self._last_sample_timestamp = None
        self._n_new_samples = 0
        self._stop_event.clear()
        self._connected = True
        self._thread = threading.Thread(target=self._stream_loop, daemon=True)
        self._thread.start()
        return self

    def disconnect(self) -> "ArrayStream":
        """Stop streaming. :meth:`get_data` and :attr:`info` refuse until reconnected.

        Returns
        -------
        self : ArrayStream
        """
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._connected = False
        return self

    @property
    def connected(self) -> bool:
        """Whether the stream is streaming."""
        return self._connected

    @property
    def info(self) -> mne.Info:
        """The stream's :class:`mne.Info`, a copy of the one given; only while connected."""
        if not self._connected:
            raise RuntimeError(
                "The stream information is available once connected. "
                "Please connect to the stream first."
            )
        return self._info

    @property
    def n_new_samples(self) -> int:
        """Number of new samples available since the last :meth:`get_data` call."""
        return self._n_new_samples

    # Acquisition thread

    def _stream_loop(self) -> None:
        sfreq = self._info["sfreq"]
        n_total = self._source.shape[1]
        cursor = 0
        n_done = 0
        started = _clock()
        emitted = 0
        while not self._stop_event.is_set():
            with self._lock:
                source = self._source
            end = min(cursor + self._chunk_size, n_total)
            chunk = source[:, cursor:end]
            self._push(chunk)
            emitted += chunk.shape[1]
            cursor = end
            if cursor >= n_total:
                n_done += 1
                if n_done >= self._n_repeat:
                    break
                cursor = 0
            self._stop_event.wait(max(0.0, started + emitted / sfreq - _clock()) / _SPEED)

    def _push(self, chunk: np.ndarray) -> None:
        k = chunk.shape[1]
        if k == 0:
            return
        # LSL's clock, not time.time: LSL timestamps, and so window onsets, use it,
        # and the two clocks are ~1.8e9 s apart.
        now = _clock()
        with self._lock:
            sfreq = self._info["sfreq"]
            first = (
                now - (k - 1) / sfreq
                if self._last_sample_timestamp is None
                else self._last_sample_timestamp + 1 / sfreq
            )
            timestamps = first + np.arange(k) / sfreq
            self._last_sample_timestamp = float(timestamps[-1])
            n_buf = self._buffer.shape[1]
            if k >= n_buf:
                self._buffer[:] = chunk[:, -n_buf:]
                self._timestamps[:] = timestamps[-n_buf:]
            else:
                self._buffer[:, :-k] = self._buffer[:, k:]
                self._buffer[:, -k:] = chunk
                self._timestamps[:-k] = self._timestamps[k:]
                self._timestamps[-k:] = timestamps
            self._n_new_samples = min(self._n_new_samples + k, n_buf)

    # Data access

    def get_data(
        self,
        winsize: Optional[float] = None,
        picks: Optional[Union[str, list]] = None,
        exclude: Union[str, list, tuple] = "bads",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Retrieve the latest data from the buffer.

        Mirrors :meth:`mne_lsl.stream.StreamLSL.get_data`: resets
        :attr:`n_new_samples` to 0 on every call.

        Parameters
        ----------
        winsize : float | None, default None
            How much to return, in seconds, from the newest sample back.
            ``None`` returns the whole buffer (``bufsize`` seconds).
        picks : str | list | None, default None
            Channels to return: names, indices, or channel types such as
            ``"eeg"``. ``None`` returns all of them, less ``exclude``.
        exclude : "bads" | list of str, default "bads"
            Channel names to leave out; ``"bads"`` leaves out
            ``info["bads"]``.

        Returns
        -------
        data : ndarray, shape (n_channels, n_samples)
            The samples, oldest first. Before the buffer has filled, its
            start is zeros.
        timestamps : ndarray, shape (n_samples,)
            Each sample's time on the LSL clock
            (:func:`mne_lsl.lsl.local_clock`); 0 where no sample arrived yet.
        """
        if not self._connected:
            raise RuntimeError(
                "The Stream is not connected. Please connect to the stream before "
                "retrieving data from the buffer."
            )
        sfreq = self._info["sfreq"]
        idx = self._resolve_picks(picks, exclude)
        with self._lock:
            n_buf = self._buffer.shape[1]
            n_samples = n_buf if winsize is None else min(n_buf, int(np.ceil(winsize * sfreq)))
            data = self._buffer[idx, -n_samples:].copy()
            ts = self._timestamps[-n_samples:].copy()
            self._n_new_samples = 0
        return data, ts

    def _resolve_picks(self, picks: Any, exclude: Any = ()) -> np.ndarray:
        ch_names = self._info["ch_names"]
        exclude_names = set(self._info["bads"]) if exclude == "bads" else set(exclude or ())
        if picks is None:
            return np.array(
                [i for i, ch in enumerate(ch_names) if ch not in exclude_names], dtype=int
            )
        if isinstance(picks, (str, int, np.integer)):
            picks = [picks]
        idx: list[int] = []
        for p in picks:
            if isinstance(p, str) and p in ch_names:
                if p not in exclude_names:
                    idx.append(ch_names.index(p))
            elif isinstance(p, str):
                idx.extend(mne.pick_types(self._info, exclude=exclude, **{p: True}).tolist())
            else:
                idx.append(int(p))
        return np.array(idx, dtype=int)

    # In-place channel / signal operations

    def set_montage(self, montage: Any, on_missing: str = "warn") -> "ArrayStream":
        """Set the channel positions, as :meth:`mne.Info.set_montage` does.

        Parameters
        ----------
        montage : str | mne.channels.DigMontage | None
            A built-in montage's name (e.g. ``"standard_1020"``), a montage,
            or ``None`` to remove the positions.
        on_missing : "raise" | "warn" | "ignore", default "warn"
            What to do when channels have no position in the montage.

        Returns
        -------
        self : ArrayStream
        """
        self._info.set_montage(montage, on_missing=on_missing, verbose=False)
        return self

    def set_meas_date(self, meas_date: Any) -> "ArrayStream":
        """Set the measurement date, as :meth:`mne.Info.set_meas_date` does.

        Parameters
        ----------
        meas_date : datetime.datetime | float | tuple | None
            The date, in UTC; ``None`` removes it.

        Returns
        -------
        self : ArrayStream
        """
        self._info.set_meas_date(meas_date)
        return self

    def pick(self, picks: Any = None, exclude: Any = ()) -> "ArrayStream":
        """Keep only some channels, in place.

        Only before :meth:`connect`: a stream's channel count cannot change
        while it streams.

        Parameters
        ----------
        picks : str | list | None, default None
            Channels to keep: names, indices, or channel types such as
            ``"eeg"``. ``None`` keeps all of them, less ``exclude``.
        exclude : "bads" | list of str, default ()
            Channel names to drop as well; ``"bads"`` drops ``info["bads"]``.

        Returns
        -------
        self : ArrayStream
        """
        if self._connected:
            raise RuntimeError("pick() must be called before connect().")
        idx = self._resolve_picks(picks, exclude)
        self._source = self._source[idx]
        self._info = mne.pick_info(self._info, idx, copy=True, verbose=False)
        return self

    def filter(self, l_freq: Optional[float], h_freq: Optional[float]) -> "ArrayStream":
        """Filter the whole array causally, as :meth:`mne_lsl.stream.StreamLSL.filter` does.

        A 4th-order Butterworth, forward only (see Notes of the class).

        Parameters
        ----------
        l_freq : float | None
            Low cut-off in Hz; ``None`` for a low-pass.
        h_freq : float | None
            High cut-off in Hz; ``None`` for a high-pass.

        Returns
        -------
        self : ArrayStream
        """
        # Outside the lock: the acquisition thread waits only for the swap.
        filtered = _filter_causal(self._source, self._info["sfreq"], [(l_freq, h_freq)])
        with self._lock:
            self._source = filtered
        return self

    def notch_filter(self, freqs: Union[float, list]) -> "ArrayStream":
        """Notch the whole array causally, as :meth:`mne_lsl.stream.StreamLSL.notch_filter` does.

        Parameters
        ----------
        freqs : float | list of float
            The frequencies to remove, in Hz, e.g. ``[50, 100]``.

        Returns
        -------
        self : ArrayStream
        """
        bands = [_notch_band(float(f)) for f in np.atleast_1d(freqs)]
        filtered = _filter_causal(self._source, self._info["sfreq"], bands)
        with self._lock:
            self._source = filtered
        return self


class MarkerArrayStream:
    """Replay a fixed schedule of event markers as an irregular LSL-like stream.

    The marker counterpart to :class:`ArrayStream`: it stands in for the LSL
    outlet a stimulus program such as PsychoPy publishes, so a gated
    neurofeedback session can be driven and tested without any LSL networking.
    Returned by :meth:`RTStream.connect_marker_array`.

    :class:`ArrayStream` cannot serve here. A marker stream is *irregularly*
    sampled (``sfreq == 0``), and that class assumes a rate throughout: its
    replay thread divides by ``sfreq``, its ring buffer is sized
    ``ceil(bufsize * sfreq)`` samples, and ``get_data`` would ask for
    ``ceil(winsize * sfreq) == 0`` samples and return the entire buffer through
    a ``[-0:]`` slice.

    Timestamps come from :func:`~mne_lsl.lsl.local_clock`, the same clock the
    acquisition loop reads window onsets on, so a marker and a window can be
    compared directly.

    .. versionadded:: 1.2.0

    Parameters
    ----------
    codes : array-like of int
        Marker codes to publish, in order.
    onsets : array-like of float
        When to publish each code, in seconds after :meth:`connect`.  Must be
        the same length as ``codes`` and non-decreasing.
    bufsize : int, default 200
        Ring-buffer size, in markers.  Irregular streams are buffered by count,
        not by duration.
    ch_name : str, default "markers"
        Name of the single marker channel.

    See Also
    --------
    ArrayStream : The signal-side equivalent.
    RTStream.connect_marker_array : Attaches one of these to a session.
    RTStream.connect_marker_stream : The live LSL equivalent.

    Examples
    --------
    A session usually makes one through :meth:`RTStream.connect_marker_array`.
    Used directly, it publishes its codes at their onsets:

    >>> import time
    >>> markers = MarkerArrayStream([1, 2], [0.1, 0.2]).connect()
    >>> time.sleep(0.5)
    >>> codes, ts = markers.get_data(winsize=2)  # the last two markers
    >>> codes.ravel().tolist()
    [1.0, 2.0]
    >>> markers.disconnect()
    """

    def __init__(
        self,
        codes,
        onsets,
        *,
        bufsize: int = 200,
        ch_name: str = "markers",
    ) -> None:
        codes = np.asarray(codes, dtype=np.int64).ravel()
        onsets = np.asarray(onsets, dtype=np.float64).ravel()
        if codes.size != onsets.size:
            raise ValueError(
                f"`codes` and `onsets` must be the same length; got {codes.size} and {onsets.size}."
            )
        if np.any(np.diff(onsets) < 0):
            raise ValueError("`onsets` must be non-decreasing.")
        if bufsize <= 0:
            raise ValueError(
                f"`bufsize` is a number of markers and must be positive; got {bufsize}."
            )

        self._codes = codes
        self._onsets = onsets
        self._bufsize = int(bufsize)
        self._ch_name = str(ch_name)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._connected = False
        # Preallocated like mne-lsl's own ring buffers, zeros included: a
        # timestamp of 0.0 marks a slot no marker has reached yet.
        self._buffer = np.zeros((self._bufsize, 1))
        self._timestamps = np.zeros(self._bufsize)
        self._n_new_samples = 0

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<MarkerArrayStream | {self._codes.size} markers | connected={self._connected}>"

    # Connection

    def connect(self, acquisition_delay: float = 0.005) -> "MarkerArrayStream":
        """Start publishing the schedule, its onsets counted from now.

        Does nothing if already publishing.

        Parameters
        ----------
        acquisition_delay : float, default 0.005
            Unused: taken so the call matches
            :meth:`mne_lsl.stream.StreamLSL.connect`.

        Returns
        -------
        self : MarkerArrayStream
        """
        if self._connected:
            return self
        with self._lock:
            self._buffer = np.zeros((self._bufsize, 1))
            self._timestamps = np.zeros(self._bufsize)
            self._n_new_samples = 0
        self._stop_event.clear()
        self._connected = True
        self._thread = threading.Thread(target=self._stream_loop, daemon=True)
        self._thread.start()
        return self

    def disconnect(self) -> "MarkerArrayStream":
        """Stop publishing; a later :meth:`connect` starts the schedule again.

        Returns
        -------
        self : MarkerArrayStream
        """
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._connected = False
        return self

    @property
    def connected(self) -> bool:
        """Whether the stream is publishing."""
        return self._connected

    @property
    def info(self) -> dict:
        """Minimal stream description, mirroring the keys read off a real stream."""
        return {"nchan": 1, "sfreq": 0.0, "ch_names": [self._ch_name]}

    @property
    def n_new_samples(self) -> int:
        """Markers pushed since the last :meth:`get_data` call."""
        return self._n_new_samples

    # Publishing

    def _stream_loop(self) -> None:
        t0 = _clock()
        i = 0
        while not self._stop_event.is_set() and i < self._codes.size:
            if _clock() - t0 >= self._onsets[i]:
                self._push(int(self._codes[i]))
                i += 1
                continue
            time.sleep(0.002)

    def _push(self, code: int) -> None:
        """Append one marker to the ring buffer, stamped on the LSL clock."""
        now = _clock()
        with self._lock:
            self._buffer[:-1] = self._buffer[1:]
            self._buffer[-1, 0] = code
            self._timestamps[:-1] = self._timestamps[1:]
            self._timestamps[-1] = now
            self._n_new_samples = min(self._n_new_samples + 1, self._bufsize)

    # Reading

    def get_data(
        self,
        winsize: Optional[int] = None,
        picks: Optional[Union[str, list]] = None,
        exclude: Union[str, list, tuple] = "bads",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Retrieve the latest markers from the buffer.

        Mirrors :meth:`mne_lsl.stream.StreamLSL.get_data` on an irregularly
        sampled stream: ``winsize`` is a number of samples rather than a
        duration, ``None`` returns the whole buffer, and
        :attr:`n_new_samples` is reset on every call.

        Parameters
        ----------
        winsize : int | None, default None
            How many markers to return, from the newest back. ``None``
            returns the whole buffer (``bufsize`` markers).
        picks, exclude
            Unused: the stream has one channel. Taken so the call matches
            :meth:`mne_lsl.stream.StreamLSL.get_data`.

        Returns
        -------
        data : ndarray, shape (1, n_markers)
            The codes, oldest first, as floats. Slots no marker has reached
            yet are 0.
        timestamps : ndarray, shape (n_markers,)
            Each marker's time on the LSL clock
            (:func:`mne_lsl.lsl.local_clock`); 0 for an empty slot.
        """
        if not self._connected:
            raise RuntimeError(
                "The Stream is not connected. Please connect to the stream before "
                "retrieving data from the buffer."
            )
        with self._lock:
            n = self._bufsize if winsize is None else min(self._bufsize, max(0, int(winsize)))
            data = self._buffer[self._bufsize - n :, :].T.copy()
            ts = self._timestamps[self._bufsize - n :].copy()
            self._n_new_samples = 0
        return data, ts


class _FreshSamples:
    """A stream's samples once each, as they arrive, from the first read on.

    By the stream's own count of new samples, not by timestamp: jitter in the
    timestamps, a clock that goes back, and the zeros of a buffer not yet
    filled change nothing. Each read takes the window's last ``n_new``
    samples; what arrived beyond the window was missed, and is counted.
    """

    def __init__(self, nf, winsize: float) -> None:
        self._nf, self._winsize = nf, winsize
        self.missed = 0
        nf._read_new(winsize)  # what is there already came before the call

    def read(self) -> tuple[np.ndarray, np.ndarray]:
        data, ts, n_new = self._nf._read_new(self._winsize)
        k = min(int(n_new), data.shape[1])
        self.missed += int(n_new) - k
        return data[:, data.shape[1] - k :], np.asarray(ts)[len(ts) - k :]


def _protocol_for(entry, condition):
    """The protocol judging a window: a per-condition dict picks the window's, or None."""
    return entry.get(condition) if isinstance(entry, dict) else entry


def _matching_verdicts(nf) -> dict:
    """Each feature's rewarded flags, where they match its saved magnitudes.

    ``reward_data`` set by hand after a session leaves the session's flags behind:
    they then describe other windows, and are left out.
    """
    reward = getattr(nf, "reward_data", {}) or {}
    return {
        m: v
        for m, v in (getattr(nf, "rewarded_data", {}) or {}).items()
        if m in reward and len(v) == len(reward[m])
    }


class RTStream(ModalityMixin):
    """A real-time M/EEG session: connection, baseline, feedback loop and saving.

    Orchestrates LSL streaming, optional artifact rejection, parallel
    feature extraction, and real-time visualisation for a complete
    neurofeedback session.  Inherits all feature-extraction methods from
    :class:`~mne_rt.modalities.ModalityMixin`.

    Parameters
    ----------
    subject_id : str
        Unique subject identifier (non-empty string).  Used as the BIDS
        subject label (e.g. ``"sub01"`` → folder ``sub-sub01/``).
    session : str
        BIDS session label (e.g. ``"01"``, ``"pre"``, ``"week1"``).  Used
        to name output files and directories following the BIDS convention
        ``sub-<ID>_ses-<session>_task-<task>``.
    subjects_dir : str
        Root directory that holds one sub-folder per subject.
    montage : str | None
        EEG montage — a MNE built-in name (e.g. ``"easycap-M1"``), a
        path to a ``.bvct`` CapTrak file, or ``None`` for MEG.
    data_type : {"eeg", "meg"}, default "eeg"
        Recording modality.  Controls channel selection and forward model.
    mri : bool, default False
        If ``True``, individual MRI anatomy is used for source localisation
        instead of the ``fsaverage`` template.
    subject_fs_id : str, default "fsaverage"
        FreeSurfer subject identifier.  Use ``"fsaverage"`` for template-
        based source localisation.
    subjects_fs_dir : str | None, default None
        FreeSurfer subjects directory.  Required when
        ``subject_fs_id != "fsaverage"``. The brain viewer draws the
        ``fsaverage`` found here, or MNE's without one.
    source_space : {"surface", "volume"}, default "surface"
        Geometry of the source space built by
        :meth:`compute_inv_operator`.  ``"surface"`` is the cortical-surface
        model used historically.  ``"volume"`` builds a volumetric grid, which
        is required for **subcortical** ROIs (hippocampus, amygdala,
        thalamus) — these do not exist on the cortical surface at all.
    source_atlas : str | None, default None
        Atlas used to resolve ROI names.  ``None`` selects a sensible default
        for ``source_space``: ``"aparc"`` (a surface annotation) for
        ``"surface"``, and ``"aparc+aseg"`` (a volumetric ``.mgz``) for
        ``"volume"``.  Note ``aparc+aseg`` contains cortical parcels *and*
        subcortical structures, so one volume source space covers both.
    source_pos : float, default 5.0
        Grid spacing in mm for a volumetric source space.
    bandpass_freq : tuple(float, float) | None, default None
        Online band-pass filter applied to the LSL stream before feature
        extraction, as ``(l_freq, h_freq)`` in Hz.  ``None`` disables
        band-pass filtering.  Example: ``(1.0, 40.0)`` for a standard
        EEG band-pass.
    notch_freq : float | sequence of float | None, default None
        One or more frequencies (Hz) to suppress with an IIR notch filter,
        stored as a list. ``None`` disables notch filtering.  Example: ``50``
        or ``[50, 100]`` for 50 Hz power-line interference and its harmonic.
    artifact_correction : {False, "lms", "orica", "gedai", "asr", "maxwell"}, default False
        Real-time artifact correction strategy applied sample-by-sample
        inside the acquisition loop.

        * ``False``       — no correction
        * ``"lms"``       — adaptive LMS regression on a frontal reference
          channel; fast and lightweight (EEG only).
          (:class:`~mne_rt.tools.AdaptiveLMSFilter`)
        * ``"orica"``     — online recursive ICA; blind source separation
          with continuous weight updates.
          (:class:`~mne_rt.tools.ORICA`)
        * ``"gedai"``     — generalised eigendecomposition artefact
          isolation; call :meth:`fit_gedai` after :meth:`record_baseline`.
          (:class:`~mne_rt.tools.GEDAIDenoiser` or, with
          ``fit_gedai(multiband=True)``,
          :class:`~mne_rt.tools.AdaptiveMultibandGEDAIDenoiser`)
        * ``"asr"``       — Artifact Subspace Reconstruction; call
          :meth:`fit_asr` after :meth:`record_baseline`.
          (:class:`~mne_rt.tools.ASRDenoiser`)
        * ``"maxwell"``   — Signal Space Separation / tSSS for MEG;
          call :meth:`fit_maxwell` before :meth:`record_main` (MEG only).
        * ``"cwl"``       — regress explicit carbon-wire-loop/reference channels;
          call :meth:`fit_cwl` after :meth:`record_baseline`. This is not MRI
          gradient or ECG/pulse correction.
          (:class:`~mne_rt.tools.RTMaxwellFilter`)

    save_nf_signal : bool, default True
        Save extracted feature time-series as JSON.
    config_file : str | None, default None
        Path to a YAML configuration file.  ``None`` uses the bundled
        default (``config_methods.yml``).
    verbose : bool | str | None, default None
        Verbosity level.  Mirrors MNE's convention:
        ``True``/``"INFO"`` → informational, ``False``/``"WARNING"`` →
        warnings only, ``"DEBUG"`` → all messages.

    Raises
    ------
    ValueError
        If any constructor argument fails validation.

    See Also
    --------
    mne_rt.modalities.ModalityMixin : All supported NF feature methods.
    mne_rt.viz.NFPlot : Scrolling real-time NF signal display.
    mne_rt.viz.RawPlot : Scrolling raw M/EEG channel viewer (bad-channel / bad-segment marking).
    mne_rt.viz.EpochPlot : Scrolling raw viewer with trigger/epoch overlays.
    mne_rt.viz.BrainPlot : 3D brain activation display.

    Attributes
    ----------
    rec_info : mne.Info
        The connected stream's channels, rate and bad channels, set by the
        ``connect_*`` methods.
    raw_baseline : mne.io.Raw | None
        The baseline from :meth:`record_baseline`, which the modalities,
        protocols and artifact corrections are fitted on.
    decoder : RTDecode | None
        The decoder the ``decode`` modality uses, from :meth:`set_decoder` or
        :meth:`fit_decoder`.
    calibration_epochs : mne.EpochsArray
        The labelled epochs of the last :meth:`record_calibration`.
    decoder_cv : dict | None
        After :meth:`fit_decoder`: the decoder's cross-validated
        ``"accuracy"``, its ``"std"``, the ``"chance"`` level and the
        ``"n_epochs"`` per class; ``None`` when not cross-validated.
    nf_data : dict of str to list of float
        After :meth:`record_main`: each modality's value per window, NaN for a
        window that was rejected or could not be computed. The combined trace,
        if any, is under its ``combined_name``.
    reward_data : dict of str to list of float
        Per modality with a protocol: the reward magnitude per window, ``0.0``
        when not rewarded.
    rewarded_data : dict of str to list of bool
        Per modality with a protocol: whether each window was rewarded, apart
        from its magnitude (a rewarded window can have magnitude ``0.0``).
    threshold_data : dict of str to list of float
        Per modality with a protocol: the threshold each window was judged
        against, NaN where the protocol has none (warm-up, no threshold).
    snr_data : list of float
        The signal-to-noise ratio of each window in dB, when
        ``track={"snr": ...}``; empty otherwise.
    window_onsets, window_durations : list of float
        Each window's start on the stream's clock and its length, in seconds.
        :meth:`save` writes the onsets relative to the session's start.
    window_conditions : list of str | None
        With a marker stream: the condition each window ended in, the label
        of the latest marker (from ``marker_id``, or its code as text);
        ``None`` before the first marker or once a marker's duration has
        ended. Empty without a marker stream.
    window_marker_counts : list of int
        With a marker stream: how many markers arrived during each window.
    window_gated, window_paused, window_rejected, window_artifact : list of int
        Per window, 1 when it was outside ``gate_conditions``, paused by the
        operator, rejected as a bad window, or flagged by the artifact-rate
        check; 0 otherwise. Each is empty when what it records was off: no
        marker stream, no ``"operator"`` viewer, ``track`` without
        ``"bad_windows"`` or without ``"artifact_rate"``.
    n_total_windows, n_gated_windows, n_paused_windows, n_rejected_windows : int
        How many windows the run had, and how many of each kind above.
    artifact_rate : float
        The fraction of windows flagged by the artifact-rate check.
    bad_window_rate : float | None
        The fraction of windows rejected, or ``None`` when bad windows were
        not tracked.
    bad_channels_found : dict of str to int | None
        Channels that looked bad during the run, each with the window it was
        first seen in; ``None`` when bad channels were not tracked.
    markers : list of tuple of (float, int)
        Every marker of the run: its time on the stream's clock and its code.
    operator_events : list of tuple of (float, str, str)
        What the operator did in the operator panel: the time, the kind
        (``"pause"``, ``"resume"``, ``"mark"``, ``"note"`` or ``"end"``) and
        the mark's label or the note's text.
    latencies : dict of str to list of float
        With ``estimate_delays=True``: ``"sample_to_read"`` and
        ``"sample_to_output"``, how old each window's newest sample was when
        it was read and when its outputs had been sent, in seconds.
    acq_delays, artifact_delays : list of float
        With ``estimate_delays=True``: the time each window spent in
        acquisition and in artifact correction, in seconds.
    method_delays : dict of str to list of float
        With ``estimate_delays=True``: the time each modality took per window,
        in seconds.
    run_history : list of dict
        One entry per run of this session that ended normally with a
        protocol: its ``"label"`` and its ``"reward_rate"`` per modality with
        a protocol. The next run's NFPlot shows them beside its own.
    block_results, block_nf_data : list of dict
        After :meth:`run_blocks`: each block's results and feature values.

    Notes
    -----
    The acquisition loop runs in a background thread; the viewers refresh
    from timers on the Qt main thread and read from queues, so drawing never
    blocks acquisition.

    Examples
    --------
    A session on a simulated recording, as it would run on an LSL stream
    (:meth:`connect_to_lsl` in place of :meth:`connect_to_array`)::

        from mne_rt import RTStream, ZScoreProtocol

        nf = RTStream("sub01", session="01", subjects_dir="data",
                      montage="easycap-M1", bandpass_freq=(1.0, 40.0))
        nf.connect_to_array(data, info)
        nf.record_baseline(baseline_duration=60)
        nf.record_main(
            duration=300,
            modality="sensor_power",
            protocol=ZScoreProtocol(zscore_threshold=1.0),
            viewers=["nf", "raw"],
        )
        nf.nf_data["sensor_power"]       # the value of each window
        nf.rewarded_data["sensor_power"]  # whether each window was rewarded
        nf.create_report()

    .. versionadded:: 1.0.0
    """

    _VALID_ARTIFACT_METHODS = {False, "orica", "lms", "gedai", "asr", "maxwell", "cwl"}
    _VALID_DATA_TYPES = {"eeg", "meg"}

    _SENSOR_POWER_SCALE: dict[str, float] = {"eeg": 1e-12, "meg": 1e-24}

    def __init__(
        self,
        subject_id: str,
        session: str,
        subjects_dir: str,
        montage: Optional[str],
        data_type: str = "eeg",
        mri: bool = False,
        subject_fs_id: str = "fsaverage",
        subjects_fs_dir: Optional[str] = None,
        source_space: str = "surface",
        source_atlas: Optional[str] = None,
        source_pos: float = 5.0,
        bandpass_freq: Optional[tuple] = None,
        notch_freq: Union[float, list, None] = None,
        artifact_correction: Union[bool, str] = False,
        save_nf_signal: bool = True,
        config_file: Optional[str] = None,
        verbose: Union[bool, str, None] = None,
    ) -> None:
        if not subject_id or not isinstance(subject_id, str):
            raise ValueError("`subject_id` must be a non-empty string.")
        if not session or not isinstance(session, str):
            raise ValueError("`session` must be a non-empty string (BIDS session label).")
        if data_type not in self._VALID_DATA_TYPES:
            raise ValueError(
                f"`data_type` must be one of {self._VALID_DATA_TYPES}, got {data_type!r}."
            )
        if montage is not None and not (montage.endswith(".bvct") and Path(montage).is_file()):
            # Either name of a montage MNE 1.13 renamed, as this MNE calls it.
            builtin = builtin_montage(montage)
            if builtin is None:
                raise ValueError(
                    "`montage` must be a built-in name, a valid '.bvct' path, or None."
                )
            montage = builtin
        if not isinstance(mri, bool):
            raise ValueError("`mri` must be a boolean.")
        if not subject_fs_id or not isinstance(subject_fs_id, str):
            raise ValueError("`subject_fs_id` must be a non-empty string.")
        if subjects_fs_dir is not None and not Path(subjects_fs_dir).is_dir():
            raise ValueError("`subjects_fs_dir` must be None or an existing directory.")
        if source_space not in ("surface", "volume"):
            raise ValueError(f"`source_space` must be 'surface' or 'volume', got {source_space!r}.")
        if not isinstance(source_pos, (int, float)) or source_pos <= 0:
            raise ValueError("`source_pos` must be a positive number (grid spacing in mm).")
        if source_atlas is None:
            # A volume source space needs a volumetric atlas; the surface
            # default ("aparc") is an annot and has no .mgz counterpart.
            source_atlas = "aparc+aseg" if source_space == "volume" else "aparc"
        if bandpass_freq is not None:
            if (
                not (hasattr(bandpass_freq, "__len__") and len(bandpass_freq) == 2)
                or not all(isinstance(f, (int, float)) and f > 0 for f in bandpass_freq)
                or bandpass_freq[0] >= bandpass_freq[1]
            ):
                raise ValueError(
                    "`bandpass_freq` must be a (l_freq, h_freq) tuple with 0 < l_freq < h_freq."
                )
        if notch_freq is not None:
            try:
                notch_freq = [float(f) for f in np.atleast_1d(notch_freq)]
            except (TypeError, ValueError):
                notch_freq = []
            if not notch_freq or not all(np.isfinite(f) and f > 0 for f in notch_freq):
                raise ValueError(
                    "`notch_freq` must be a positive float or a sequence of positive floats."
                )
        if artifact_correction not in self._VALID_ARTIFACT_METHODS:
            raise ValueError(
                f"`artifact_correction` must be one of "
                f"{self._VALID_ARTIFACT_METHODS}, got {artifact_correction!r}."
            )
        if artifact_correction in {"lms", "cwl"} and data_type == "meg":
            raise ValueError(
                f"{artifact_correction.upper()} artifact correction is only supported for EEG."
            )
        if artifact_correction == "maxwell" and data_type != "meg":
            raise ValueError("Maxwell filtering is only supported for MEG data.")
        if not isinstance(save_nf_signal, bool):
            raise ValueError("`save_nf_signal` must be a boolean.")

        if config_file is None:
            # The packaged copy; in a source tree without pip install, the repo root's.
            _bundled = _PKG_DIR / "config_methods.yml"
            config = _bundled if _bundled.is_file() else _REPO_ROOT / "config_methods.yml"
        elif config_file.endswith(".yml") and Path(config_file).is_file():
            config = Path(config_file)
        else:
            raise ValueError("`config_file` must be None or a valid .yml file path.")

        self.subject_id = subject_id
        self.session = session
        self.subjects_dir = subjects_dir
        self.montage = montage
        self.data_type = data_type
        self.mri = mri
        self.subject_fs_id = subject_fs_id
        self.subjects_fs_dir = subjects_fs_dir
        self.source_space = source_space
        self.source_atlas = source_atlas
        self.source_pos = source_pos
        self.src = None
        self.data_cov = None
        self.bandpass_freq = bandpass_freq
        self.notch_freq = notch_freq
        self.artifact_correction = artifact_correction
        self.save_nf_signal = save_nf_signal
        self.config_file = config
        self.verbose = verbose
        self.subject_dir = Path(subjects_dir) / f"sub-{subject_id}" / f"ses-{session}"
        #: One entry per record_main call, oldest first: ``{"label": str,
        #: "reward_rate": {modality: float}}``, each rate from 0 to 1 over the
        #: windows its protocol evaluated. NFPlot's history shows them by the
        #: current run.
        self.run_history: list[dict] = []

        set_log_level(verbose)

    # LSL connection

    def _teardown_session_streams(self) -> None:
        """Disconnect the acquisition stream, if one is connected."""
        if hasattr(self, "stream") and getattr(self.stream, "connected", False):
            self.stream.disconnect()
        # mne-lsl empties the filter chain on disconnect: a stream reconnected by
        # hand starts unfiltered.
        self._filters_applied = False

    def _teardown_existing_stream(self) -> None:
        """Disconnect any previously-connected stream/mock player, if present."""
        # Timestamped against the signal stream: kept, it would match markers to
        # another recording.
        self._disconnect(announce=True)
        # The torn-down stream's, which connect_marker_stream's clocksync check reads.
        self._processing_flags = None

    def _acquired_info(self, use_picks: bool = True) -> Any:
        """``rec_info`` restricted to :meth:`_acquired_ch_names`."""
        names = self._acquired_ch_names(use_picks=use_picks)
        if names == list(self.rec_info["ch_names"]):
            return self.rec_info
        keep = [self.rec_info["ch_names"].index(ch) for ch in names]
        return mne.pick_info(self.rec_info, keep, verbose=False)

    def _finalize_stream(self, stream: Any) -> None:
        """Store the connected stream and expose its public methods on self."""
        self.stream = stream
        # A fresh stream carries no filters, whatever the last one had.
        self._filters_applied = False
        # See connect_to_lsl; an in-memory array is taken to be in SI units.
        self._si_scale = None
        self._si_rows: dict = {}
        self.sfreq = stream.info["sfreq"]
        self.rec_info = stream.info
        self.rec_info["subject_info"] = {"his_id": self.subject_id}

        for name in dir(self.stream):
            if not name.startswith("__"):
                attr = getattr(self.stream, name)
                if callable(attr):
                    setattr(self, name, attr)

    @verbose
    def connect_to_lsl(
        self,
        chunk_size: int = 10,
        mock_lsl: bool = False,
        fname: Optional[str] = None,
        n_repeat: Union[int, float] = np.inf,
        bufsize_baseline: Optional[int] = None,
        bufsize_main: int = 3,
        acquisition_delay: float = 0.001,
        timeout: float = 15.0,
        stream_name: Optional[str] = None,
        stream_source_id: Optional[str] = None,
        pick_types: Optional[str] = None,
        processing_flags: Union[str, Sequence[str], None] = None,
        device: Optional[str] = None,
        verbose: Union[bool, str, None] = None,
    ) -> None:
        """Connect to an LSL M/EEG stream.

        Parameters
        ----------
        chunk_size : int, default 10
            Samples per chunk for mock streaming.
        mock_lsl : bool, default False
            Stream a pre-recorded file instead of live hardware.
            Requires ``fname`` or uses the bundled sample file.
        fname : str | None, default None
            Path to any MNE-readable recording for mock streaming
            (.fif, .vhdr, .edf, .bdf, .set, …).
            ``None`` uses the bundled sample recording.
        n_repeat : int | float, default ``np.inf``
            How many times to loop the mock recording.
        bufsize_baseline : int | None, default None
            Deprecated, and never had an effect: the stream has a single
            buffer, sized by ``bufsize_main``, and :meth:`record_baseline`
            reads it in chunks of ``winsize`` seconds, so a baseline of any
            length fits as long as ``winsize`` does not exceed ``bufsize_main``.

            .. deprecated:: 1.3.0
               Will be removed in a future release.
        bufsize_main : int, default 3
            The stream's buffer in seconds, for the baseline and the session.
            It must hold a whole window, so ``winsize`` cannot exceed it.
        acquisition_delay : float, default 0.001
            Seconds between acquisition polling attempts.
        timeout : float, default 15.0
            Maximum wait time in seconds for the LSL connection.
        stream_name : str | None, default None
            Connect by stream name (e.g. ``neuromag2lsl`` for MEG devices).
        stream_source_id : str | None, default None
            Connect by stream source ID.  With neither this nor
            ``stream_name`` (and ``mock_lsl=False``), connect to the only LSL
            stream on the network; an error is raised if there are several.
        pick_types : str | None, default None
            Channel type to keep (e.g. ``"eeg"``, ``"mag"``).
            ``None`` keeps all available channels.
        processing_flags : str | sequence of str | None, default None
            Forwarded to :meth:`mne_lsl.stream.StreamLSL.connect`.  Pass
            ``"all"`` to enable ``clocksync``, which is required when a marker
            stream published from another machine has to be aligned against
            this one — see :meth:`connect_marker_stream`.
        device : str | None, default None
            Apply the channel conventions of a specific acquisition system
            before the montage and ``pick_types`` are applied:

            * ``"dsi"`` — Wearable Sensing DSI headsets streamed with
              ``dsi2lsl``. The reference suffix is stripped from every channel
              name (``"O1-A1/2-A2/2"`` → ``"O1"``), ``TRG`` is typed as
              ``stim`` and ``X1``–``X3``, ``A1``, ``A2`` as ``misc``. Combine
              with ``pick_types="eeg"`` and a montage that knows the
              DSI-24's ``T3``/``T4``/``T5``/``T6`` labels, such as
              ``"colin27_1020"`` (``"standard_1020"`` before MNE 1.13; either
              name works).

            ``None`` leaves the stream as published.

            .. versionadded:: 1.3.0
        verbose : bool | str | None, default None
            Override the instance-level verbosity for this call.

        Raises
        ------
        RuntimeError
            If no LSL stream matching the given criteria is found within
            ``timeout`` seconds.
        ValueError
            If ``device`` is not a supported acquisition system.

        Notes
        -----
        All public methods of :class:`mne_lsl.stream.StreamLSL` are
        also exposed directly on the :class:`RTStream` instance after
        connection.

        Examples
        --------
        Connect to a live EEG amplifier::

            nf.connect_to_lsl()

        Simulate from any MNE-readable file::

            nf.connect_to_lsl(mock_lsl=True, fname="path/to/data.fif")
            nf.connect_to_lsl(mock_lsl=True, fname="path/to/data.edf")

        A Wearable Sensing DSI-24 headset streamed with
        ``dsi2lsl --lsl-stream-name=DSI``::

            nf = RTStream(..., montage="colin27_1020")
            nf.connect_to_lsl(stream_name="DSI", device="dsi", pick_types="eeg")
        """
        if bufsize_baseline is not None:
            warn(
                "`bufsize_baseline` is deprecated and has no effect; the stream's "
                "buffer is sized by `bufsize_main`. It will be removed in a future "
                "release.",
                FutureWarning,
                stacklevel=3,
            )
        if device is not None:
            if not isinstance(device, str) or device.lower() != "dsi":
                raise ValueError(f"`device` must be None or 'dsi', got {device!r}.")
            device = device.lower()
        self._teardown_existing_stream()

        if mock_lsl and fname is None:
            _bundled = _REPO_ROOT / "data" / "sample" / "sample_data.vhdr"
            if _bundled.is_file():
                fname = _bundled
            else:
                # Not an editable install — generate a synthetic EEG recording
                fname = _make_demo_raw_fif()

        self.bufsize = bufsize_main

        if self.montage is not None and Path(str(self.montage)).is_file():
            self.montage = read_dig_captrak(self.montage)

        if mock_lsl and (stream_name is not None or stream_source_id is not None):
            raise ValueError(
                "stream_name and stream_source_id choose a live stream; with mock_lsl=True "
                "the mock player's own stream is used, which has a name of its own."
            )
        self.source_id = uuid.uuid4().hex
        # Its own name: mne-lsl stops at the first stream with a property, so another
        # mock session's (same name) or this player's annotations (same source_id) could hide it.
        mock_name = f"{_MOCK_STREAM_NAME}-{self.source_id[:8]}"
        self._mock_name = mock_name if mock_lsl else None
        if mock_lsl:
            self._mock_player = Player(
                fname,
                chunk_size=chunk_size,
                n_repeat=n_repeat,
                name=mock_name,
                source_id=self.source_id,
            )
            self._mock_player.start()
            try:
                _wait_until_visible(mock_name, self.source_id, timeout=3.0)
            except BaseException:  # not left publishing on the network
                self._stop_mock_player()
                raise

        if stream_name is not None:
            stream = Stream(bufsize=self.bufsize, name=stream_name)
        elif stream_source_id is not None:
            stream = Stream(bufsize=self.bufsize, source_id=stream_source_id)
        elif mock_lsl:
            stream = None  # connected below, by _connect_own_stream
        else:
            # A live device with no identifier given: the one signal stream on the network.
            stream = Stream(bufsize=self.bufsize, **_find_signal_stream(timeout))

        try:
            if mock_lsl:
                # By its name alone: with the source_id too, mne-lsl splits the timeout and
                # the player's annotations stream (same source_id) hides it.
                stream = _connect_own_stream(
                    lambda: Stream(bufsize=self.bufsize, name=mock_name),
                    timeout,
                    acquisition_delay=acquisition_delay,
                    processing_flags=processing_flags,
                )
            else:
                stream.connect(
                    acquisition_delay=acquisition_delay,
                    processing_flags=processing_flags,
                    timeout=timeout,
                )
        except BaseException:
            if mock_lsl:  # the player this call started: not left publishing
                self._stop_mock_player()
            raise
        # StreamLSL does not expose its flags; connect_marker_stream needs them to
        # tell whether the two streams share a clock.
        self._processing_flags = processing_flags

        if device == "dsi":
            # Before the montage: the published names match none.
            _setup_dsi_channels(stream)
        if self.montage is not None:
            stream.set_montage(self.montage, on_missing="warn")
        if pick_types is not None:
            stream.pick(pick_types)

        stream.set_meas_date(datetime.datetime.now().replace(tzinfo=datetime.timezone.utc))
        # Read before _finalize_stream resets it. Samples are scaled where mne-rt
        # reads them (_read_window), and the units declared SI.
        scale = _si_scale(stream.info)
        if scale is not None:
            stream.set_channel_units(
                {ch["ch_name"]: 0 for ch in stream.info["chs"] if ch["unit_mul"] != 0}
            )
        self._finalize_stream(stream)
        self._si_scale = scale
        if scale is not None:
            # The info now says V, so nf.get_data returns V; nf.stream.get_data still
            # returns the samples as sent.
            self.get_data = self._get_data_si

    @verbose
    def connect_to_array(
        self,
        data: np.ndarray,
        info: mne.Info,
        chunk_size: int = 10,
        n_repeat: Union[int, float] = 1,
        bufsize_main: float = 3.0,
        pick_types: Optional[str] = None,
        verbose: Union[bool, str, None] = None,
    ) -> None:
        """Connect to a plain numpy array instead of an LSL stream.

        Drives the exact same acquisition/feature-extraction pipeline as
        :meth:`connect_to_lsl`, backed by :class:`ArrayStream` — no LSL
        networking or recorded file is required. Useful for offline
        analysis, unit tests, and demos, e.g. feeding synthetic data or an
        already-loaded recording straight through :meth:`record_baseline` /
        :meth:`record_main`.

        Parameters
        ----------
        data : array of shape (n_channels, n_samples)
            The full recording to stream.
        info : mne.Info
            Channel/sampling-rate metadata; ``info["nchan"]`` must equal
            ``data.shape[0]``.
        chunk_size : int, default 10
            Samples released into the buffer per acquisition tick.
        n_repeat : int | float, default 1
            Number of times to loop over ``data`` once exhausted. Use
            ``np.inf`` to loop indefinitely for open-ended sessions.
        bufsize_main : float, default 3.0
            Ring-buffer size in seconds.
        pick_types : str | None, default None
            Channel type to keep (e.g. ``"eeg"``, ``"mag"``).
            ``None`` keeps all available channels.
        verbose : bool | str | None, default None
            Override the instance-level verbosity for this call.

        Raises
        ------
        ValueError
            If ``data`` is not 2D, or its channel count does not match
            ``info["nchan"]``.

        Notes
        -----
        All public methods of :class:`ArrayStream` are also exposed
        directly on the :class:`RTStream` instance after connection — a
        narrower surface than :meth:`connect_to_lsl` exposes, since
        :class:`ArrayStream` has no LSL-specific extras (e.g. ``name``,
        used by :meth:`open_stream_viewer`, which is unavailable for
        array-backed sessions).

        See Also
        --------
        connect_to_lsl : Connect to a live or mock-replayed LSL stream.

        Examples
        --------
        Stream a synthetic recording end-to-end without any LSL infra::

            info = mne.create_info(ch_names, sfreq=256.0, ch_types="eeg")
            nf.connect_to_array(data, info)
            nf.record_baseline(baseline_duration=60)
            nf.record_main(duration=300, modality="sensor_power")
        """
        self._teardown_existing_stream()

        data = np.asarray(data, dtype=np.float64)
        if data.ndim != 2:
            raise ValueError(
                f"`data` must be a 2D (n_channels, n_samples) array, got shape {data.shape}."
            )
        if data.shape[0] != info["nchan"]:
            raise ValueError(
                f"`data` has {data.shape[0]} channels but `info` describes "
                f"{info['nchan']} channels."
            )

        self.bufsize = bufsize_main

        if self.montage is not None and Path(str(self.montage)).is_file():
            self.montage = read_dig_captrak(self.montage)

        self.source_id = uuid.uuid4().hex
        stream = ArrayStream(
            data, info, bufsize=self.bufsize, chunk_size=chunk_size, n_repeat=n_repeat
        )

        # Apply montage/picks/meas-date before starting the acquisition thread
        # so ArrayStream.pick()'s channel-count change can never race with it.
        if self.montage is not None:
            stream.set_montage(self.montage, on_missing="warn")
        if pick_types is not None:
            stream.pick(pick_types)
        stream.set_meas_date(datetime.datetime.now().replace(tzinfo=datetime.timezone.utc))

        stream.connect()
        self._finalize_stream(stream)

    # Marker stream

    @verbose
    def connect_marker_stream(
        self,
        stream_name: Optional[str] = None,
        source_id: Optional[str] = None,
        marker_id: Optional[dict] = None,
        bufsize: int = 200,
        ch_name: Optional[str] = None,
        timeout: float = 10.0,
        acquisition_delay: float = 0.005,
        processing_flags: Union[str, Sequence[str], None] = "all",
        verbose: Union[bool, str, None] = None,
    ) -> None:
        """Connect the LSL stream that carries the experiment's event markers.

        This is the inbound counterpart to :class:`~mne_rt.LSLSender`: a
        stimulus program such as PsychoPy publishes trial markers on their own
        LSL outlet, and connecting it here lets
        :meth:`record_main` tag every analysis window with the condition that
        was running, and optionally mute feedback outside chosen conditions.

        The marker stream is kept separate from the M/EEG stream in
        :attr:`marker_stream`; it is never mixed into the signal path.

        Parameters
        ----------
        stream_name : str | None, default None
            Connect by stream name, as the paradigm (PsychoPy, a stimulus
            program) publishes its marker outlet. Give it, ``source_id``, or
            both.
        source_id : str | None, default None
            Connect by source ID.  May be given instead of, or together with,
            ``stream_name``; together they must identify exactly one stream.
        marker_id : dict | None, default None
            Condition label to marker code, e.g. ``{"speech": 1, "rest": 2}``.
            Used to label windows and to interpret ``gate_conditions``.  With
            ``None`` the codes are their own labels.
        bufsize : int, default 200
            Buffer size **in markers**: how many the stream keeps between two
            reads (a marker outlet is irregularly sampled, so a duration would
            carry no meaning). A session reads every window; a fuller buffer
            overwrites the oldest markers and warns once.
        ch_name : str | None, default None
            Name of the channel carrying the codes.  ``None`` uses the stream's
            first channel.
        timeout : float, default 10.0
            LSL connection timeout in seconds.
        acquisition_delay : float, default 0.005
            Seconds between acquisition polling attempts.
        processing_flags : str | sequence of str | None, default "all"
            Forwarded to :meth:`mne_lsl.stream.StreamLSL.connect`.  The default
            enables ``clocksync`` — see Notes.
        verbose : bool | str | None, default None
            Override the instance-level verbosity for this call.

        Raises
        ------
        RuntimeError
            If no matching stream is found, or if the outlet publishes strings.

        See Also
        --------
        connect_marker_array : Offline equivalent, for tests and demos.
        connect_mock_markers : A replayed recording's annotations as markers.
        RTEpochs.connect_to_lsl : The same idea for event-triggered epochs.

        Notes
        -----
        **Clock synchronisation.**  Two LSL streams share a time base only once
        their clocks are synchronised.  Without it, markers published from a
        second machine sit at an arbitrary offset from the M/EEG data and every
        one of them lands in the wrong window, with nothing to report it.  This
        method therefore defaults to ``processing_flags="all"``, and warns if
        the M/EEG stream was connected without the same treatment — pass
        ``processing_flags="all"`` to :meth:`connect_to_lsl` as well.

        **Publishing the markers.**  The outlet must be **numeric**; mne-lsl
        refuses string streams, and ``channel_format="string"`` is what most
        PsychoPy marker examples use.  It should label its channel, since an
        unlabelled outlet is exposed as ``"0"``.  A minimal publisher::

            from mne_lsl.lsl import StreamInfo, StreamOutlet

            sinfo = StreamInfo(
                "psychopy_markers", "Markers", 1, 0.0, "int32", "psychopy_uid"
            )
            sinfo.set_channel_names(["markers"])
            outlet = StreamOutlet(sinfo)
            outlet.push_sample([1])          # a "speech" trial

        Examples
        --------
        Tag every window with the running condition, and reward only during
        speech attempts::

            nf.connect_to_lsl(stream_name="ANT", processing_flags="all")
            nf.connect_marker_stream(
                stream_name="psychopy_markers",
                marker_id={"speech": 1, "rest": 2},
            )
            nf.record_main(duration=300, gate_conditions=["speech"])
        """
        if stream_name is None and source_id is None:
            raise ValueError("Give `stream_name` or `source_id` to identify the marker stream.")
        if int(bufsize) != bufsize or bufsize <= 0:
            raise ValueError(
                f"`bufsize` is a number of markers and must be a positive integer; got {bufsize!r}."
            )

        self._teardown_marker_stream()

        logger.info("Connecting marker stream (name=%r, source_id=%r) …", stream_name, source_id)
        stream = Stream(bufsize=int(bufsize), name=stream_name, source_id=source_id)
        try:
            stream.connect(
                acquisition_delay=acquisition_delay,
                processing_flags=processing_flags,
                timeout=timeout,
            )
        except RuntimeError as exc:
            if "string LSL streams" not in str(exc):
                raise
            raise RuntimeError(
                "The marker stream publishes strings, which mne-lsl cannot read. "
                "Publish the codes from a numeric outlet instead, e.g. "
                "channel_format='int32' — note that PsychoPy's marker examples "
                "commonly default to channel_format='string'."
            ) from exc

        self._attach_marker_stream(stream, marker_id=marker_id, ch_name=ch_name)

        # Only meaningful against a live LSL signal stream: an array stream is
        # local by construction and has no clock to synchronise with.
        _signal = getattr(self, "stream", None)
        if (
            processing_flags is not None
            and _signal is not None
            and not isinstance(_signal, (ArrayStream, MarkerArrayStream))
            and getattr(self, "_processing_flags", None) is None
        ):
            logger.warning(
                "The marker stream is clock-synchronised but the M/EEG stream is not. "
                "If the two are published from different machines their clocks differ "
                "by an arbitrary offset, and every marker will be matched to the wrong "
                "window without any error. Pass processing_flags='all' to "
                "connect_to_lsl() as well, or run both on one machine."
            )

    @verbose
    def connect_mock_markers(
        self,
        bufsize: int = 200,
        timeout: float = 10.0,
        verbose: Union[bool, str, None] = None,
    ) -> None:
        """Use the replayed recording's annotations as the session's markers.

        With ``connect_to_lsl(mock_lsl=True)``, the mock player publishes the
        recording's annotations on a second stream as it replays them. This
        connects that stream as the marker stream: each annotation's
        description is a condition, so :meth:`record_main` labels its windows
        with them and :meth:`record_calibration` cuts epochs by them, as with
        a live paradigm's markers. An annotation with a duration ends its
        condition at its onset plus that duration; one without runs until the
        next. Annotations starting with ``BAD`` or ``EDGE`` are left out.

        Parameters
        ----------
        bufsize : int, default 200
            How many markers the stream keeps between two reads. A session
            reads every window; a fuller buffer overwrites the oldest markers
            and warns once.
        timeout : float, default 10.0
            LSL connection timeout in seconds.
        verbose : bool | str | None, default None
            Override the instance-level verbosity for this call.

        Raises
        ------
        RuntimeError
            If the session is not connected to a mock player, or mne-lsl is older
            than 1.9.
        ValueError
            If the recording has no annotations.

        See Also
        --------
        connect_marker_stream : A live paradigm's markers.

        Examples
        --------
        >>> nf.connect_to_lsl(mock_lsl=True, fname="sub-01_task-mi_eeg.fif")  # doctest: +SKIP
        >>> nf.connect_mock_markers()  # doctest: +SKIP
        >>> nf.marker_id  # doctest: +SKIP
        {'left': 1, 'right': 2}
        >>> nf.record_main(duration=60, gate_conditions=["left"])  # doctest: +SKIP

        .. versionadded:: 1.4.0
        """
        import mne_lsl

        if _version_tuple(mne_lsl.__version__) < (1, 9):
            # Older players publish a zero-duration annotation as all zeros, so
            # which description it was cannot be read.
            raise RuntimeError(
                f"connect_mock_markers() needs mne-lsl 1.9 or later; {mne_lsl.__version__} "
                "is installed."
            )
        player = getattr(self, "_mock_player", None)
        if player is None or getattr(self, "_mock_name", None) is None:
            raise RuntimeError(
                "connect_mock_markers() reads the mock player's annotations. Connect with "
                "connect_to_lsl(mock_lsl=True) first."
            )
        if not any(
            not d.upper().startswith(_NOT_CONDITIONS) for d in player.annotations.description
        ):
            raise ValueError(
                "The replayed recording has no annotations other than bad spans and "
                "edges, so there are no markers to connect. Add annotations to it, or "
                "use connect_marker_array()."
            )
        if int(bufsize) != bufsize or bufsize <= 0:
            raise ValueError(
                f"`bufsize` is a number of markers and must be a positive integer; got {bufsize!r}."
            )
        self._teardown_marker_stream()
        stream = _connect_own_stream(
            lambda: Stream(bufsize=int(bufsize), name=f"{self._mock_name}-annotations"),
            timeout,
            processing_flags="all",
        )
        self._attach_marker_stream(stream, marker_id=None, ch_name=None, one_hot=True)

    @verbose
    def connect_marker_array(
        self,
        codes,
        onsets,
        marker_id: Optional[dict] = None,
        bufsize: int = 200,
        ch_name: str = "markers",
        verbose: Union[bool, str, None] = None,
    ) -> None:
        """Attach a fixed marker schedule instead of a live LSL outlet.

        The marker counterpart to :meth:`connect_to_array`: drives the exact
        same gating and window-tagging path as :meth:`connect_marker_stream`
        with no LSL networking, which is what makes gated sessions testable and
        demonstrable offline.

        Parameters
        ----------
        codes : array-like of int
            Marker codes to publish, in order.
        onsets : array-like of float
            When to publish each code, in seconds after this call.
        marker_id : dict | None, default None
            Condition label to marker code.  See :meth:`connect_marker_stream`.
        bufsize : int, default 200
            How many markers the stream keeps between two reads. A session
            reads every window; a fuller buffer overwrites the oldest markers
            and warns once.
        ch_name : str, default "markers"
            Name of the marker channel.
        verbose : bool | str | None, default None
            Override the instance-level verbosity for this call.

        Examples
        --------
        Alternate 10 s speech and rest blocks::

            nf.connect_marker_array(
                codes=[1, 2] * 5,
                onsets=[10.0 * i for i in range(10)],
                marker_id={"speech": 1, "rest": 2},
            )
        """
        self._teardown_marker_stream()
        stream = MarkerArrayStream(codes, onsets, bufsize=bufsize, ch_name=ch_name)
        stream.connect()
        self._attach_marker_stream(stream, marker_id=marker_id, ch_name=ch_name)

    def _attach_marker_stream(
        self, stream: Any, *, marker_id: Optional[dict], ch_name, one_hot: bool = False
    ) -> None:
        """Store a connected marker stream and resolve its code channel.

        Deliberately not :meth:`_finalize_stream`: that copies every non-dunder
        callable of the stream onto ``self``, so a second pass would rebind
        ``self.get_data``, ``self.disconnect`` and ``self._push`` to the marker
        stream and quietly cut the signal path.
        """
        ch_names = list(stream.info["ch_names"])
        self._marker_one_hot = one_hot
        if one_hot:
            # One channel per description: the description is the condition, but
            # MNE's bad spans and edges are not.
            marker_id = {
                name: k + 1
                for k, name in enumerate(ch_names)
                if not name.upper().startswith(_NOT_CONDITIONS)
            }
            idx = 0
        elif ch_name is None:
            idx = 0
        elif ch_name in ch_names:
            idx = ch_names.index(ch_name)
        else:
            stream.disconnect()
            raise ValueError(
                f"Marker channel {ch_name!r} is not in the marker stream, which publishes "
                f"{ch_names}. An LSL outlet that does not label its channels is exposed "
                "by mne-lsl as '0', '1', … — either label the channel in the publisher, "
                "or pass the name it actually has."
            )

        self.marker_stream = stream
        self._marker_ch_idx = idx
        self.marker_id = dict(marker_id) if marker_id else {}
        # code -> label. Codes without a label are their own label, so an
        # unmapped marker is still recorded rather than silently dropped.
        self._marker_labels = {int(v): str(k) for k, v in self.marker_id.items()}
        logger.info(
            "Marker stream connected — channel %r of %s, %d labelled code(s).",
            ch_names[idx],
            ch_names,
            len(self._marker_labels),
        )

    def _teardown_marker_stream(self, *, announce: bool = False) -> None:
        """Disconnect any previously-connected marker stream.

        ``announce`` when the caller is reconnecting the *signal* stream: the
        marker stream is timestamped against it and cannot survive, and losing
        one silently would mean a session that looks gated but never gates.
        """
        stream = getattr(self, "marker_stream", None)
        if stream is not None:
            if announce:
                logger.warning(
                    "Reconnecting the M/EEG stream also drops the marker stream, whose "
                    "timestamps only mean anything against the recording they were taken "
                    "with. Call connect_marker_stream() again afterwards."
                )
            try:
                stream.disconnect()
            except Exception:
                pass
        self.marker_stream = None

    # Directory helpers

    def _ensure_dirs(self, include_delays: bool = False) -> None:
        """Create BIDS-aligned session subdirectories under ``subject_dir``."""
        for sub in ("eeg", "beh", "inv", "reports"):
            (self.subject_dir / sub).mkdir(parents=True, exist_ok=True)
        if include_delays:
            (self.subject_dir / "delays").mkdir(parents=True, exist_ok=True)

    # Recording

    @verbose
    def record_baseline(
        self,
        baseline_duration: float,
        winsize: float = 3.0,
        verbose: Union[bool, str, None] = None,
    ) -> None:
        """Record a resting-state baseline segment.

        Collects ``baseline_duration`` seconds of M/EEG, stores it as
        :attr:`raw_baseline`, and saves it to disk.

        The head model is **not** built here.  For ``fsaverage`` that means
        downloading roughly 700 MB of anatomy, which a sensor-space session
        never needs; it is built on first use instead, by a source-space
        modality or by the brain-activation display.  Call
        :meth:`compute_inv_operator` directly to build it eagerly, or to pass
        non-default arguments.

        Parameters
        ----------
        baseline_duration : float
            Total recording duration in seconds.
        winsize : float, default 3.0
            Duration in seconds of each data fetch chunk. At most the stream's
            buffer, ``bufsize_main`` in :meth:`connect_to_lsl`.
        verbose : bool | str | None, default None
            Override the instance-level verbosity for this call.

        Raises
        ------
        ValueError
            If ``winsize`` is larger than the stream's buffer.
        RuntimeError
            If the stream sends no samples at all.

        Notes
        -----
        The baseline is the stream's samples as they arrive after the call,
        each once: called right after connecting, it waits for them rather
        than reading the empty buffer.

        Output files written under ``<subjects_dir>/sub-<ID>/ses-<session>/``:

        * ``eeg/sub-<ID>_ses-<session>_task-baseline_eeg.fif``

        The ``inv/`` files listed under :meth:`compute_inv_operator` appear
        once something asks for the head model.

        Examples
        --------
        >>> nf.record_baseline(baseline_duration=120)
        """
        # The buffer holds only `bufsize` seconds: a longer fetch would miss part of
        # every chunk.
        bufsize = getattr(self, "bufsize", None)
        if bufsize is not None and winsize > bufsize:
            raise ValueError(
                f"winsize={winsize} s is larger than the stream's {bufsize} s buffer, "
                "so part of every chunk would be lost. Lower winsize, or reconnect "
                "with a larger bufsize_main."
            )
        self.baseline_duration = baseline_duration
        logger.info("Recording baseline (%.0f s) …", baseline_duration)

        _now, _wait = _session_timing(self.stream)
        sfreq = float(self.rec_info["sfreq"])
        n_target = max(1, int(round(baseline_duration * sfreq)))
        # The whole buffer each read: a late wake-up loses nothing it still holds.
        fresh = _FreshSamples(self, bufsize if bufsize is not None else winsize)
        chunks: list[np.ndarray] = []
        n_have, last_new = 0, _now()
        while n_have < n_target:
            data, _ = fresh.read()
            if data.shape[1]:
                chunks.append(data)
                n_have += data.shape[1]
                last_new = _now()
            elif _now() - last_new > _BASELINE_GRACE:
                break  # the stream has stopped
            _wait(winsize / 2)  # half a window: a late read still overlaps the last

        if not n_have:
            raise RuntimeError(
                f"The stream sent no samples in {_BASELINE_GRACE:g} s, so there is no "
                "baseline. Check that it is streaming."
            )
        if n_have < n_target:
            logger.warning(
                "The stream sent %.1f s of the %.1f s baseline, then stopped; the "
                "baseline is shorter.",
                n_have / sfreq,
                baseline_duration,
            )
        if fresh.missed:
            logger.warning(
                "%.2f s of the stream were not read while recording the baseline (the "
                "computer was busy); the baseline joins the samples on either side.",
                fresh.missed / sfreq,
            )
        data = np.concatenate(chunks, axis=1)[:, :n_target]
        # use_picks=False: the chunks hold every good channel, whatever the
        # `picks` of an earlier record_main.
        raw_baseline = RawArray(data, self._acquired_info(use_picks=False))
        # Its file is overwritten by the next baseline: the id says which this was.
        raw_baseline.info["description"] = f"{_BASELINE_ID}{uuid.uuid4().hex}"

        self._ensure_dirs()
        _stem = f"sub-{self.subject_id}_ses-{self.session}"
        raw_baseline.save(
            self.subject_dir / "eeg" / f"{_stem}_task-baseline_eeg.fif",
            overwrite=True,
        )
        self.raw_baseline = raw_baseline
        # After a record_main on this connection the stream already filters; kept
        # with this Raw, so a baseline set by hand later is filtered.
        self._prefiltered_baseline = (
            raw_baseline if getattr(self, "_filters_applied", False) else None
        )

    @verbose
    def record_calibration(
        self,
        duration: float,
        conditions: Optional[Sequence[str]] = None,
        winsize: float = 1.0,
        step: Optional[float] = None,
        discard: float = 0.5,
        verbose: Union[bool, str, None] = None,
    ) -> mne.EpochsArray:
        """Record a cued calibration run and cut it into labelled epochs.

        While the paradigm sends its cues on the marker stream, ``duration``
        seconds are recorded and cut into windows of ``winsize`` seconds, each
        labelled with the condition running. A window is kept when one
        condition runs throughout it, it starts at least ``discard`` seconds
        after that condition's marker, and the condition is one of
        ``conditions``. The epochs are filtered as the session's windows will
        be, so a decoder fitted on them (:meth:`fit_decoder`) sees what it will
        be applied to; artifact correction is not applied to them.

        Parameters
        ----------
        duration : float
            Length of the run in seconds.
        conditions : sequence of str | None, default None
            Conditions to keep, as labelled in the marker stream's ``marker_id``.
            ``None`` keeps every condition that ``marker_id`` names, or every one
            seen when it names none.
        winsize : float, default 1.0
            Epoch length in seconds: the ``winsize`` the session will use.
        step : float | None, default None
            Seconds between epoch starts; ``None`` is half of ``winsize``.
        discard : float, default 0.5
            Seconds after each marker during which no epoch starts, for the
            participant to react to the cue.
        verbose : bool | str | None, default None
            Override the instance-level verbosity for this call.

        Returns
        -------
        epochs : instance of mne.EpochsArray
            One epoch per kept window, with ``event_id`` mapping each condition
            to its code. Also stored as :attr:`calibration_epochs`.

        Raises
        ------
        RuntimeError
            If no marker stream is connected.

        See Also
        --------
        fit_decoder, connect_marker_stream

        Notes
        -----
        Each run is saved, with the markers as annotations, to
        ``eeg/sub-<ID>_ses-<session>_task-calibration_run-<n>_eeg.fif``, ``n``
        counting from 01, so calibrating again keeps the earlier runs.

        Examples
        --------
        >>> nf.connect_marker_stream("cues", marker_id={"left": 1, "right": 2})  # doctest: +SKIP
        >>> nf.record_calibration(120)  # doctest: +SKIP
        >>> nf.fit_decoder()  # doctest: +SKIP
        >>> nf.record_main(duration=300, modality="decode")  # doctest: +SKIP
        """
        if getattr(self, "marker_stream", None) is None:
            raise RuntimeError(
                "record_calibration() labels its epochs from the marker stream. Call "
                "connect_marker_stream() (or connect_marker_array()) first."
            )
        if self.artifact_correction:
            warn(
                f"artifact_correction={self.artifact_correction!r} cleans the session's "
                "windows but not the calibration epochs, so the decoder is fitted on "
                "uncorrected data.",
                stacklevel=_record_options._caller_level(),
            )
        if duration <= 0 or winsize <= 0 or discard < 0:
            raise ValueError("`duration` and `winsize` must be positive and `discard` at least 0.")
        step = winsize / 2 if step is None else step
        if step <= 0:
            raise ValueError(f"`step` must be positive, got {step}.")
        if conditions is not None:
            conditions = list(conditions)
            # Unlabelled codes are their own label, so a number is a valid condition.
            unknown = [c for c in conditions if c not in self.marker_id and not c.isdigit()]
            if unknown:
                raise ValueError(
                    f"Conditions {unknown} are not in the marker stream's marker_id "
                    f"({sorted(self.marker_id)})."
                )
        sfreq = float(self.rec_info["sfreq"])
        # ceil, as record_main's windows: a decoder sees windows of its epochs' length.
        n_win, n_step = int(np.ceil(winsize * sfreq)), max(1, int(round(step * sfreq)))
        bufsize = getattr(self, "bufsize", None) or 2.0
        chunk = min(1.0, bufsize / 2)

        reader = _MarkerReader(
            self.marker_stream,
            self._marker_ch_idx,
            self._marker_labels,
            one_hot=getattr(self, "_marker_one_hot", False),
        )
        start_condition = reader.mark_start()
        logger.info("Recording calibration (%.0f s) …", duration)
        _now, _wait = _session_timing(self.stream)
        t_start = _now()
        chunks, stamps, markers = [], [], []
        # Twice the wait, so a late wake-up leaves no gap.
        fresh = _FreshSamples(self, min(2 * chunk, bufsize))
        while _now() < t_start + duration:
            data, ts = fresh.read()
            if data.shape[1]:
                chunks.append(data)
                stamps.append(ts)
            markers += reader.poll()
            _wait(chunk)
        markers += reader.poll()
        if fresh.missed:
            logger.warning(
                "%.2f s of the stream were not read during calibration (the computer "
                "was busy); the recording joins the samples on either side.",
                fresh.missed / sfreq,
            )
        if not chunks:
            raise RuntimeError(
                f"The stream delivered no data in {duration} s of calibration; check that "
                "it is still streaming."
            )
        data = np.concatenate(chunks, axis=1)
        ts = np.concatenate(stamps)

        self._ensure_dirs()
        raw = RawArray(data, self._acquired_info(use_picks=False), verbose=False)
        inside = [m for m in markers if ts[0] <= m[0] <= ts[-1]]
        if inside:
            # By sample, not by clock: after a missed read the recording is shorter
            # than its timestamps span, and a clock onset would fall past its end.
            first = np.searchsorted(ts, [m[0] for m in inside])
            last = np.searchsorted(ts, [min(reader.end_of(m), ts[-1]) for m in inside])
            raw.set_annotations(
                mne.Annotations(
                    first / sfreq, (last - first) / sfreq, [reader.label(m[1]) for m in inside]
                )
            )
        stem = f"sub-{self.subject_id}_ses-{self.session}_task-calibration"
        run = 1
        while (self.subject_dir / "eeg" / f"{stem}_run-{run:02d}_eeg.fif").exists():
            run += 1
        raw.save(self.subject_dir / "eeg" / f"{stem}_run-{run:02d}_eeg.fif", verbose=False)
        if not getattr(self, "_filters_applied", False):
            data = self._filter_as_stream(data, sfreq)

        # The condition and the time of its marker at each sample.
        m_ts = np.array([m[0] for m in markers])
        m_label = [reader.label(m[1]) for m in markers]
        idx = np.searchsorted(m_ts, ts, side="right") - 1
        if conditions is None:
            seen = set(m_label) | ({start_condition} if start_condition else set())
            conditions = list(self.marker_id) if self.marker_id else sorted(seen)
        # A missed read loses a whole chunk; timestamps without dejittering vary by
        # a few ms, which is not a gap.
        gaps = np.flatnonzero(np.diff(ts) > max(0.05, 5 / sfreq))

        X, y, starts, blocks = [], [], [], []
        n_gap = n_mixed = 0
        for s0 in range(0, ts.size - n_win + 1, n_step):
            s1 = s0 + n_win - 1
            if np.any((gaps >= s0) & (gaps < s1)):
                n_gap += 1
                continue
            if idx[s0] != idx[s1]:
                n_mixed += 1
                continue
            k = int(idx[s0])
            label = m_label[k] if k >= 0 else start_condition
            end = reader.end_of(markers[k]) if k >= 0 else reader.start_end
            if label not in conditions or ts[s1] > end:
                continue
            cue_time = m_ts[k] if k >= 0 else reader.start_time
            if cue_time is not None and ts[s0] - cue_time < discard:
                continue
            X.append(data[:, s0 : s0 + n_win])
            y.append(label)
            starts.append(s0)
            blocks.append(k)

        counts = {c: y.count(c) for c in conditions}
        logger.info(
            "Calibration: %d epochs (%s); %d dropped across a marker, %d across a gap.",
            len(y),
            ", ".join(f"{c} {n}" for c, n in counts.items()),
            n_mixed,
            n_gap,
        )
        missing = [c for c, n in counts.items() if n == 0]
        if missing:
            warn(f"No calibration epochs for {missing}: check the cues and `conditions`.")
        if not y:
            raise RuntimeError(
                "No calibration epochs: no window ran one listed condition for "
                f"{winsize} s. Check the marker stream and `conditions`."
            )
        # Unlabelled codes are their own label.
        codes = {c: int(self.marker_id[c]) if c in self.marker_id else int(c) for c in conditions}
        events = np.array([[s0, 0, codes[label]] for s0, label in zip(starts, y)], dtype=int)
        epochs = mne.EpochsArray(
            np.stack(X),
            self._acquired_info(use_picks=False),
            events=events,
            event_id={c: codes[c] for c in conditions if counts[c]},
            verbose=False,
        )
        self.calibration_epochs = epochs
        # The cue each epoch follows, so cross-validation keeps overlapping
        # epochs of one block in the same fold.
        self._calibration_blocks = (epochs, np.array(blocks))
        return epochs

    @verbose
    def fit_decoder(
        self,
        decoder: Optional[RTDecode] = None,
        epochs: Optional[mne.BaseEpochs] = None,
        picks: Any = None,
        cv: int = 5,
        verbose: Union[bool, str, None] = None,
    ) -> RTDecode:
        """Fit a decoder on calibration epochs and attach it for the ``"decode"`` modality.

        Parameters
        ----------
        decoder : instance of RTDecode | None, default None
            The decoder to fit; ``None`` is ``RTDecode()`` (CSP and logistic
            regression).
        epochs : instance of mne.Epochs | None, default None
            Labelled epochs; ``None`` uses :attr:`calibration_epochs` from
            :meth:`record_calibration`.
        picks : str | list of str | None, default None
            Channels to fit on: the ``picks`` that :meth:`record_main` will use.
        cv : int, default 5
            Folds for the cross-validated accuracy, logged and stored in
            :attr:`decoder_cv`; 0 skips it. Epochs from one cue's block stay in
            one fold, as they overlap.
        verbose : bool | str | None, default None
            Override the instance-level verbosity for this call.

        Returns
        -------
        decoder : instance of RTDecode
            The fitted decoder, now attached (see :meth:`set_decoder`).

        Examples
        --------
        Calibrate, fit, check, then run the decode modality::

            nf.connect_marker_stream("paradigm", marker_id={"left": 1, "right": 2})
            nf.record_calibration(duration=120)
            nf.fit_decoder()
            nf.decoder_cv["accuracy"], nf.decoder_cv["chance"]
            nf.record_main(duration=300, modality="decode")

        See Also
        --------
        record_calibration, mne_rt.viz.check_decoder
        """
        from sklearn.base import clone
        from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score

        epochs = getattr(self, "calibration_epochs", None) if epochs is None else epochs
        if epochs is None:
            raise RuntimeError("No calibration epochs: call record_calibration() first.")
        recorded, blocks = getattr(self, "_calibration_blocks", (None, None))
        groups = blocks if recorded is epochs else None
        if picks is not None:
            epochs = epochs.copy().pick(picks)
        codes = {v: k for k, v in epochs.event_id.items()}
        y = np.array([codes[c] for c in epochs.events[:, 2]])
        classes, counts = np.unique(y, return_counts=True)
        if classes.size < 2:
            raise ValueError(
                f"A decoder needs at least two conditions; the epochs hold only {list(classes)}."
            )
        X = epochs.get_data(copy=False)
        decoder = RTDecode() if decoder is None else decoder
        self.decoder_cv = None
        if groups is not None:
            # Blocks per condition: overlapping epochs of one block share a fold.
            n_folds = min(cv, min(len(set(groups[y == c])) for c in classes))
            folds = StratifiedGroupKFold(max(n_folds, 2))
        else:
            # In time order: neighbouring epochs mostly share a fold.
            n_folds = min(cv, int(counts.min()))
            folds = StratifiedKFold(max(n_folds, 2))
        if cv and n_folds >= 2:
            scores = cross_val_score(clone(decoder.pipeline), X, y, cv=folds, groups=groups)
            self.decoder_cv = {
                "accuracy": float(scores.mean()),
                "std": float(scores.std()),
                "chance": float(counts.max() / counts.sum()),
                "n_epochs": dict(zip(classes.tolist(), counts.tolist())),
            }
            logger.info(
                "Decoder: %.0f %% ± %.0f %% cross-validated accuracy (%d folds; chance %.0f %%).",
                100 * scores.mean(),
                100 * scores.std(),
                n_folds,
                100 * self.decoder_cv["chance"],
            )
        elif cv:
            warn(f"Too few epochs per condition ({dict(zip(classes, counts))}) to cross-validate.")
        decoder.fit(X, y, verbose=False)
        decoder.n_times_ = epochs.times.size
        self.set_decoder(decoder)
        return decoder

    def set_decoder(self, decoder: RTDecode) -> None:
        """Attach a fitted decoder for the ``"decode"`` modality.

        Parameters
        ----------
        decoder : instance of RTDecode
            Must already be fit (see :meth:`~mne_rt.RTDecode.fit`) on
            labelled calibration epochs before being attached here.

        See Also
        --------
        mne_rt.RTDecode : Fit-offline / predict-online single-trial decoder.

        Examples
        --------
        >>> decoder = RTDecode(info=epochs_info).fit(X_cal, y_cal)  # doctest: +SKIP
        >>> nf.set_decoder(decoder)  # doctest: +SKIP
        >>> nf.record_main(modality=["decode"])  # doctest: +SKIP
        """
        if not isinstance(decoder, RTDecode):
            raise TypeError(
                f"`decoder` must be an instance of RTDecode, got {type(decoder).__name__}."
            )
        if not decoder.fitted:
            raise RuntimeError(
                "`decoder` must be fit() on calibration epochs before set_decoder()."
            )
        self.decoder = decoder

    @verbose
    @_frees_its_windows
    def record_main(
        self,
        duration: float,
        modality: Union[str, list[str]] = "sensor_power",
        picks: Optional[Union[str, list[str]]] = None,
        winsize: float = 1.0,
        *,
        modality_params: Optional[dict[str, Any]] = None,
        protocol: Optional[Any] = None,
        combiner: Optional[Any] = None,
        combined_name: str = "combined",
        gate_conditions: Optional[list[str]] = None,
        normalize: Union[bool, dict] = False,
        signal_smoothing: float = 0.25,
        viewers: Optional[Union[str, list[str]]] = None,
        viewer_options: Optional[dict[str, dict]] = None,
        arrange_windows: bool = True,
        track: Optional[dict] = None,
        outputs: Optional[list] = None,
        save: Optional[Union[str, tuple[str, ...]]] = None,
        run: Optional[int] = None,
        disconnect: bool = True,
        ref_channel: str = "Fp1",
        estimate_delays: bool = False,
        verbose: Union[bool, str, None] = None,
        **kwargs,
    ) -> None:
        """Stream M/EEG, extract neural features, and drive NF visualisation.

        This is the main closed-loop entry point.  It:

        1. Prepares each requested modality (calls ``_<modality>_prep``).
        2. Opens the viewers in ``viewers`` on the main thread.
        3. Starts a background thread that reads each window, corrects its
           artifacts and computes the features in parallel, judges them with
           the protocols and sends the values out.
        4. Refreshes the viewers from Qt timers, which read from queues.
        5. Saves the session when it ends, and fills the attributes listed
           under :class:`RTStream` (:attr:`nf_data`, :attr:`rewarded_data`,
           :attr:`window_onsets`, ...).

        Parameters
        ----------
        duration : float
            Total recording length in seconds.
        modality : str | list of str, default "sensor_power"
            NF feature(s) to extract.  Must match keys in
            ``config_methods.yml``.  Multiple modalities are extracted in
            parallel.  Available modalities:
            ``"sensor_power"``, ``"band_ratio"``, ``"erd_ers"``,
            ``"laterality"``, ``"laterality_erd_ers"``, ``"hjorth"``,
            ``"spectral_centroid"``, ``"argmax_freq"``,
            ``"individual_peak_power"``, ``"entropy"``,
            ``"instantaneous_phase"``, ``"scp"``, ``"peak_alpha_freq"``,
            ``"microstates"`` (template maps via ``modality_params``),
            ``"sensor_connectivity"``, ``"cfc_sensor"``, ``"sensor_graph"``,
            ``"connectivity_ratio"``,
            ``"source_power"``, ``"source_connectivity"``, ``"source_graph"``,
            ``"decode"`` (requires :meth:`set_decoder` beforehand).

            A name may carry an **instance label** after an ``"@"`` —
            ``"source_connectivity@theta"`` — so the same measure can run
            several times over with different parameters (see
            ``modality_params``).  The label distinguishes the instances
            everywhere they appear: plot traces, protocol keys, combiner
            feature names, OSC addresses, LSL channels and saved columns.
        picks : str | list of str | None, default None
            Channel selection passed to the LSL stream.  ``None`` uses all
            available channels.  Must be ``None`` for source-space modalities.
        winsize : float, default 1.0
            Analysis window length in seconds.
        modality_params : dict | None, default None
            Per-modality parameter overrides.  Keys are modality names;
            values are dicts of ``{parameter: new_value}`` pairs that
            override the config-file defaults.

            A key may name either a base modality or a specific instance.  A
            base entry applies to every instance of it, and an instance's own
            entry takes precedence — so shared settings are written once::

                modality=["source_connectivity@theta",
                          "source_connectivity@alpha"],
                modality_params={
                    "source_connectivity": {"method": "imcoh"},
                    "source_connectivity@theta": {"frange": [4, 8]},
                    "source_connectivity@alpha": {"frange": [8, 13]},
                },
        protocol : Protocol instance | dict | None, default None
            Real-time NF reward protocol evaluated on every analysis window.
            Pass a single Protocol instance (e.g.
            :class:`~mne_rt.protocols.ThresholdProtocol`) to apply it to the
            first modality, or a ``{modality_name: protocol}`` dict to
            apply different protocols to different modalities.  Keys must
            name active modalities exactly; where a modality runs as several
            instances, each needs its own protocol *object*, since protocols
            accumulate state and one shared between instances would be fed
            several different values per window.  A modality's value can also
            be a ``{condition: protocol}`` dict: each window is then judged by
            its condition's protocol, as labelled by the marker stream, and a
            condition with no protocol is not judged (SCP training, say, rewards
            a negative shift in one condition and a positive one in another).
            On each
            window the protocol's ``evaluate(value)`` method is called and
            ``(crossed, magnitude)`` is recorded.  Results are accessible via
            :attr:`reward_data` (the magnitudes) and :attr:`rewarded_data` (whether
            each window was rewarded) after the session.  When the ``"nf"`` viewer is shown,
            each protocol's ``current_threshold`` (fixed or adaptive) is also
            drawn live as a dashed horizontal line on the corresponding
            :class:`~mne_rt.viz.NFPlot` subplot; modalities without a
            protocol, or protocols with no single-level threshold (e.g.
            :class:`~mne_rt.protocols.LinearTrendProtocol`), simply show no
            line.
        combiner : FeatureCombiner | None, default None
            Reduce the per-modality values to a single scalar once per window,
            after z-scoring and EMA smoothing.  The result is appended as an
            extra trace named ``combined_name`` and is treated as a modality
            throughout: it is plotted, can be driven by its own protocol, is
            broadcast over OSC/LSL, and is saved alongside the others.  The
            per-modality traces are kept, not replaced.

            Combining features whose units differ by orders of magnitude (band
            power in V²/Hz against a dimensionless laterality index, say)
            requires ``normalize=True``; otherwise the largest-scale
            feature dominates, and a warning is issued.
            See :mod:`mne_rt.combiners`.
        combined_name : str, default "combined"
            Name of the combined trace.  Must not collide with a modality name.
        gate_conditions : list of str | None, default None
            Restrict feedback to windows running one of these conditions, as
            labelled by the marker stream attached with
            :meth:`connect_marker_stream`.  ``None`` — the default — leaves
            feedback running continuously, which is the behaviour of earlier
            versions.  A window outside the gate still computes its features
            and is saved, but no protocol is evaluated for it and nothing is
            sent over OSC or LSL; see Notes.
        normalize : bool | dict, default False
            Online z-score normalisation of each NF feature value before it is
            stored and displayed. ``True`` uses the defaults; a dict sets
            ``"warmup"`` (int, default 10) and ``"alpha"`` (float, default 0.0)
            and turns it on.

            During the first ``warmup`` windows the raw value is passed
            through unchanged; once warmup completes, each value is normalised
            as ``z = (x − μ) / σ`` where μ and σ are estimated from the warmup
            windows. Each later window is scored against the statistics as
            they stand, then folded in with a discounted Welford update when
            ``alpha > 0``, so the normaliser slowly tracks drift while σ
            keeps estimating the input variance (not prediction error). The
            warmup weighs as its windows, or as ``1 / alpha`` windows when
            that is more, so μ never moves by more than ``alpha`` of a
            window's deviation.

            The estimate is scale-free: σ is used exactly as observed, whatever
            the feature's units, so band power (~1e-13 V²/Hz) and a connectivity
            index (~1) both come out around 1. A feature with no spread at all
            has no z-score and yields ``0.0``. When this is enabled the plot's
            display scales become 1.0, since the traces are no longer in native
            units.

            ``warmup`` is the number of windows whose mean and standard
            deviation seed the statistics. Longer is better: σ estimated from a
            handful of windows carries its own sampling error, and the first
            analysis window of a run tends to read low (the acquisition buffer
            is still filling), which inflates σ and shrinks every later z-score.
            Measured on synthetic EEG band power, the spread of the resulting
            trace was ~0.5 at ``warmup=8`` and ~1.0 at 60. ``alpha`` is the
            forgetting factor of the discounted Welford update for μ and σ,
            in [0, 1): ``0.0`` freezes them after
            warmup (recommended for most NF protocols); values in [0.01, 0.1]
            add slow adaptation.

            .. versionadded:: 1.4.0
               Replaces ``zscore_normalize``, ``zscore_warmup`` and
               ``zscore_alpha``.
        signal_smoothing : float, default 0.25
            Exponential moving average (EMA) factor applied to each NF feature
            value before it is stored and displayed.  Controls the trade-off
            between signal smoothness and responsiveness:

            * ``1.0`` — no smoothing; raw per-window estimate passed through.
            * ``0.5`` — moderate smoothing; each value is 50 % new + 50 % history.
            * ``0.1`` — heavy smoothing; very slow response to rapid changes.

            The EMA is applied after z-score normalisation (if enabled) and
            before protocol evaluation, so protocols see the smoothed value.
            A protocol's own ``smoothing`` counts the other way, as the
            previous value's weight: 0.75 there is 0.25 here.
        viewers : str | list of str | None, default None
            The live windows to open, among ``"nf"`` (:class:`~mne_rt.viz.NFPlot`,
            the NF monitor), ``"raw"`` (:class:`~mne_rt.viz.RawPlot`, the
            scrolling M/EEG), ``"topo"`` (:class:`~mne_rt.viz.TopomapPlot`, band
            power on the scalp; needs a montage), ``"psd"``
            (:class:`~mne_rt.viz.PSDPlot`, the power spectrum),
            ``"spectrogram"`` (:class:`~mne_rt.viz.SpectrogramPlot`, power over
            time and frequency), ``"operator"``
            (:class:`~mne_rt.viz.OperatorPanel`, the experimenter's window: the
            session's state, each channel's signal quality, and controls to
            pause the feedback, mark events, add notes and end the session,
            saved as ``"operator"`` in the session's JSON), ``"brain"``
            (:class:`~mne_rt.viz.BrainPlot`, needs a fitted inverse operator;
            it draws the ``fsaverage`` of ``subjects_fs_dir``, or MNE's without
            one) and ``"connectivity"`` (:class:`~mne_rt.viz.ConnectivityPlot`,
            the pairs each connectivity modality computes; ignored, with a
            warning, when none runs). ``None`` opens ``["nf", "raw"]``; ``[]``
            opens none, for a headless run.

            .. versionadded:: 1.4.0
               Replaces ``show_nf_signal``, ``show_raw_signal``, ``show_topo``,
               ``show_brain_activation`` and ``show_connectivity``.
        viewer_options : dict | None, default None
            Each viewer's options, as ``{viewer: {option: value}}``:

            * ``"nf"``: ``"time_window"`` (s, default 30.0), the visible time
              range; ``"smoothing"`` (default 0.3), an extra EMA factor applied
              only in the plot (``1.0`` shows the ``signal_smoothing``-filtered
              values as they are; stored values and protocols are unaffected).
            * ``"topo"``: ``"bands"`` (``{label: (f_low, f_high)}``, default the
              δ/θ/α/β/γ bands); ``"smoothing"`` (default 1.0, none, so transient
              artifacts stay visible).
            * ``"psd"``: ``"fmin"`` and ``"fmax"`` (Hz, default 1.0 and 45.0);
              ``"band"`` (Hz, the band shaded and searched for a peak; default
              the first modality's ``frange``); ``"log"`` (default True, power
              in dB); ``"smoothing"`` (default 0.5). The baseline's spectrum is
              drawn under the windows'.
            * ``"spectrogram"``: ``"fmin"`` and ``"fmax"`` (Hz, default 1.0 and
              45.0); ``"band"`` (Hz, marked; default the first modality's
              ``frange``); ``"span"`` (seconds shown: 30, 60, 120 or 300;
              default 60); ``"relative"`` (default False: power in dB; True:
              change from the baseline's, in dB).
            * ``"operator"``: ``"marks"`` (up to 9 labels for one-click marks,
              on the keys 1 to 9; default ``("blink", "movement", "talking")``).
            * ``"brain"``: ``"surf"`` (``"inflated"``, ``"pial"``, ``"white"``,
              ``"sphere"`` or ``"flat"``; default ``"inflated"``); ``"mode"``
              (``"power"``, source power in ``"freq_range"``, or
              ``"activation"``, mean amplitude; its window can change it);
              ``"freq_range"`` (Hz, default (8.0, 13.0)); ``"smoothing"``
              (default 0.3, blending consecutive frames).

            Unknown viewers or options are refused.

            .. versionadded:: 1.4.0
               Replaces ``time_window``, ``display_smoothing``, ``topo_bands``,
               ``topo_display_smoothing``, ``brain_surf``, ``brain_mode``,
               ``brain_freq_range`` and ``brain_display_smoothing``.
        arrange_windows : bool, default True
            Tile the windows this opens over the screen, the NF display first
            and widest, each no larger than the screen allows. ``False``
            leaves them where the window manager puts them, for instance to
            arrange a participant's and an experimenter's screen by hand.
            A combination of windows tiled before reopens as it was left, with
            the changes you made; :func:`mne_rt.viz.forget_window_positions`
            forgets them.

            .. versionadded:: 1.3.0
            .. versionchanged:: 1.4.0
               A combination of windows tiled before reopens as it was left.
        track : dict | None, default None
            Signal-quality measures to track, as ``{measure: setting}``:

            * ``"artifact_rate"``: the peak-to-peak amplitude in µV (or
              ``True`` for 100) above which a window counts as artifactual;
              magnetometers use 4000 fT and gradiometers 4000 fT/cm, and
              non-brain channels (EOG, ECG, EMG, stim, fNIRS and the like) are
              not checked. The fraction of such windows is stored as
              :attr:`artifact_rate`, and each window's verdict as
              :attr:`window_artifact`.
            * ``"snr"``: the "signal" band ``(f_low, f_high)`` in Hz (or
              ``True`` for (8.0, 13.0)); each window's band power over
              broadband noise power, in dB, is stored as :attr:`snr_data`.
            * ``"bad_channels"``: ``True``, or a dict of
              :class:`~mne_rt.tools.BadChannelDetector`'s parameters. Every
              window updates the detector; once it holds ``history_windows``
              windows, a channel it finds bad is reported once and listed in :attr:`bad_channels_found`, with the window it
              was found in. It stays in the analysis, as what was fitted on the
              channels would no longer apply without it: to leave channels out,
              call :meth:`find_bad_channels` before the session.
            * ``"bad_windows"``: ``True``, or a dict of
              :class:`~mne_rt.tools.RiemannianPotatoDetector`'s parameters. The
              detector is fitted on the baseline, filtered as the windows are,
              and tests each window before artifact correction, on the data it
              was fitted on. A window outside
              it is rejected: its values are recorded as NaN (``n/a`` in the
              files), no protocol is evaluated, nothing is sent or shown, and the
              z-scoring and smoothing skip it. The fraction is stored as
              :attr:`bad_window_rate`, and each window's verdict as
              :attr:`window_rejected`. Needs ``pyriemann``.

            ``None`` tracks the artifact rate at 100 µV; ``{}`` tracks nothing.

            .. versionadded:: 1.4.0
               Replaces ``track_artifact_rate``, ``artifact_threshold_uv``,
               ``track_snr`` and ``snr_frange``; ``"bad_channels"`` and
               ``"bad_windows"`` are new.
        outputs : list | None, default None
            Where each window's NF values are sent: any number of
            :class:`~mne_rt.osc.OSCSender` (broadcast over OSC) and
            :class:`~mne_rt.lsl_output.LSLSender` (an LSL outlet; faster and
            more reliable than OSC for same-machine feedback) objects; and
            :class:`~mne_rt.monitor.SessionMonitor`, which serves the session's
            state read-only over HTTP, for an operator outside the room.

            .. versionadded:: 1.4.0
               Replaces ``osc_sender`` and ``lsl_sender``.
        save : str | tuple of str | None, default None
            The files to write besides the session JSON: ``"tsv"``, the
            per-window values as a BIDS ``_beh.tsv`` table with a ``_beh.json``
            sidecar (an ``onset`` and ``duration`` column per window, so the
            trace can be aligned against a stimulus log without assuming a
            regular grid), and ``"raw"``, the pre-correction M/EEG of the
            session as FIF (large; for offline re-analysis or provenance).
            ``None`` saves ``("tsv",)``; ``()`` neither.

            .. versionadded:: 1.4.0
               Replaces ``save_tsv`` and ``save_raw``.
        run : int | None, default None
            BIDS ``run-`` index for the output filenames, 1-based.  ``None``
            omits the entity, which is the behaviour of earlier versions.
            :meth:`run_blocks` sets it per block, so one block no longer
            overwrites the previous one's files.
        disconnect : bool, default True
            Disconnect the stream once the session has been saved.  ``False``
            keeps it open for a following block; see :meth:`run_blocks`.
        ref_channel : str, default "Fp1"
            Reference channel used for LMS artifact correction
            (``artifact_correction="lms"`` only).  Ignored for all other
            correction methods.
        estimate_delays : bool, default False
            Measure and save per-step timing (acquisition, artifact
            correction, feature extraction) and the end-to-end latency: how old
            each window's newest sample is when the window is read and when its
            outputs have been sent, in :attr:`latencies` (seconds). Latencies
            need the stream's timestamps on this machine's clock: an array, a
            mock player, or ``processing_flags`` with clocksync.
        verbose : bool | str | None, default None
            Override the instance-level verbosity for this call.
        **kwargs
            The parameters of 1.3 that the groups above replace, each with a
            FutureWarning naming its replacement. They will be removed in 1.5.

        Raises
        ------
        NotImplementedError
            If a requested ``modality`` is not implemented.
        ValueError
            If a source-space modality is requested together with non-``None``
            ``picks``.
        RuntimeError
            If ``artifact_correction="gedai"`` but
            :meth:`fit_gedai` has not been called, or
            ``artifact_correction="orica"`` without a blink template from
            :meth:`get_blink_template`.
        Exception
            Whatever ended the acquisition loop early — a stream that stopped
            delivering data, a modality that raised — re-raised unchanged once
            the session has been saved and the windows closed. What was recorded
            before the failure is kept in :attr:`nf_data` and written to disk,
            exactly as for a successful run. If saving fails too, that is
            logged and added to the exception as a note.
        KeyboardInterrupt
            On Ctrl-C during a headless run, once the run has been stopped and
            what was recorded saved.
        RuntimeError
            If the acquisition thread has not stopped 10 s after the run ended:
            something it waits on is stuck. The session is saved up to the
            last whole window first.

        Notes
        -----
        Output files written under ``<subjects_dir>/sub-<ID>/ses-<session>/``:

        * ``beh/<stem>_beh.json`` — NF feature time-series plus session metadata
        * ``beh/<stem>_beh.tsv`` — the same as a BIDS behavioural table
        * ``delays/<stem>_delays.json`` — per-step timing (only when
          ``estimate_delays=True``)
        * ``eeg/<stem>_eeg.fif`` — pre-correction M/EEG (only when ``save``
          includes ``"raw"``)

        where ``<stem>`` is ``sub-<ID>_ses-<session>_task-neurofeedback``, with
        ``_run-<NN>`` appended when ``run`` is given.

        Each call adds the run's reward rate per modality with a protocol to
        :attr:`run_history`, which the next call's NF window shows beside its
        own.

        Examples
        --------
        Single-modality alpha-power NF with brain activation::

            nf.record_main(
                duration=300,
                modality="sensor_power",
                viewers=["nf", "raw", "brain"],
            )

        Multi-modality session with custom parameters::

            nf.record_main(
                duration=600,
                modality=["sensor_power", "erd_ers", "laterality"],
                modality_params={"sensor_power": {"frange": [10, 12]}},
                normalize=True,
                viewers=["nf"],
            )

        .. versionadded:: 1.0.0
        """
        o = _record_options.resolve(
            viewers=viewers,
            viewer_options=viewer_options,
            normalize=normalize,
            track=track,
            outputs=outputs,
            save=save,
            deprecated=kwargs,
        )
        show_nf_signal = "nf" in o.viewers
        show_raw_signal = "raw" in o.viewers
        show_topo = "topo" in o.viewers
        show_brain_activation = "brain" in o.viewers
        show_connectivity = "connectivity" in o.viewers
        show_psd = "psd" in o.viewers
        show_spec = "spectrogram" in o.viewers
        show_operator = "operator" in o.viewers
        self._operator_ended = False
        psd_options = o.viewer_options["psd"]
        spec_options = o.viewer_options["spectrogram"]
        time_window = o.viewer_options["nf"]["time_window"]
        display_smoothing = o.viewer_options["nf"]["smoothing"]
        topo_bands = o.viewer_options["topo"]["bands"]
        topo_display_smoothing = o.viewer_options["topo"]["smoothing"]
        brain_surf = o.viewer_options["brain"]["surf"]
        brain_mode = o.viewer_options["brain"]["mode"]
        brain_freq_range = o.viewer_options["brain"]["freq_range"]
        brain_display_smoothing = o.viewer_options["brain"]["smoothing"]
        zscore_normalize = o.normalize is not None
        zscore_warmup = (o.normalize or _record_options.NORMALIZE)["warmup"]
        zscore_alpha = (o.normalize or _record_options.NORMALIZE)["alpha"]
        track_artifact_rate = "artifact_rate" in o.track
        artifact_threshold_uv = o.track.get("artifact_rate", 100.0)
        track_snr = "snr" in o.track
        snr_frange = o.track.get("snr")
        osc_senders, lsl_senders = o.osc, o.lsl
        monitors = o.monitors
        self.feedback_outputs = ["osc"] * bool(osc_senders) + ["lsl"] * bool(lsl_senders)
        save_raw, save_tsv = "raw" in o.save, "tsv" in o.save
        bad_channel_params = o.track.get("bad_channels")
        bad_window_params = o.track.get("bad_windows")

        self.duration = duration
        self.modality = modality
        self.picks = picks
        self.modality_params = modality_params
        self.winsize = winsize
        # ceil, the length Stream.get_data(winsize) returns: with any other, the
        # length check below drops every window.
        self.window_size_s = int(np.ceil(winsize * self.rec_info["sfreq"]))
        self.estimate_delays = estimate_delays
        self._sfreq = self.rec_info["sfreq"]
        self.show_nf_signal = show_nf_signal
        if zscore_alpha < 0.0 or zscore_alpha >= 1.0:
            raise ValueError(f"normalize's alpha must be in [0, 1), got {zscore_alpha}.")
        if zscore_warmup < 2:
            raise ValueError(f"normalize's warmup must be at least 2, got {zscore_warmup}.")
        if not (0.0 < signal_smoothing <= 1.0):
            raise ValueError("`signal_smoothing` must be in (0, 1].")

        self._session_start_time = datetime.datetime.now(datetime.timezone.utc)
        # `run-` comes after `task-` in BIDS, so the whole stem is built in one
        # place rather than assembled from a prefix at each output path.
        self._session_stem = _build_bids_stem(
            self.subject_id,
            self.session,
            "neurofeedback",
            None if run is None else f"{int(run):02d}",
        )
        self._ensure_dirs(include_delays=estimate_delays)

        # Artifact correction setup
        ref_ch_idx: Optional[int] = None
        if self.artifact_correction == "lms":
            # indexes the acquired window, which excludes bads
            if ref_channel in self.rec_info["bads"]:
                raise ValueError(
                    f"LMS's reference channel {ref_channel!r} is marked bad (by "
                    "find_bad_channels() or by hand), so it is not in the windows. Check its "
                    "electrode, or remove it from nf.rec_info['bads'] to use it anyway."
                )
            ref_ch_idx = self._acquired_ch_names().index(ref_channel)
            # One filter for the session, so its weights carry from window to window.
            _lms = AdaptiveLMSFilter(ref_ch_idx=ref_ch_idx, sfreq=self._sfreq)
        elif self.artifact_correction == "orica":
            _orica_template = self._orica_setup()
        elif self.artifact_correction == "cwl":
            if not hasattr(self, "cwl") or self.cwl is None:
                raise RuntimeError(
                    "Call fit_cwl() after baseline recording before starting a CWL session."
                )
            if not getattr(self.cwl, "reference_picks", None):
                raise RuntimeError("Call fit_cwl() before starting a CWL session.")
        elif self.artifact_correction == "gedai":
            if not hasattr(self, "gedai") or self.gedai is None:
                raise RuntimeError(
                    "Call fit_gedai() after baseline recording before starting a gedai session."
                )
            if not isinstance(self.gedai, AdaptiveMultibandGEDAIDenoiser):
                # Single band: it removes the components with a blink's map,
                # chosen once, as the fit does not change during the session.
                _gedai_idx = self.gedai.find_artifact_components(
                    self._blink_template_on_analysed("gedai"), 0.7
                )[0]
        elif self.artifact_correction == "asr":
            if not hasattr(self, "asr") or self.asr is None:
                raise RuntimeError(
                    "Call fit_asr() after baseline recording before starting an ASR session."
                )
            asr_len = getattr(self.asr, "window_len_", None)
            if asr_len is None:
                raise RuntimeError("Call fit_asr() before starting an ASR session.")
            if not 0.75 <= winsize / asr_len <= 1.33:
                logger.warning(
                    "ASR was calibrated on %.2f s windows but the session's are %.2f s, "
                    "so it will change clean windows (shorter) or miss artifacts "
                    "(longer): pass window_len=%.2f to fit_asr().",
                    asr_len,
                    winsize,
                    winsize,
                )
        elif self.artifact_correction == "maxwell":
            if not hasattr(self, "maxwell_filter") or self.maxwell_filter is None:
                raise RuntimeError(
                    "Call fit_maxwell() before record_main() to initialise Maxwell filtering."
                )

        _corr_last_ts = [None]  # the newest sample LMS or ORICA has adapted on

        # Signal-quality detectors, set up before the session so a missing
        # baseline or package stops it here rather than at its first window.
        _channel_detector = None
        if bad_channel_params is not None:
            from mne_rt.tools import BadChannelDetector

            _channel_detector = BadChannelDetector(
                mne.pick_info(self.rec_info, self._analysed_picks()), **bad_channel_params
            )
        _potato = None
        if bad_window_params is not None:
            _potato = self._fit_potato(bad_window_params, winsize)

        # A name may carry an instance label ("source_connectivity@theta"): the base
        # picks the config and method, the full name keys the instance's state.
        specs = [parse_modality(m) for m in ([modality] if isinstance(modality, str) else modality)]
        mods = [s.name for s in specs]
        _dupes = sorted({m for m in mods if mods.count(m) > 1})
        if _dupes:
            raise ValueError(
                f"Modality name(s) {_dupes} listed more than once. Give each instance a "
                f"distinct label — e.g. {_dupes[0] + MODALITY_SEP + 'alpha'!r} and "
                f"{_dupes[0] + MODALITY_SEP + 'theta'!r} — so their values, smoothing, "
                "z-score state and protocols stay separate."
            )
        self._mods = mods
        self._mod_specs = specs

        # Validated before the thread pool and Qt windows exist: record_main has no
        # teardown for them.
        _by_condition = {
            k: v
            for k, v in (protocol.items() if isinstance(protocol, dict) else ())
            if isinstance(v, dict)
        }
        _all_protos = (
            [protocol]
            if not isinstance(protocol, dict)
            else [
                p for v in protocol.values() for p in (v.values() if isinstance(v, dict) else [v])
            ]
        )
        for _proto in _all_protos:
            if _proto is not None and needs_two_values(_proto):
                raise ValueError(
                    f"{type(_proto).__name__} evaluates two values at once (one band up, "
                    "one down), but record_main gives a protocol one value per window. "
                    "Give each band its own modality and protocol, or combine them with "
                    "a combiner."
                )
        if isinstance(protocol, dict):
            _valid_keys = mods + ([combined_name] if combiner is not None else [])
            for _key in protocol:
                if _key in _valid_keys:
                    continue
                # Protocols are stateful, so one object cannot serve several instances:
                # refuse a base name that has instances rather than expand it.
                _insts = sorted({s.name for s in specs if s.is_instanced and s.base == _key})
                if _insts:
                    raise ValueError(
                        f"Protocol key {_key!r} names a base modality with {len(_insts)} "
                        f"active instance(s) ({', '.join(_insts)}). Protocols are stateful, "
                        "so give each instance its own protocol object rather than sharing "
                        "one between them."
                    )
                _hint = ""
                if _key in (getattr(self, "marker_id", {}) or {}):
                    _hint = (
                        f" It is a condition: give one protocol per condition as "
                        f"{{{_valid_keys[0]!r}: {{{_key!r}: protocol, ...}}}}."
                    )
                raise ValueError(
                    f"Protocol key {_key!r} does not name an active modality. "
                    f"Valid keys are {_valid_keys}.{_hint}"
                )

        if _by_condition:
            if getattr(self, "marker_stream", None) is None:
                raise RuntimeError(
                    "A protocol per condition needs a marker stream to label the windows. "
                    "Call connect_marker_stream() (or connect_marker_array()) first."
                )
            _known = set(getattr(self, "marker_id", {}) or {})
            for _key, _per in _by_condition.items():
                if not _known:
                    # Without a map, a window's label is its marker's code.
                    _names = [c for c in _per if not str(c).lstrip("-").isdigit()]
                    if _names:
                        raise ValueError(
                            f"Protocol condition(s) {_names} for {_key!r} can never match: "
                            "the marker stream has no marker_id map, so windows are "
                            "labelled by their marker's code. Pass marker_id to "
                            "connect_marker_stream(), or key the protocols by code."
                        )
                _unknown = [c for c in _per if c not in _known]
                if _known and _unknown:
                    raise ValueError(
                        f"Protocol condition(s) {_unknown} for {_key!r} are not in the "
                        f"marker stream's marker_id map, whose labels are {sorted(_known)}."
                    )

        if gate_conditions is not None:
            if getattr(self, "marker_stream", None) is None:
                raise RuntimeError(
                    "`gate_conditions` needs a marker stream to gate on. Call "
                    "connect_marker_stream() (or connect_marker_array()) first."
                )
            gate_conditions = list(gate_conditions)
            if not gate_conditions:
                raise ValueError(
                    "`gate_conditions` is empty, which would mute the entire session. "
                    "Pass None to leave feedback ungated."
                )
            _known = set(getattr(self, "marker_id", {}) or {})
            _unknown = [c for c in gate_conditions if c not in _known]
            if _known and _unknown:
                raise ValueError(
                    f"Condition(s) {_unknown} are not in the marker stream's marker_id "
                    f"map, whose labels are {sorted(_known)}. A condition that never "
                    "matches would mute the whole session silently."
                )

        # Snapshot the marker high-water mark here, before the slow setup below,
        # not when the thread starts: markers arriving during setup are this run's.
        _marker_reader = _MarkerReader(
            getattr(self, "marker_stream", None),
            getattr(self, "_marker_ch_idx", 0),
            getattr(self, "_marker_labels", {}) or {},
            one_hot=getattr(self, "_marker_one_hot", False),
        )
        _marker_start_condition = _marker_reader.mark_start()

        self.executor = ThreadPoolExecutor(max_workers=len(mods))
        self.mod_params_dict = {
            s.name: get_params(self.config_file, s.base, self.modality_params, instance=s.name)
            for s in specs
        }
        precomps: list[dict] = []
        nf_fns: list = []
        for s in specs:
            self.params = self.mod_params_dict[s.name]
            fn = getattr(self, f"_{s.base}", None)
            if not callable(fn):
                raise NotImplementedError(f"Modality '{s.base}' is not implemented.")
            # Test the base, not the full name: "sensor_power@source" is a sensor
            # modality whose label happens to read "source".
            if "source" in s.base and picks is not None:
                raise ValueError("'picks' must be None for source-space modalities.")
            prep = getattr(self, f"_{s.base}_prep", None)
            precomps.append(prep() if callable(prep) else {})
            nf_fns.append(fn)
        # Not the last instance's params, for anything that reads it at window time.
        self.params = None
        # Reported as their shift since the latest marker: the reference is the first
        # value after it, so each trial starts from 0.
        _trial_mods = {
            s.name
            for s in specs
            if s.base == "scp" and self.mod_params_dict[s.name].get("baseline") == "trial"
        }
        if _trial_mods and getattr(self, "marker_stream", None) is None:
            self.executor.shutdown(wait=False)
            raise RuntimeError(
                "scp with baseline='trial' measures each trial from its marker, so it needs "
                "a marker stream. Call connect_marker_stream() (or connect_marker_array()) "
                "first."
            )
        _trial_ref: dict[str, float] = {}
        # Waiting for a trial's reference: the session's start counts as a trial start.
        _trial_pending = set(_trial_mods)
        # Computed after the session, which it must neither delay nor change.
        self._baseline_ref, self._baseline_ref_note = None, "the session did not finish"

        # Visualization setup (main thread)

        scales_dict = {
            "sensor_power": self._SENSOR_POWER_SCALE[self.data_type],
            "band_ratio": 4.0,
            "source_power": 3e-2,
            "sensor_connectivity": 1.0,
            "source_connectivity": 1.0,
            "connectivity_ratio": 4.0,
            "sensor_graph": 1.0,  # edge weights, normalised to [0, 1]
            "source_graph": 1.0,  # edge weights, scaled to [0, 1]
            "entropy": 3.0,
            "argmax_freq": 8.0,
            "peak_alpha_freq": 13.0,
            "individual_peak_power": self._SENSOR_POWER_SCALE[self.data_type],
            "cfc_sensor": 1.0,
            "erd_ers": 50.0,
            "laterality": 2.0,
            "hjorth": 2.0,  # complexity, 1 for a sine
            "spectral_centroid": 5.0,
            "scp": 50e-6,
            "decode": 1.0,
            "instantaneous_phase": 3.2,  # radians, |phase| <= pi
            "microstates": 1.0,  # timecov / gev / mean_corr lie in [0, 1]
            "laterality_erd_ers": 50.0,
        }
        # NFPlot looks up every displayed name in scales_dict: an instance takes its
        # base's scale unless given its own.
        for s in specs:
            if s.base == "hjorth" and self.mod_params_dict[s.name].get("measure") == "mobility":
                scales_dict.setdefault(s.name, 13.0)  # Hz
            if s.name not in scales_dict and s.base in scales_dict:
                scales_dict[s.name] = scales_dict[s.base]
        if zscore_normalize:
            # Normalised traces are unitless: scale 1, not a 1e-12 band-power scale.
            # During warmup the raw value passes through and sits near 0.
            scales_dict = dict.fromkeys(scales_dict, 1.0)
        # NFPlot looks every displayed modality up in scales_dict, so the
        # combined trace needs an entry of its own.
        if combiner is not None:
            if not callable(getattr(combiner, "combine", None)):
                raise TypeError(
                    "`combiner` must expose a combine(values) method "
                    f"(see mne_rt.FeatureCombiner); got {type(combiner).__name__}."
                )
            # The combined trace shares namespaces with the modalities, the
            # per-modality scales and labels, and the columns save() writes.
            _reserved = set(mods) | {"snr_db"} | set(scales_dict)
            if combined_name in _reserved or combined_name.startswith(
                ("reward_", "rewarded_", "threshold_")
            ):
                raise ValueError(
                    f"`combined_name` {combined_name!r} is already in use — it collides with "
                    "an active modality, a built-in modality name (whose display scale and "
                    "axis label it would inherit), or a reserved output column "
                    "('snr_db', 'reward_*', 'rewarded_*', 'threshold_*'). Choose another."
                )
            expected = getattr(combiner, "features", None)
            missing = [f for f in (expected or []) if f not in mods]
            if missing:
                # A feature naming a base modality that is only present as
                # instances is the likely mistake; say which ones it could mean.
                hint = ""
                _cands = sorted({s.name for s in specs if s.is_instanced and s.base in missing})
                if _cands:
                    hint = f" Did you mean {_cands}?"
                raise ValueError(
                    f"{type(combiner).__name__} expects feature(s) {missing}, which are not "
                    f"among the active modalities {mods}.{hint}"
                )
            if isinstance(combiner, ZScoredNormCombiner):
                pass  # normalises each feature itself; nothing to advise
            elif isinstance(combiner, GeometricMeanCombiner):
                if zscore_normalize:
                    warn(
                        "GeometricMeanCombiner takes the log of each value, so it needs "
                        "positive inputs, but z-scores are negative in roughly half of all "
                        "windows. Each negative feature is dropped from that window's "
                        "product (or clipped, if you set `floor`), so the combined trace "
                        "is a geometric mean over a different subset of features from one "
                        "window to the next — a discontinuous signal that is hard to "
                        "interpret and harder to reward — and 0.0 whenever every feature "
                        "is negative. Use ZScoredNormCombiner to mix features of different "
                        "scale, or keep normalize=False and feed "
                        "GeometricMeanCombiner strictly positive features.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            elif not zscore_normalize:
                warn(
                    f"{type(combiner).__name__} blends its features in their native units. "
                    "If they differ in scale — band power is ~1e-11 V²/Hz while a laterality "
                    "index is ~1 — the largest one dominates the combined value. Pass "
                    "normalize=True, or use ZScoredNormCombiner, if that applies "
                    "to the modalities you are combining.",
                    RuntimeWarning,
                    stacklevel=2,
                )

            # Each record_main resets its own z-score state; resetting the combiner's too
            # keeps the two in step across run_blocks.
            if callable(getattr(combiner, "reset", None)):
                combiner.reset()

        # The combined trace is a modality as far as the plot, the protocols, the
        # feedback outputs and the saved data are concerned.
        _display_mods = mods + [combined_name] if combiner is not None else list(mods)

        # Built once. The OSC-safe separator can make two names collide, which the
        # send path cannot report without risking acquisition.
        _osc_names = [osc_address_name(m) for m in _display_mods]
        _send_warned: set = set()  # each sender's first failure only, by id
        _raw_feed_warned = [False]
        # Each read resets the stream's new-sample count, so the raw feed sends what
        # is newer than this timestamp.
        _raw_last_ts = [-np.inf]

        def _feed_raw(win: np.ndarray, ts: np.ndarray) -> None:
            new = ts > _raw_last_ts[0]
            if not new.any():
                return
            _raw_last_ts[0] = float(ts[new][-1])
            try:
                raw_queue.put_nowait(win[:, new])
            except _queue.Full:
                pass

        # Rows of a full fetch (`_read_window(all_channels=True)`, every channel in
        # rec_info order) holding the analysed channels and the displayed ones.
        _all_names = list(self.rec_info["ch_names"])
        _pick_rows = [_all_names.index(ch) for ch in self._acquired_ch_names()]
        _good_rows = [_all_names.index(ch) for ch in self._acquired_ch_names(use_picks=False)]
        _picks_all = _pick_rows == _good_rows
        if (
            not _picks_all
            and self.artifact_correction is not None
            and (show_topo or show_brain_activation)
        ):
            logger.info(
                "The topomap and brain displays cover every good channel, but "
                "artifact correction runs on `picks` only, so they show the "
                "uncorrected signal."
            )
        if osc_senders:
            if len(set(_osc_names)) != len(_osc_names):
                _clash = sorted({n for n in _osc_names if _osc_names.count(n) > 1})
                raise ValueError(
                    f"Modality names collide once sanitised for OSC: {_clash}. "
                    "Rename an instance label so the addresses stay distinct."
                )
            # Say so rather than silently publishing to a different address than
            # the name would suggest.
            _renamed = {m: n for m, n in zip(_display_mods, _osc_names) if m != n}
            if _renamed:
                warn(
                    "These names are not valid in an OSC address and are sent to a "
                    f"sanitised one instead: {_renamed}. Subscribe to the address on "
                    "the right.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        if combiner is not None:
            # A z-scored blend sits around 1; a raw blend keeps its inputs' scale, of
            # which the largest is the closest guess.
            _default_scale = 1.0 if zscore_normalize else max(scales_dict.get(m, 1.0) for m in mods)
            scales_dict.setdefault(combined_name, _default_scale)

        nf_plot: Optional[NFPlot] = None
        raw_plot: Optional[RawPlot] = None
        topo_plot: Optional[TopomapPlot] = None
        psd_plot: Optional[PSDPlot] = None
        brain_plot: Optional[BrainPlot] = None
        brain_kernel: Optional[tuple[np.ndarray, list[np.ndarray]]] = None

        # Before any window shows, so none is left open behind the error.
        _psd_types = {"eeg", "mag", "grad", "seeg", "ecog", "dbs"}
        for _name, _on, _opts in (
            ("psd", show_psd, psd_options),
            ("spectrogram", show_spec, spec_options),
        ):
            if not _on:
                continue
            if not set(self._acquired_info(use_picks=False).get_channel_types()) & _psd_types:
                raise ValueError(
                    f'The "{_name}" viewer needs EEG, MEG, sEEG, ECoG or DBS channels.'
                )
            if not _opts["fmin"] < min(_opts["fmax"], self._sfreq / 2):
                raise ValueError(
                    f'viewer_options["{_name}"]: fmin ({_opts["fmin"]} Hz) must be below fmax '
                    f"and Nyquist ({self._sfreq / 2} Hz)."
                )

        if show_brain_activation:
            # Before any window shows: without an inverse operator _push_brain draws
            # nothing, and a cold cache would fetch the anatomy behind open windows.
            self._ensure_head_model("The brain-activation display", need_inverse=True)
            brain_kernel = self._brain_kernel()

        _conn_mods = [s.name for s in specs if s.base in _CONNECTIVITY_MODALITIES]
        if show_connectivity and not _conn_mods:
            logger.warning(
                'The "connectivity" viewer: none of %s computes connectivity; no window.',
                [s.name for s in specs],
            )
            show_connectivity = False
        needs_qt = (
            show_nf_signal
            or show_brain_activation
            or show_raw_signal
            or show_topo
            or show_connectivity
            or show_psd
            or show_spec
            or show_operator
        )
        app = None

        if needs_qt:
            # Here: mne_rt imports without Qt. Read off mne_rt.viz, where the tests
            # replace them.
            from mne_rt import viz

            viz.require_qt("record_main's windows")
            self._opened_windows = True
            from pyqtgraph.Qt import QtWidgets

            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

        if show_nf_signal:
            nf_plot = viz.NFPlot(
                modalities=_display_mods,
                scales_dict=scales_dict,
                sfreq=30.0,  # pump timer rate drives display at 30 fps
                time_window=time_window,
                display_smoothing=display_smoothing,
                # Its row shows each modality's part of it (contributions()).
                combined=combined_name if combiner is not None else None,
                # z-scored values and thresholds are in standard deviations
                units={
                    m: "z" if zscore_normalize else _unit_for(m, self.mod_params_dict.get(m))
                    for m in _display_mods
                },
                past_runs=list(getattr(self, "run_history", [])),
            )
            nf_plot.show()

        if show_topo:
            # Every channel, bads included, which the topomap interpolates; it
            # is fed windows of the good ones and puts them in place itself.
            topo_plot = viz.TopomapPlot(
                info=self.rec_info,
                sfreq=self._sfreq,
                bands=topo_bands,
                display_smoothing=topo_display_smoothing,
            )
            topo_plot.show()

        if show_brain_activation:
            brain_plot = viz.BrainPlot(
                subjects_fs_dir=self.subjects_fs_dir,
                clim=[0, 0.6],
                surf=brain_surf,
                display_smoothing=brain_display_smoothing,
            )
            brain_plot.set_band(None if brain_mode == "activation" else tuple(brain_freq_range))

        if show_raw_signal:
            # Every good channel, not just `picks`: the viewer is for checking
            # the whole recording, and its feed below fetches without picks.
            raw_plot = viz.RawPlot(
                ch_names=self._acquired_ch_names(use_picks=False),
                sfreq=self._sfreq,
                info=self._acquired_info(use_picks=False),
            )
            raw_plot.show()

        # The PSD and spectrogram viewers mark the first modality's band unless
        # a band is given, and compare with the baseline filtered as the stream.
        _first_band = None
        for _s in specs:
            _fr = (self.mod_params_dict.get(_s.name) or {}).get("frange")
            if _fr is not None and np.shape(_fr) == (2,):
                _first_band = tuple(float(f) for f in _fr)
                break

        def _viewer_baseline() -> Optional[np.ndarray]:
            if getattr(self, "raw_baseline", None) is None:
                return None
            _base = self.raw_baseline.get_data(picks=self._acquired_ch_names(use_picks=False))
            # Already filtered when recorded after the stream's filters were on.
            if getattr(self, "_prefiltered_baseline", None) is not self.raw_baseline:
                _base = self._filter_as_stream(_base, float(self.raw_baseline.info["sfreq"]))
            return _base

        if show_psd:
            # Every good channel, as RawPlot.
            _psd_band = psd_options["band"] if psd_options["band"] is not None else _first_band
            psd_plot = viz.PSDPlot(
                info=self._acquired_info(use_picks=False),
                sfreq=self._sfreq,
                fmin=psd_options["fmin"],
                fmax=psd_options["fmax"],
                band=_psd_band,
                log=psd_options["log"],
                display_smoothing=psd_options["smoothing"],
            )
            try:
                _base = _viewer_baseline()
                if _base is not None:
                    psd_plot.set_baseline(_base, n_times=self.window_size_s)
            except Exception:
                logger.warning("The PSD viewer could not draw the baseline.", exc_info=True)
            psd_plot.show()

        spec_plot: Optional[SpectrogramPlot] = None
        if show_spec:
            spec_plot = viz.SpectrogramPlot(
                info=self._acquired_info(use_picks=False),
                sfreq=self._sfreq,
                step=winsize / 2.0,  # a column per hop
                fmin=spec_options["fmin"],
                fmax=spec_options["fmax"],
                span=float(spec_options["span"]),
                band=spec_options["band"] if spec_options["band"] is not None else _first_band,
                relative=spec_options["relative"],
            )
            try:
                _base = _viewer_baseline()
                if _base is not None:
                    spec_plot.set_baseline(_base, n_times=self.window_size_s)
            except Exception:
                logger.warning("The spectrogram could not use the baseline.", exc_info=True)
            spec_plot.show()

        conn_plot: Optional[ConnectivityPlot] = None
        if show_connectivity:
            conn_plot = viz.ConnectivityPlot(
                ch_names=self._acquired_ch_names(),
                info=self._acquired_info(),
                rate=2.0 / winsize,  # one update per hop, half a window
            )
            conn_plot.show()

        # The operator's marks and notes, (stream time, kind, text), and the
        # pause it asks for, which withholds feedback as a closed gate does.
        _op_events: list[tuple[float, str, str]] = []
        _op_paused = threading.Event()
        op_panel: Optional[OperatorPanel] = None
        if show_operator:
            op_panel = viz.OperatorPanel(
                self._acquired_ch_names(),
                self._acquired_info(),
                duration=duration,
                modalities=list(_display_mods),
                marks=tuple(o.viewer_options["operator"]["marks"]),
            )
            op_panel.show()

        if needs_qt and arrange_windows:
            # Tiled over the screen, the participant's NF window first, instead
            # of each at its own size wherever the window manager put it.
            tile_windows(
                [
                    nf_plot,
                    topo_plot,
                    psd_plot,
                    spec_plot,
                    brain_plot.plotter.app_window if brain_plot is not None else None,
                    raw_plot,
                    conn_plot,
                    op_panel,
                ]
            )

        # Once per connection: mne-lsl appends to the filter chain and ArrayStream
        # filters its array in place, so each record_main would filter again.
        if not getattr(self, "_filters_applied", False):
            if self.bandpass_freq is not None:
                self.stream.filter(l_freq=self.bandpass_freq[0], h_freq=self.bandpass_freq[1])
            for freq in self._notch_freqs():
                self.stream.notch_filter(freqs=freq)
            self._filters_applied = True

        # Thread-safe queues between acquisition thread and UI

        # small caps: drop stale frames rather than accumulate backlog
        nf_queue: _queue.Queue = _queue.Queue(maxsize=4)
        # NFPlot's history: every window's verdicts, never dropped as the trace's may be.
        hist_queue: _queue.SimpleQueue = _queue.SimpleQueue()
        topo_queue: Optional[_queue.Queue] = (
            _queue.Queue(maxsize=2) if topo_plot is not None else None
        )
        # Every window is a column, so more are queued than for the PSD's latest.
        spec_queue: Optional[_queue.Queue] = (
            _queue.Queue(maxsize=32) if spec_plot is not None else None
        )
        psd_queue: Optional[_queue.Queue] = (
            _queue.Queue(maxsize=2) if psd_plot is not None else None
        )
        brain_queue: Optional[_queue.Queue] = (
            _queue.Queue(maxsize=2) if brain_plot is not None else None
        )
        raw_queue: Optional[_queue.Queue] = (
            _queue.Queue(maxsize=4) if raw_plot is not None else None
        )
        conn_queue: Optional[_queue.Queue] = (
            _queue.Queue(maxsize=8) if conn_plot is not None else None
        )
        done_event = threading.Event()
        # Stops an acquisition thread that outlives the join (windows closed early)
        # from stealing the next block's samples or submitting to a shut-down pool.
        stop_event = threading.Event()
        nf_data: dict[str, list] = {m: [] for m in _display_mods}
        _ema: dict[str, float] = {}  # EMA state, seeded on first window

        # Build protocol map: {modality_name: protocol_instance}
        if protocol is None:
            _proto_map: dict[str, Any] = {}
        elif isinstance(protocol, dict):
            _proto_map = dict(protocol)  # keys already validated above
        else:
            _proto_map = {mods[0]: protocol}
        reward_data: dict[str, list] = {m: [] for m in _proto_map}
        # 1 where the protocol rewarded the window: its magnitude can be 0.0 then.
        rewarded_data: dict[str, list] = {m: [] for m in _proto_map}
        # The level each protocol judged the window against, NaN where it did not.
        threshold_data: dict[str, list] = {m: [] for m in _proto_map}

        # Delay accumulators live in the thread, assigned to self when done
        _acq_delays: list[float] = []
        # How old the window's newest sample is when it is read, and when its
        # outputs have been sent: the loop's end-to-end latency.
        _lat_read: list[float] = []
        _lat_out: list[float] = []
        # Only meaningful when the samples' stamps are on this machine's clock: an
        # array, a mock player here, or a stream connected with clocksync.
        _flags = getattr(self, "_processing_flags", None)
        _same_clock = (
            isinstance(self.stream, (ArrayStream, MarkerArrayStream))
            or getattr(self, "_mock_player", None) is not None
            or _flags == "all"
            or (isinstance(_flags, (list, tuple)) and "clocksync" in _flags)
        )
        _track_latency = estimate_delays and _same_clock
        # mne-lsl's player stamps a chunk's last sample a chunk ahead, an amplifier
        # once it exists: without this, ages on a mock stream read a chunk short.
        _player = getattr(self, "_mock_player", None)
        _stamp_lead = (
            float(_player.chunk_size) / float(_player.info["sfreq"]) if _player is not None else 0.0
        )
        if estimate_delays and not _same_clock:
            logger.warning(
                "The stream was connected without clocksync, so its timestamps may be "
                "on another clock: latencies are not measured. Pass "
                "processing_flags='all' to connect_to_lsl() to measure them."
            )
        _art_delays: list[float] = []
        _meth_delays: dict[str, list] = {s.name: [] for s in specs}
        _plot_delays: list[float] = []  # only used when viz runs inline

        # Artifact rate tracking
        _n_total_windows: list[int] = [0]
        _op_t_start: list = [None]  # what the operator panel reads, from the thread
        _op_condition: list = [None]
        _op_quality: list = [None]
        _n_artifact_windows: list[int] = [0]
        # Peak-to-peak against each type's limit: MNE's for MEG, the µV setting for
        # the rest; not non-brain channels, which a limit in volts misjudges.
        _non_brain = set(
            "eog ecg emg stim resp bio gsr temperature chpi syst exci ias ref_meg hbo hbr "
            "fnirs_cw_amplitude fnirs_od fnirs_fd_ac_amplitude fnirs_fd_phase eyegaze pupil".split()
        )
        _all_types = self.rec_info.get_channel_types()
        _ch_types = [_all_types[r] for r in _pick_rows]
        _artifact_limits = np.array(
            [
                {"mag": 4e-12, "grad": 4e-10}.get(
                    t, np.inf if t in _non_brain else artifact_threshold_uv * 1e-6
                )
                for t in _ch_types
            ]
        )
        if track_artifact_rate:
            if not np.isfinite(_artifact_limits).any():
                logger.warning(
                    "The artifact rate is not tracked (it stays at 0): it leaves out EOG, "
                    "ECG, stim and other non-brain channels, and this session analyses "
                    "only those."
                )
            elif artifact_threshold_uv != 100.0 and set(_ch_types) <= {"mag", "grad"} | _non_brain:
                logger.warning(
                    "The artifact rate's threshold of %g µV applies to EEG-like channels; "
                    "MEG channels use 4000 fT (magnetometers) and 4000 fT/cm (gradiometers).",
                    artifact_threshold_uv,
                )

        # SNR tracking
        _snr_data: list[float] = []

        # Marker state. `_marker_latch` is kept running: a window with a NaN onset
        # has no interval to search, so recomputing would un-latch it.
        _marker_stream = _marker_reader.stream
        _marker_labels = _marker_reader.labels
        _markers: list[tuple[float, int]] = []  # (lsl timestamp, code)
        # Condition established before the run started, used for windows that
        # precede the first marker of this run.
        _marker_latch: list[Optional[str]] = [_marker_start_condition]
        _marker_warned = [False]  # more than one marker in a window
        _n_counted = [0]  # markers in `_markers` already counted, each in one window
        _n_gated = [0]
        _win_conditions: list[Optional[str]] = []
        _win_marker_counts: list[int] = []
        _win_gated: list[int] = []
        _win_paused: list[int] = []  # by the operator panel; only when it is open
        _win_crossed: list[dict] = []  # per window, each evaluated protocol's verdict
        _n_paused = [0]
        _win_rejected: list[int] = []  # 1 where the potato rejected the window
        _win_artifact: list[int] = []  # 1 where the artifact-rate limit was crossed
        _n_rejected: list[int] = [0]
        _bad_found: dict = {}  # channel -> the window it was found bad in

        def _poll_markers() -> None:
            """Drain new markers into `_markers` and advance the latch."""
            for ts, code in _marker_reader.poll():
                _markers.append((ts, code))
                _marker_latch[0] = _marker_reader.label(code)

        _win_onsets: list[float] = []  # absolute, LSL clock
        _win_durations: list[float] = []
        _n_short: list[int] = [0]  # windows dropped for being the wrong length
        _short_warned: list[bool] = [False]
        _snr_frange = (
            snr_frange
            if snr_frange is not None
            else (
                tuple(self.mod_params_dict[mods[0]].get("frange", [8, 13])) if mods else (8.0, 13.0)
            )
        )

        # Z-score state. `_z_n` counts windows and outlives the warmup buffer, for
        # the protocol and combiner gates.
        _z_buf: dict[str, list] = {s.name: [] for s in specs}
        _z_n: dict[str, int] = {s.name: 0 for s in specs}
        _z_mean: dict[str, float] = {}
        _z_w: dict[str, float] = {}  # discounted Welford weight, per modality
        _z_m2: dict[str, float] = {}  # ... its M2 accumulator
        _z_ssq: dict[str, float] = {}  # ... and sum of squared weights

        def _z_std(mod: str) -> float:
            return discounted_welford_std(_z_m2[mod], _z_w[mod], _z_ssq[mod])

        def _apply_zscore(mod: str, val: float) -> float:
            if not zscore_normalize:
                return val
            val = float(val)
            _z_n[mod] += 1
            n = _z_n[mod]
            if n < zscore_warmup:
                _z_buf[mod].append(val)
                return val  # pass-through during warmup
            if n == zscore_warmup:
                buf = _z_buf[mod]
                buf.append(val)
                _z_w[mod], _z_mean[mod], _z_m2[mod], _z_ssq[mod] = discounted_welford_seed(
                    buf, zscore_alpha
                )
                _z_buf[mod] = []  # dead from here on; `_z_n` carries the count
                return zscore(val, _z_mean[mod], _z_std(mod))
            # Score before folding the window in: a window already in the
            # statistics pulls them towards itself, which bounds |z| at
            # (1 - a) / sqrt(a). No floor: a degenerate spread yields 0.0
            # rather than a value divided by an arbitrary constant.
            z = zscore(val, _z_mean[mod], _z_std(mod))
            if zscore_alpha > 0.0:
                _z_w[mod], _z_mean[mod], _z_m2[mod], _z_ssq[mod] = discounted_welford(
                    _z_w[mod], _z_mean[mod], _z_m2[mod], _z_ssq[mod], val, zscore_alpha
                )
            return z

        # Shared artifact-correction helper

        _causal_gedai = (
            _CausalGEDAIWindow(self.gedai, self.window_size_s)
            if self.artifact_correction == "gedai"
            and isinstance(self.gedai, AdaptiveMultibandGEDAIDenoiser)
            else None
        )
        if _causal_gedai is not None:
            logger.info(
                "Causal GEDAI uses SENSAI on unique 50 ms chunks; analysis waits "
                "for a full cleaned window and timestamps account for %.3f s delay.",
                self.gedai.latency,
            )

        def _n_new(data: np.ndarray, ts: Optional[np.ndarray]) -> int:
            """Windows overlap and their onsets drift: adapt once on each sample,
            those newer than the last window's."""
            n_new = data.shape[1]
            if ts is not None and _corr_last_ts[0] is not None:
                n_new = int(np.count_nonzero(ts > _corr_last_ts[0]))
            if ts is not None and ts[-1] > 0:
                _corr_last_ts[0] = float(ts[-1])
            return n_new

        def _correct(data: np.ndarray, ts: Optional[np.ndarray] = None) -> np.ndarray:
            if self.artifact_correction == "lms":
                art_tic = time.time()
                data = _lms.transform(data, n_new=_n_new(data, ts))
                if estimate_delays:
                    _art_delays.append(time.time() - art_tic)
            elif self.artifact_correction == "orica":
                art_tic = time.time()
                n_new = _n_new(data, ts)
                if n_new:
                    self.orica.partial_fit(data[:, -n_new:])
                blink_idx, _ = self.orica.find_blink_ic(_orica_template, threshold=0.7)
                data = self.orica.denoise(data, blink_idx)
                if estimate_delays:
                    _art_delays.append(time.time() - art_tic)
            elif self.artifact_correction == "cwl":
                art_tic = time.time()
                eeg_picks = getattr(self, "_cwl_eeg_picks", None)
                ref_picks = getattr(self, "_cwl_reference_picks", None)
                if eeg_picks is None or ref_picks is None:
                    raise RuntimeError("Call fit_cwl() before starting a CWL session.")
                eeg = data[eeg_picks]
                reference = data[ref_picks]
                try:
                    minimum = int(round(self.cwl.window_duration * self._sfreq))
                    cleaned = self.cwl.update_and_denoise(
                        eeg,
                        reference,
                        refit=reference.shape[1] >= max(1, minimum),
                    )
                except (RuntimeError, ValueError, np.linalg.LinAlgError):
                    # Refitting on a short/live window must never abort acquisition
                    # or replace the last good coefficients; keep correcting with
                    # the fitted state and report at first failure only.
                    logger.warning(
                        "CWL refit failed for this window; using the last fitted coefficients.",
                        exc_info=True,
                    )
                    cleaned = self.cwl.transform(eeg, reference)
                data = data.copy()
                data[eeg_picks] = cleaned
                if estimate_delays:
                    _art_delays.append(time.time() - art_tic)
            elif self.artifact_correction == "gedai":
                art_tic = time.time()
                if isinstance(self.gedai, AdaptiveMultibandGEDAIDenoiser):
                    data = self.gedai.update_and_denoise(data)
                else:
                    data = self.gedai.denoise(data, _gedai_idx)
                if estimate_delays:
                    _art_delays.append(time.time() - art_tic)
            elif self.artifact_correction == "asr":
                art_tic = time.time()
                data = self.asr.transform(data)
                if estimate_delays:
                    _art_delays.append(time.time() - art_tic)
            elif self.artifact_correction == "maxwell":
                art_tic = time.time()
                data = self.maxwell_filter.transform(data)
                if estimate_delays:
                    _art_delays.append(time.time() - art_tic)
            return data

        def _push_topo(window: np.ndarray) -> None:
            """Enqueue raw data window for the topomap display."""
            if topo_queue is None:
                return
            try:
                topo_queue.put_nowait(window)
            except _queue.Full:
                pass

        def _push_spec(window: np.ndarray, t: Optional[float]) -> None:
            if spec_queue is None:
                return
            try:
                spec_queue.put_nowait((window, t))
            except _queue.Full:
                pass  # drawn as a gap

        def _push_psd(window: np.ndarray) -> None:
            if psd_queue is None:
                return
            try:
                psd_queue.put_nowait(window)
            except _queue.Full:
                pass

        _brain_sos: dict = {}

        def _push_brain(window: np.ndarray) -> None:
            """Compute the brain display's values in the thread pool."""
            if brain_queue is None or brain_queue.full() or brain_kernel is None:
                return
            # The band is read here, per window: the brain window's controls
            # choose it while the run goes on.
            fut = self.executor.submit(_brain_values, window.copy(), brain_plot.band)
            fut.add_done_callback(_report_brain_failure)

        def _brain_values(w: np.ndarray, band: Optional[tuple[float, float]]) -> None:
            kernel, vertices = brain_kernel
            vals, scale = _brain_source_values(kernel, w, band, self._sfreq, _brain_sos)
            try:
                # Tagged with its band: one computed before a mode change is
                # not drawn after it.
                brain_queue.put_nowait((band, scale, *to_display(vals, vertices)))
            except _queue.Full:
                pass

        _brain_warned = [False]

        def _report_brain_failure(fut) -> None:
            # Nothing waits on these futures: report a failure, and go on, as it is
            # display only.
            if fut.cancelled() or fut.exception() is None or _brain_warned[0]:
                return
            _brain_warned[0] = True
            logger.warning(
                "The brain display failed; continuing without it.", exc_info=fut.exception()
            )

        # Acquisition thread

        # An exception in a thread cannot reach the caller: kept here, re-raised once
        # the session is saved.
        _acq_error: list[BaseException] = []
        # Set when record_main stops waiting for a stuck thread: a failure after that
        # has no one to raise to.
        _abandoned = threading.Event()
        # Holds the KeyboardInterrupt that ended a headless run early, if any.
        _interrupted: list[BaseException] = []
        # The recording, once: each window's samples the one before did not have
        # (windows overlap), and the stream time of the first of them.
        _raw_chunks: list[np.ndarray] = []
        _raw_starts: list[float] = []
        _raw_ends: list[float] = []  # the stream time of each piece's last sample
        _clock_back_warned = [False]
        _arrived_prev: list = [None]  # samples arrived by the last window's read
        # What the loop appends to per window. A failed window is rolled back, so a
        # failed run saves whole windows only.
        _window_lists = [
            _raw_chunks,
            _raw_starts,
            _raw_ends,
            _acq_delays,
            _lat_read,
            _lat_out,
            _art_delays,
            _win_onsets,
            _win_durations,
            _win_conditions,
            _win_marker_counts,
            _win_gated,
            _win_paused,
            _win_crossed,
            _win_rejected,
            _win_artifact,
            _snr_data,
            *nf_data.values(),
            *reward_data.values(),
            *rewarded_data.values(),
            *threshold_data.values(),
            *_meth_delays.values(),
        ]
        _window_counters = [
            _n_short,
            _n_gated,
            _n_paused,
            _n_total_windows,
            _n_artifact_windows,
            _n_rejected,
        ]

        def _snapshot() -> tuple[list[int], list[int]]:
            return [len(x) for x in _window_lists], [c[0] for c in _window_counters]

        # The lengths at the last whole window; the lock keeps committing, rolling
        # back and abandoning exclusive.
        _committed = [_snapshot()]
        _commit_lock = threading.Lock()

        def _commit() -> None:
            with _commit_lock:
                _committed[0] = _snapshot()

        _now = _session_timing(self.stream)[0]

        def _acquire() -> None:
            # `done_event` is the only way the Qt loop learns the run is over
            # (`_pump_signal`): nothing may escape from here.
            try:
                t_start = _now()
                _op_t_start[0] = t_start
                # 50 % overlap: consecutive estimates share half their data.
                _hop = max(1, self.window_size_s // 2)

                while _now() < t_start + duration and not stop_event.is_set():
                    _commit()
                    # Wait half a window, flushing raw samples to the display; from the last
                    # window's end, so onsets drift from index * hop.
                    _t_hop = _now()
                    _hop_dur = _hop / self._sfreq
                    while _now() < _t_hop + _hop_dur:
                        if _now() >= t_start + duration or stop_event.is_set():
                            break
                        if raw_queue is not None:
                            n_avail = self.stream.n_new_samples
                            if n_avail >= max(1, int(0.033 * self._sfreq)):
                                try:
                                    # All good channels, as RawPlot shows; a little more than is
                                    # new, and _feed_raw keeps the new.
                                    _n_read = n_avail + max(1, int(0.05 * self._sfreq))
                                    _feed_raw(*self._read_window(_n_read / self._sfreq))
                                except Exception:
                                    # Display only, but an empty viewer must not be
                                    # the only sign: report the first failure.
                                    if not _raw_feed_warned[0]:
                                        _raw_feed_warned[0] = True
                                        logger.warning(
                                            "Feeding the raw viewer failed.", exc_info=True
                                        )
                        # Outside the raw_queue guard: markers must be drained even
                        # with no viewer open, or the ring buffer overflows.
                        _poll_markers()
                        time.sleep(0.005)

                    tic = time.time()
                    # One fetch for the analysis and the displays: a second get_data would reset
                    # the count the raw feed reads and drop samples from the viewer.
                    _block, _ts_block = self._read_window(winsize, all_channels=True)
                    _gedai_last = None if _causal_gedai is None else _causal_gedai.last_timestamp
                    if (
                        _gedai_last is not None
                        and _ts_block.size
                        and _ts_block[0] > _gedai_last + 1.5 / self._sfreq
                    ):
                        # Causal GEDAI needs every sample once: after a long hop, read back to the
                        # last it cleaned (both times are the stream's).
                        _back = _ts_block[-1] - _gedai_last + 2.0 / self._sfreq
                        _bufsize = float(getattr(self, "bufsize", 0) or winsize)
                        _block, _ts_block = self._read_window(
                            min(_back, _bufsize), all_channels=True
                        )
                    _win_all, _ts = (
                        _block[:, -self.window_size_s :],
                        _ts_block[-self.window_size_s :],
                    )
                    _t_read = _now()
                    data = _win_all[_pick_rows]
                    if raw_queue is not None:
                        _feed_raw(_win_all[_good_rows], _ts)  # what this read took
                    if estimate_delays:
                        _acq_delays.append(time.time() - tic)
                    if data.shape[1] != self.window_size_s:
                        # Only when the buffer cannot supply a whole window: winsize above bufsize,
                        # or the session's start.
                        _n_short[0] += 1
                        if not _short_warned[0]:
                            _short_warned[0] = True
                            logger.warning(
                                "Analysis window has %d samples, expected %d — dropping it. "
                                "If this repeats, winsize (%.3f s) likely exceeds the stream "
                                "buffer (%.3f s).",
                                data.shape[1],
                                self.window_size_s,
                                winsize,
                                float(getattr(self, "bufsize", 0) or 0),
                            )
                        continue

                    _gedai_clean = None
                    if _causal_gedai is not None:
                        art_tic = time.time()
                        corrected = _causal_gedai.update(_block[_pick_rows], _ts_block)
                        if corrected is None:
                            continue
                        _gedai_clean, data, _ts = corrected
                        if estimate_delays:
                            _art_delays.append(time.time() - art_tic)

                    # `_ts` is preallocated with zeros: take the onset from the tail, which the
                    # hop wait guarantees is real.
                    _t_end = float(_ts[-1]) if _ts.size else 0.0
                    _win_dur = data.shape[1] / self._sfreq
                    # For protocols that time themselves: None while the window's
                    # time is unknown, so they fall back to their own clock.
                    _t_proto = _t_end if _t_end > 0.0 else None
                    if _t_end > 0.0:
                        _onset = _t_end - (data.shape[1] - 1) / self._sfreq
                    else:
                        # Still zeros: NaN, as another clock would shift this window's onset.
                        _onset = float("nan")
                    _win_onsets.append(_onset)
                    _win_durations.append(_win_dur)

                    # Again, now the window's end is known: the hop wait's last poll can be 5 ms
                    # stale.
                    _poll_markers()
                    # The newest marker at or before this window's end, not the latch: the poll
                    # also takes markers past `_t_end`. An unknown end keeps the latch.
                    if _t_end > 0.0:
                        _condition = (
                            _marker_start_condition if _t_end <= _marker_reader.start_end else None
                        )
                        for _t_m, _c_m in reversed(_markers):
                            if _t_m <= _t_end:
                                _condition = (
                                    _marker_labels.get(_c_m, str(_c_m))
                                    if _t_end <= _marker_reader.end_of((_t_m, _c_m))
                                    else None
                                )
                                break
                    else:
                        _condition = _marker_latch[0]
                    # Each marker counts once, in the first window ending at or after it.
                    # `_markers` is in time order.
                    _n_win_markers = _n_in_span = 0
                    if _t_end > 0.0:
                        while (
                            _n_counted[0] < len(_markers) and _markers[_n_counted[0]][0] <= _t_end
                        ):
                            # Those from setup or a dropped window are counted, but are no
                            # sign of a fast trial rate.
                            _n_in_span += _markers[_n_counted[0]][0] >= _onset
                            _n_counted[0] += 1
                            _n_win_markers += 1
                    if _n_in_span > 1 and not _marker_warned[0]:
                        _marker_warned[0] = True
                        logger.warning(
                            "%d markers arrived within one analysis window. The trial "
                            "rate is outrunning the neurofeedback cadence, so only the "
                            "last one labels the window.",
                            _n_in_span,
                        )
                    _op_condition[0] = _condition
                    if _n_win_markers:
                        _trial_pending.update(_trial_mods)
                    # The protocols judging this window: a per-condition entry picks its own.
                    _active = {m: _protocol_for(p, _condition) for m, p in _proto_map.items()}
                    _in_gate = gate_conditions is None or _condition in gate_conditions
                    if not _in_gate:
                        _n_gated[0] += 1
                    # Read once, so a window is withheld whole or not at all.
                    _paused_now = _op_paused.is_set()
                    _feedback_on = _in_gate and not _paused_now
                    if op_panel is not None:
                        _win_paused.append(int(_paused_now))
                        _n_paused[0] += _paused_now
                    if _marker_stream is not None:
                        # Only with a marker stream: else three empty columns in every table.
                        _win_conditions.append(_condition)
                        _win_marker_counts.append(_n_win_markers)
                        _win_gated.append(0 if _in_gate else 1)

                    _n_total_windows[0] += 1
                    if op_panel is not None or monitors:
                        # 0 good, 1 flat (under a thousandth of the artifact limit),
                        # 2 noisy (over it); channels without a limit count as good.
                        _ptp = np.ptp(data, axis=1)
                        _lim = np.where(np.isfinite(_artifact_limits), _artifact_limits, np.inf)
                        _flat = np.isfinite(_lim) & (_ptp < _lim * 1e-3)
                        _op_quality[0] = np.where(_ptp > _lim, 2, np.where(_flat, 1, 0))
                    if track_artifact_rate:
                        _flagged = bool(np.any(np.ptp(data, axis=1) > _artifact_limits))
                        _n_artifact_windows[0] += _flagged
                        _win_artifact.append(int(_flagged))

                    # The samples no earlier window kept, from what was kept: a rolled-back
                    # window's go to the next. A zero timestamp is an unfilled buffer.
                    if _ts.size == data.shape[1]:
                        _keep = _ts > 0
                        _last = next((e for e in reversed(_raw_ends) if np.isfinite(e)), None)
                        if _last is not None and _ts[-1] < _last - 0.5 / self._sfreq:
                            # The stream's clock went back (a sender restarted): its own count tells
                            # what arrived since the last window.
                            if not _clock_back_warned[0]:
                                _clock_back_warned[0] = True
                                logger.warning(
                                    "The stream's timestamps went back %.2f s; the saved raw "
                                    "file continues from there.",
                                    _last - _ts[-1],
                                )
                            _n_new = max(1, self.window_size_s // 2)
                            if _arrived_prev[0] is not None:
                                _n_new = max(
                                    _n_new, getattr(self, "_samples_arrived", 0) - _arrived_prev[0]
                                )
                            _keep[: -min(_n_new, _keep.size)] = False
                        elif _last is not None:
                            _keep &= _ts > _last + 0.5 / self._sfreq
                        _raw_chunks.append(data[:, _keep].copy())
                        _arrived_prev[0] = getattr(self, "_samples_arrived", 0)
                        _kept_ts = _ts[_keep]
                        _raw_starts.append(float(_kept_ts[0]) if _kept_ts.size else float("nan"))
                        _raw_ends.append(float(_kept_ts[-1]) if _kept_ts.size else float("nan"))
                    else:  # no times: a hop's worth, as the windows advance by one
                        _raw_chunks.append(data[:, -max(1, self.window_size_s // 2) :].copy())
                        _raw_starts.append(float("nan"))
                        _raw_ends.append(float("nan"))
                    if _channel_detector is not None:
                        _found = _channel_detector.update(data)
                        # A score over less than a full history is one window's verdict:
                        # a transient at the start would name a channel bad for good.
                        if _channel_detector.n_windows_ < _channel_detector.history_windows:
                            _found = ()
                        for _ch in _found:
                            if _ch not in _bad_found:
                                _bad_found[_ch] = _n_total_windows[0] - 1
                                logger.warning(
                                    "Channel %s looks bad from window %d on. It stays in "
                                    "the analysis; check its electrode.",
                                    _ch,
                                    _n_total_windows[0] - 1,
                                )
                    # Before correction, as the potato was fitted: a corrected window's
                    # covariance is not the baseline's (Maxwell's is not even full rank).
                    _rejected = _potato is not None and not _potato.detect(data)[0]
                    data = _gedai_clean if _gedai_clean is not None else _correct(data, _ts)
                    if _potato is not None:
                        _win_rejected.append(int(_rejected))
                        _n_rejected[0] += _rejected

                    _crossed_map: dict = {}  # the protocols that judged this window
                    if _rejected:
                        # Nothing computed, sent or learned from: NaN keeps every series one
                        # value per window, and the files write it as n/a.
                        if track_snr:
                            _snr_data.append(float("nan"))
                        for m in mods:
                            nf_data[m].append(float("nan"))
                            if m in _proto_map:
                                reward_data[m].append(0.0)
                                rewarded_data[m].append(0)
                        if combiner is not None:
                            nf_data[combined_name].append(float("nan"))
                            if combined_name in _proto_map:
                                reward_data[combined_name].append(0.0)
                                rewarded_data[combined_name].append(0)
                        _win_crossed.append({})  # judged by none
                    else:
                        if track_snr:
                            from mne_rt.tools import compute_bandpower

                            # Each channel's share of its own power; a flat channel has
                            # none (0/0), so it is left out rather than make it n/a.
                            with np.errstate(invalid="ignore", divide="ignore"):
                                _sig = compute_bandpower(
                                    data, self._sfreq, _snr_frange, method="welch"
                                )
                                _all = compute_bandpower(
                                    data, self._sfreq, (0.5, self._sfreq / 2 - 1), method="welch"
                                )
                            _live = np.isfinite(_sig) & np.isfinite(_all)
                            if _live.any():
                                _noise = _all[_live].mean() - _sig[_live].mean()
                                _snr_data.append(
                                    float(
                                        10.0 * np.log10(_sig[_live].mean() / (abs(_noise) + 1e-300))
                                    )
                                )
                            else:
                                _snr_data.append(float("nan"))

                        futures = [
                            self.executor.submit(nf_fns[i], data, **precomps[i])
                            for i in range(len(specs))
                        ]
                        _conn_snap: dict = {}
                        for m, fut in zip(mods, futures):
                            nf_val, m_delay = fut.result()
                            if conn_queue is not None and isinstance(nf_val, EdgeValues):
                                _conn_snap[m] = _edge_snapshot(nf_val, time.monotonic())
                            if m in _trial_mods:
                                # A NaN window cannot be the reference: the next finite one is.
                                if m in _trial_pending and np.isfinite(nf_val):
                                    _trial_ref[m] = float(nf_val)
                                    _trial_pending.discard(m)
                                    _ema.pop(m, None)  # no smoothing across trials
                                nf_val = (
                                    float("nan")
                                    if m in _trial_pending
                                    else float(nf_val) - _trial_ref[m]
                                )
                            nf_val = _apply_zscore(m, float(nf_val))
                            # EMA smoothing: seed on the first window, and again on the first
                            # z-scored one, as the warm-up's values are in native units.
                            if m not in _ema or (zscore_normalize and _z_n[m] == zscore_warmup):
                                _ema[m] = nf_val
                            else:
                                nf_val = (
                                    signal_smoothing * nf_val + (1.0 - signal_smoothing) * _ema[m]
                                )
                                _ema[m] = nf_val
                            nf_data[m].append(nf_val)
                            if m in _proto_map:
                                # Per modality: before its zscore_warmup windows the value is still
                                # in native units and must not meet a z-score threshold.
                                _m_warm = not zscore_normalize or _z_n[m] >= zscore_warmup
                                if _feedback_on and _m_warm and _active[m] is not None:
                                    _crossed, _mag = evaluate_protocol(_active[m], nf_val, _t_proto)
                                    reward_data[m].append(_mag if _crossed else 0.0)
                                    rewarded_data[m].append(int(bool(_crossed)))
                                    _crossed_map[m] = _crossed
                                else:
                                    # Not evaluated: how a stateful protocol skips. The placeholder
                                    # keeps the list aligned with nf_data[m].
                                    reward_data[m].append(0.0)
                                    rewarded_data[m].append(0)
                            if estimate_delays:
                                _meth_delays[m].append(m_delay)

                        if _conn_snap:
                            try:
                                conn_queue.put_nowait(_conn_snap)
                            except _queue.Full:
                                pass  # the viewer is behind: this window is not shown
                        _parts = None  # each modality's part of the combined value, for NFPlot
                        if combiner is not None:
                            # Hold at 0.0 until every feature is normalised, as ZScoredNormCombiner
                            # does: combining during warmup would mix native units.
                            _warm = not zscore_normalize or all(
                                _z_n[m] >= zscore_warmup for m in mods
                            )
                            _snap = None
                            if _warm:
                                _snap = {m: nf_data[m][-1] for m in mods}
                                try:
                                    _mixed = float(combiner.combine(_snap))
                                except Exception:
                                    # User-supplied code; a raise here would skip
                                    # done_event.set() below and hang the Qt loop.
                                    logger.exception(
                                        "%s.combine() failed; using 0.0 for this window.",
                                        type(combiner).__name__,
                                    )
                                    _mixed = 0.0
                                    _snap = None  # no parts of a value not computed
                            else:
                                _mixed = 0.0
                            if _snap is not None and nf_plot is not None:
                                _parts = _combiner_parts(combiner, _snap, mods)
                            nf_data[combined_name].append(_mixed)
                            if (
                                _snap is not None
                                and not (
                                    isinstance(combiner, ZScoredNormCombiner)
                                    and not combiner._warmed_up
                                )
                                and _feedback_on
                                and _active.get(combined_name) is not None
                            ):
                                _crossed, _mag = evaluate_protocol(
                                    _active[combined_name], _mixed, _t_proto
                                )
                                reward_data[combined_name].append(_mag if _crossed else 0.0)
                                rewarded_data[combined_name].append(int(bool(_crossed)))
                                _crossed_map[combined_name] = _crossed
                            elif combined_name in _proto_map:
                                reward_data[combined_name].append(0.0)
                                rewarded_data[combined_name].append(0)

                        _vals = [nf_data[m][-1] for m in _display_mods]
                        # The live line shows the level the next window must beat; the
                        # history keeps the one each window was judged against.
                        _threshs = [
                            getattr(_active[m], "current_threshold", None) if m in _active else None
                            for m in _display_mods
                        ]
                        _judged = [
                            judged_threshold(_active[m]) if m in _crossed_map else None
                            for m in _display_mods
                        ]
                        _rewards = [_crossed_map.get(m) for m in _display_mods]
                        _win_crossed.append(dict(_crossed_map))
                        if nf_plot is not None:
                            hist_queue.put((_rewards, _judged, _now()))
                        # The parts ride with the values, ramped with them by the pump
                        # and split off there; _vals itself goes to OSC and LSL as is.
                        _queued = _vals
                        if combiner is not None:
                            _queued = _vals + (_parts or [float("nan")] * len(mods))
                        if _paused_now:
                            # The participant's display shows a gap, not the signal.
                            _queued = [float("nan")] * len(_queued)
                        try:
                            nf_queue.put_nowait((_queued, _threshs, _rewards))
                        except _queue.Full:
                            pass

                    _send = _feedback_on and not _rejected
                    if _track_latency and _t_end > 0.0:
                        _lat_read.append(_t_read - _t_end + _stamp_lead)
                    for osc_sender in osc_senders if _send else ():
                        try:
                            osc_sender.send_all(_osc_names, _vals)
                        except Exception:
                            # Feedback must never take acquisition down, but silence is worse:
                            # report the first failure.
                            if id(osc_sender) not in _send_warned:
                                _send_warned.add(id(osc_sender))
                                logger.warning(
                                    "OSC send to %s failed; continuing without it.",
                                    getattr(osc_sender, "target", osc_sender),
                                    exc_info=True,
                                )

                    for lsl_sender in lsl_senders if _send else ():
                        try:
                            lsl_sender.push(_display_mods, _vals)
                        except Exception:
                            if id(lsl_sender) not in _send_warned:
                                _send_warned.add(id(lsl_sender))
                                logger.warning(
                                    "LSL push to %r failed; continuing without it.",
                                    getattr(lsl_sender, "stream_name", lsl_sender),
                                    exc_info=True,
                                )

                    if _track_latency and _t_end > 0.0 and _send:
                        _lat_out.append(_now() - _t_end + _stamp_lead)
                    for m, _thr in threshold_data.items():
                        _level = judged_threshold(_active[m]) if m in _crossed_map else None
                        _thr.append(float("nan") if _level is None else float(_level))
                    # The feedback has reached the participant: the window is on record,
                    # whatever the displays do.
                    _commit()
                    if (
                        topo_queue is not None
                        or brain_queue is not None
                        or psd_queue is not None
                        or spec_queue is not None
                    ):
                        # Both displays show every good channel: `data` if picks are all of them,
                        # else the uncorrected window, as the corrector was fitted on picks only.
                        _full = data if _picks_all else _win_all[_good_rows]
                        _push_topo(_full)
                        _push_psd(_full)
                        # Unknown times are placed a hop after the last: no other clock.
                        _push_spec(_full, _t_end if _t_end > 0.0 else None)
                        _push_brain(_full)

            except BaseException as exc:
                with _commit_lock:
                    abandoned = _abandoned.is_set()
                    if not abandoned:
                        # Protocols are not rolled back: one that had already
                        # evaluated the dropped window keeps it in its state.
                        lens, counts = _committed[0]
                        for lst, n in zip(_window_lists, lens):
                            del lst[n:]
                        for counter, n in zip(_window_counters, counts):
                            counter[0] = n
                        _acq_error.append(exc)
                if abandoned:
                    logger.error("Acquisition failed after the run had ended.", exc_info=True)
                    return
                # The traceback goes with the exception record_main re-raises; logged here
                # too, it printed twice.
                logger.error(
                    "Acquisition failed (%s: %s); ending the run.", type(exc).__name__, exc
                )
                logger.debug("Acquisition failure traceback", exc_info=True)
            finally:
                done_event.set()
                # Here, so a session that ends any way at all, an error or an
                # interrupt included, leaves its final state.
                for _m in monitors:
                    _m._detach()

        if monitors:
            _mon_names = list(self._acquired_ch_names())

            def _monitor_state() -> dict:
                # Read from the monitor's thread: each list is copied once, and
                # the last items read, never changed.
                t0 = _op_t_start[0]
                verdicts = list(_win_crossed)
                rates = {}
                for m in _display_mods:
                    seen = [bool(v[m]) for v in verdicts if m in v]
                    rates[m] = float(np.mean(seen)) if seen else None
                quality = _op_quality[0]
                flat = noisy = []
                if quality is not None and len(quality) == len(_mon_names):
                    flat = [c for c, q in zip(_mon_names, quality) if q == 1]
                    noisy = [c for c, q in zip(_mon_names, quality) if q == 2]
                n_tot = _n_total_windows[0]
                return {
                    "status": "ended" if done_event.is_set() else "running",
                    "subject": self.subject_id,
                    "session": self.session,
                    "run": run,
                    "modalities": list(_display_mods),
                    "duration_s": duration,
                    "elapsed_s": 0.0 if t0 is None else min(_now() - t0, duration),
                    "n_windows": n_tot,
                    "feedback": {
                        "paused": _op_paused.is_set(),
                        "condition": _op_condition[0],
                        "values": {
                            m: nf_data[m][-1] if nf_data[m] else None for m in _display_mods
                        },
                        "thresholds": {
                            m: getattr(
                                _protocol_for(_proto_map.get(m), _op_condition[0]),
                                "current_threshold",
                                None,
                            )
                            for m in _display_mods
                        },
                        "reward_rate": rates,
                        "rewarded": {
                            m: bool(verdicts[-1][m]) if verdicts and m in verdicts[-1] else None
                            for m in _display_mods
                        },
                        # The last windows, for a page's trace: right-aligned, as
                        # one list can be a window ahead of another mid-update.
                        "recent": {
                            m: {
                                "values": list(nf_data[m][-_MONITOR_RECENT:]),
                                "thresholds": list(threshold_data.get(m, [])[-_MONITOR_RECENT:]),
                                "rewarded": [bool(v.get(m)) for v in verdicts[-_MONITOR_RECENT:]],
                            }
                            for m in _display_mods
                        },
                    },
                    "quality": {
                        "flat": flat,
                        "noisy": noisy,
                        "artifact_rate": (
                            _n_artifact_windows[0] / n_tot
                            if track_artifact_rate and n_tot
                            else None
                        ),
                    },
                    "n_markers": len(_markers),
                    "operator": [
                        {"t_s": t - t0 if t0 is not None else None, "kind": k, "text": x}
                        for t, k, x in list(_op_events)
                    ],
                }

            for _m in monitors:
                _m._attach(_monitor_state)

        # Start acquisition thread

        acq_thread = threading.Thread(target=_acquire, daemon=True)
        acq_thread.start()

        # Event loop or blocking join

        if needs_qt:
            from qtpy.QtCore import QTimer

            # [prev_vals, curr_vals, arrival time]: the value ramps over a hop, timed
            # rather than counted, so it keeps pace when the timer slows.
            _interp: list = [[], [], [0.0]]
            _ramp_s: float = max(winsize / 2, 1e-3)
            # Thresholds and reward zones change once per window: held, not ramped.
            _latest_threshs: list = [None] * len(_display_mods)
            _latest_rewards: list = [None] * len(_display_mods)

            _finished = [False]

            def _finish() -> None:
                """Stop every pump and quit the event loop, once."""
                if _finished[0]:
                    return
                _finished[0] = True
                # The last windows, still queued: a session shorter than a pump's
                # interval would otherwise end without reaching the viewer.
                if spec_timer is not None and spec_timer.isActive():
                    _pump_spec()
                if topo_timer is not None and topo_timer.isActive():
                    _pump_topo_qt()
                if psd_timer is not None and psd_timer.isActive():
                    _pump_psd()
                if raw_timer is not None and raw_timer.isActive():
                    _pump_raw()
                if nf_plot is not None and signal_timer.isActive():
                    _pump_signal()  # the last windows' history, still queued
                for _t in (
                    signal_timer,
                    topo_timer,
                    psd_timer,
                    spec_timer,
                    brain_timer,
                    raw_timer,
                    conn_timer,
                    done_timer,
                ):
                    if _t is not None:
                        _t.stop()
                if op_timer is not None and op_timer.isActive():
                    op_timer.stop()
                    _pump_operator()  # its last state, then shown as over
                    op_panel.set_ended()
                QTimer.singleShot(600, app.quit)

            # The run's end, watched apart from any window: with NFPlot closed its pump
            # stops.
            done_timer = QTimer()
            done_timer.setInterval(100)
            done_timer.timeout.connect(lambda: _finish() if done_event.is_set() else None)
            done_timer.start()

            _hist_warned = [False]

            def _pump_signal() -> None:
                """Fast timer (~30 fps) — signal plot only.

                Linearly interpolates between the two most-recent NF estimates
                so the trace ramps smoothly over one window period.
                """
                try:
                    while not nf_queue.empty():
                        new_vals, new_threshs, new_rewards = nf_queue.get_nowait()
                        _interp[0] = _interp[1] if _interp[1] else new_vals
                        _interp[1] = new_vals
                        _interp[2][0] = time.perf_counter()
                        _latest_threshs[:] = new_threshs
                        _latest_rewards[:] = new_rewards
                except Exception:
                    pass

                while nf_plot is not None and not hist_queue.empty():
                    try:
                        rewards, threshs, t_win = hist_queue.get_nowait()
                        nf_plot.add_window(rewards, threshs, t=t_win)
                    except Exception:
                        if not _hist_warned[0]:
                            _hist_warned[0] = True
                            logger.warning("NF history update failed.", exc_info=True)

                if nf_plot is not None and _interp[1]:
                    alpha = min(1.0, (time.perf_counter() - _interp[2][0]) / _ramp_s)
                    if _interp[0] and alpha < 1.0:
                        vals = [
                            _interp[0][i] * (1 - alpha) + _interp[1][i] * alpha
                            for i in range(len(_interp[1]))
                        ]
                    else:
                        vals = _interp[1]
                    n_disp = len(_display_mods)
                    nf_plot.push(
                        vals[:n_disp],
                        thresholds=_latest_threshs,
                        rewards=_latest_rewards,
                        parts=vals[n_disp:] if len(vals) > n_disp else None,
                    )

                if done_event.is_set():
                    _finish()

            signal_timer = QTimer()
            signal_timer.setInterval(33)  # ~30 fps
            signal_timer.timeout.connect(_pump_signal)
            signal_timer.start()
            if nf_plot is not None:
                # Stopped as this window closes: a timer firing into a closed widget crashes
                # pyqtgraph.
                nf_plot.closed.connect(signal_timer.stop)

            # Connectivity: every window's pairs, in order, as they arrive.
            conn_timer: Optional[QTimer] = None
            if conn_plot is not None:
                _conn_warned = [False]

                def _pump_conn() -> None:
                    try:
                        while not conn_queue.empty():
                            conn_plot.push(conn_queue.get_nowait())
                    except Exception:
                        # Once: a frozen viewer must not be the only sign.
                        if not _conn_warned[0]:
                            _conn_warned[0] = True
                            logger.warning("Connectivity viewer update failed.", exc_info=True)

                conn_timer = QTimer()
                conn_timer.setInterval(250)
                conn_timer.timeout.connect(_pump_conn)
                conn_timer.start()
                conn_plot.closed.connect(conn_timer.stop)

            # The operator panel: what the session is doing, ~4 times a second, and
            # what the operator asks for, acted on here on the main thread.
            op_timer: Optional[QTimer] = None
            if op_panel is not None:
                _op_warned = [False]

                def _pump_operator() -> None:
                    try:
                        t0 = _op_t_start[0]
                        op_panel.update(
                            elapsed=0.0 if t0 is None else _now() - t0,
                            n_windows=_n_total_windows[0],
                            values=[nf_data[m][-1] if nf_data[m] else None for m in _display_mods],
                            thresholds=[
                                getattr(
                                    _protocol_for(_proto_map.get(m), _op_condition[0]),
                                    "current_threshold",
                                    None,
                                )
                                for m in _display_mods
                            ],
                            rewards=rewarded_data,
                            n_markers=len(_markers),
                            condition=_op_condition[0],
                            quality=_op_quality[0],
                        )
                    except Exception:
                        if not _op_warned[0]:
                            _op_warned[0] = True
                            logger.warning("Operator panel update failed.", exc_info=True)

                def _op_event(kind: str, text: str = "") -> None:
                    _op_events.append((float(_now()), kind, text))
                    logger.info("Operator: %s%s", kind, f" ({text})" if text else "")

                def _op_pause(paused: bool) -> None:
                    (_op_paused.set if paused else _op_paused.clear)()
                    _op_event("pause" if paused else "resume")
                    if nf_plot is not None:
                        nf_plot.set_feedback_paused(paused)

                def _op_closed() -> None:
                    if op_timer is not None:  # None once the session is over
                        op_timer.stop()
                    # No control would be left to resume it; at the end, nothing to resume.
                    if _op_paused.is_set() and not done_event.is_set():
                        _op_pause(False)

                def _op_end() -> None:
                    _op_event("end")
                    self._operator_ended = True
                    stop_event.set()

                op_panel.pauseToggled.connect(_op_pause)
                op_panel.markRequested.connect(lambda label: _op_event("mark", label))
                op_panel.noteAdded.connect(lambda text: _op_event("note", text))
                op_panel.endRequested.connect(_op_end)
                op_timer = QTimer()
                op_timer.setInterval(250)
                op_timer.timeout.connect(_pump_operator)
                op_timer.start()
                op_panel.closed.connect(_op_closed)

            # Topomap timer (~5 fps) — matplotlib redraws are slower than
            # pyqtgraph so we use a separate slower timer.
            topo_timer: Optional[QTimer] = None
            if topo_plot is not None:
                _topo_warned = [False]

                def _pump_topo_qt() -> None:
                    topo_data = None
                    try:
                        while not topo_queue.empty():
                            topo_data = topo_queue.get_nowait()
                        if topo_data is not None:
                            topo_plot.push(topo_data)
                    except Exception:
                        # Once: an error in a Qt timer slot must not end the session.
                        if not _topo_warned[0]:
                            _topo_warned[0] = True
                            logger.warning("Topomap viewer update failed.", exc_info=True)

                topo_timer = QTimer()
                topo_timer.setInterval(200)  # 5 fps
                topo_timer.timeout.connect(_pump_topo_qt)
                topo_timer.start()
                topo_plot.closed.connect(topo_timer.stop)

            psd_timer: Optional[QTimer] = None
            if psd_plot is not None:
                _psd_warned = [False]

                def _pump_psd() -> None:
                    window = None
                    try:
                        while not psd_queue.empty():
                            window = psd_queue.get_nowait()
                        if window is not None:
                            psd_plot.push(window)
                    except Exception:
                        # Once: an error in a Qt timer slot must not end the session.
                        if not _psd_warned[0]:
                            _psd_warned[0] = True
                            logger.warning("PSD viewer update failed.", exc_info=True)

                psd_timer = QTimer()
                psd_timer.setInterval(200)
                psd_timer.timeout.connect(_pump_psd)
                psd_timer.start()
                psd_plot.closed.connect(psd_timer.stop)

            spec_timer: Optional[QTimer] = None
            if spec_plot is not None:
                _spec_warned = [False]

                def _pump_spec() -> None:
                    try:
                        while not spec_queue.empty():
                            spec_plot.push(*spec_queue.get_nowait())
                    except Exception:
                        if not _spec_warned[0]:
                            _spec_warned[0] = True
                            logger.warning("Spectrogram update failed.", exc_info=True)

                spec_timer = QTimer()
                spec_timer.setInterval(200)
                spec_timer.timeout.connect(_pump_spec)
                spec_timer.start()
                spec_plot.closed.connect(spec_timer.stop)

            # Its own slower timer, so brain renders never block the signal pump: one
            # render() at the end, after deferred updates.
            brain_timer: Optional[QTimer] = None
            if brain_plot is not None:
                _brain_pump_warned = [False]

                def _pump_brain() -> None:
                    """Slow timer (~5 fps) — brain render only, newest frame only."""
                    latest = None
                    try:
                        while True:
                            latest = brain_queue.get_nowait()
                    except _queue.Empty:
                        pass
                    if latest is None or latest[0] != brain_plot.band:
                        return
                    try:
                        brain_plot.update_from_arrays(*latest[2:], deferred=True, scale=latest[1])
                        brain_plot.plotter.render()
                        brain_plot.write_frame_if_recording()
                    except Exception:
                        # Display only, but a frozen brain must not be the only
                        # sign: the first failure is reported.
                        if not _brain_pump_warned[0]:
                            _brain_pump_warned[0] = True
                            logger.warning("Updating the brain display failed.", exc_info=True)

                brain_timer = QTimer()
                brain_timer.setInterval(200)  # 5 fps — brain doesn't need more
                brain_timer.timeout.connect(_pump_brain)
                brain_timer.start()

            raw_timer: Optional[QTimer] = None
            if raw_plot is not None:
                _raw_warned = [False]

                def _pump_raw() -> None:
                    try:
                        while not raw_queue.empty():
                            chunk = raw_queue.get_nowait()
                            raw_plot.push(chunk)
                    except Exception:
                        # Report the first failure; an empty viewer is otherwise
                        # indistinguishable from a stream with no data.
                        if not _raw_warned[0]:
                            _raw_warned[0] = True
                            logger.warning("Raw viewer update failed.", exc_info=True)

                raw_timer = QTimer()
                raw_timer.setInterval(33)  # ~30 fps
                raw_timer.timeout.connect(_pump_raw)
                raw_timer.start()
                raw_plot.closed.connect(raw_timer.stop)

            # On a slow machine the viewers' timers stretch together rather than starve
            # the event loop. Not the NF pump: NFPlot counts each push as 1/30 s.
            _paced = []
            if topo_timer is not None:
                _paced.append((topo_timer, 200))
            if psd_timer is not None:
                _paced.append((psd_timer, 200))
            if spec_timer is not None:
                _paced.append((spec_timer, 200))
            if brain_timer is not None:
                _paced.append((brain_timer, 200))
            if raw_timer is not None:
                _paced.append((raw_timer, 33))
                _paced.append((raw_plot._flush_timer, 33))
            if conn_timer is not None:
                _paced.append((conn_timer, 250))
            shedder = LoadShedder(_paced)
            shedder.start()
            try:
                app.exec()  # blocks here; drives all three windows in parallel
            finally:
                shedder.stop()

        else:
            # Headless: until acquisition finishes, but bounded, so that a thread
            # stuck on the stream or a modality cannot hang this call.
            try:
                acq_thread.join(timeout=duration + _ACQ_STOP_TIMEOUT)
            except KeyboardInterrupt as exc:
                # End as for a failure: stop the thread, save what was recorded, re-raise.
                # Returning would leave the thread reading a disconnected stream.
                logger.warning("Interrupted; saving what was recorded so far.")
                _interrupted.append(exc)

        # Asked first: the loop runs to `t_start + duration` whether or not the
        # windows are open.
        stop_event.set()
        acq_thread.join(timeout=_ACQ_STOP_TIMEOUT)
        abandoned = acq_thread.is_alive()
        if not abandoned:  # else the thread may still be using the features
            self._baseline_ref, self._baseline_ref_note = self._baseline_reference(
                mods, nf_fns, precomps, signal_smoothing, normalized=zscore_normalize
            )
            if self._baseline_ref:
                # Shifts from each trial's start, which an absolute level does not describe.
                self._baseline_ref.update(dict.fromkeys(_trial_mods))
        if abandoned:
            with _commit_lock:
                _abandoned.set()
                lens, counts = _committed[0]
            logger.warning(
                "The acquisition thread did not stop within %g s; the session is being "
                "saved up to its last whole window without it.",
                _ACQ_STOP_TIMEOUT,
            )
            # The thread may still append but never removes, so the first `n` items are
            # final; copies cut there are saved.
            _final = {id(x): x[:n] for x, n in zip(_window_lists, lens)}
            _final_n = {id(c): n for c, n in zip(_window_counters, counts)}
        else:
            _final = {id(x): x for x in _window_lists}
            _final_n = {id(c): c[0] for c in _window_counters}
        # After the join, so no brain task runs during the save; not waited on for an
        # abandoned thread, whose stuck task would hang here.
        if getattr(self, "executor", None) is not None:
            self.executor.shutdown(wait=not abandoned, cancel_futures=abandoned)

        # Persist results

        n_tot = _final_n[id(_n_total_windows)]
        n_gated = _final_n[id(_n_gated)]
        self.nf_data = {m: _final[id(v)] for m, v in nf_data.items()}
        self.reward_data = {m: _final[id(v)] for m, v in reward_data.items()}
        self.rewarded_data = {m: [bool(x) for x in _final[id(v)]] for m, v in rewarded_data.items()}
        self.threshold_data = {m: _final[id(v)] for m, v in threshold_data.items()}
        self._zscore_normalize = zscore_normalize
        # The protocols themselves: create_report reads `current_threshold`, gone
        # with this frame.
        self._protocols = _proto_map
        self._combined_name = combined_name if combiner is not None else None
        # Absolute LSL-clock onsets; `save()` converts to session-relative.
        self.window_onsets = _final[id(_win_onsets)]
        self.window_durations = _final[id(_win_durations)]
        self.n_short_windows = _final_n[id(_n_short)]
        self.window_conditions = _final[id(_win_conditions)]
        self.window_marker_counts = _final[id(_win_marker_counts)]
        self.window_gated = _final[id(_win_gated)]
        self.window_paused = _final[id(_win_paused)]
        self.n_paused_windows = _final_n[id(_n_paused)]
        self.window_rejected = _final[id(_win_rejected)]
        self.window_artifact = _final[id(_win_artifact)]
        n_rejected = _final_n[id(_n_rejected)]
        self.n_rejected_windows = n_rejected
        self.bad_window_rate = (
            (n_rejected / n_tot if n_tot > 0 else 0.0) if _potato is not None else None
        )
        self.bad_channels_found = dict(_bad_found) if _channel_detector is not None else None
        if _potato is not None and n_tot > 0 and n_rejected / n_tot > 0.2:
            logger.warning(
                "%d of %d windows (%.0f %%) were rejected as outside the baseline's "
                "potato. Check the electrodes, or whether the baseline was recorded in "
                "the same conditions as the session.",
                n_rejected,
                n_tot,
                100 * n_rejected / n_tot,
            )
        self.markers = list(_markers)
        self.gate_conditions = gate_conditions
        self.n_gated_windows = n_gated
        self._raw_chunks = _final[id(_raw_chunks)]
        self._raw_starts = _final[id(_raw_starts)]
        self._raw_ends = _final[id(_raw_ends)]

        # A gate that never opened looks like a working session from outside: the
        # subject just never receives anything.
        if gate_conditions is not None and n_tot > 0 and n_gated == n_tot:
            logger.warning(
                "Every one of the %d windows was outside gate_conditions=%s, so no "
                "feedback was delivered for the entire run. %d marker(s) arrived. "
                "Check that the paradigm publishes the expected codes, and that both "
                "streams are clock-synchronised if they come from different machines.",
                n_tot,
                gate_conditions,
                len(_markers),
            )
        if estimate_delays:
            self.latencies = {
                "sample_to_read": _final[id(_lat_read)],
                "sample_to_output": _final[id(_lat_out)],
            }
            self.acq_delays = _final[id(_acq_delays)]
            self.artifact_delays = _final[id(_art_delays)]
            self.method_delays = {m: _final[id(v)] for m, v in _meth_delays.items()}
        n_artifact = _final_n[id(_n_artifact_windows)]
        self.artifact_rate = n_artifact / n_tot if n_tot > 0 else 0.0
        self.n_artifact_windows = n_artifact
        self.n_total_windows = n_tot
        self.operator_events = list(_op_events)
        _verdicts = _final[id(_win_crossed)]
        _rates = {}
        for m in _proto_map:
            _seen = [bool(v[m]) for v in _verdicts if m in v]
            if _seen:
                _rates[m] = float(np.mean(_seen))
        # A run that failed or was interrupted is not one to compare with.
        if _rates and not _acq_error and not _interrupted:
            if not hasattr(self, "run_history"):  # an RTStream from before 1.4
                self.run_history = []
            self.run_history.append(
                {
                    "label": f"run {run}" if run is not None else f"#{len(self.run_history) + 1}",
                    "reward_rate": _rates,
                }
            )
        self.snr_data = _final[id(_snr_data)] if track_snr else []

        # Before saving, so a failed save leaves none on screen; all of them, or a
        # second block stacks a new set on top.
        for _w in (nf_plot, raw_plot, topo_plot, psd_plot, spec_plot, conn_plot, op_panel):
            if _w is not None:
                try:
                    _w.close()
                except Exception:
                    logger.debug("Closing %s failed.", type(_w).__name__, exc_info=True)
        if brain_plot is not None:
            # Not a QWidget: a PyVista plotter, with no close() of its own.
            try:
                brain_plot.stop_recording()
            except Exception:
                logger.debug("Stopping the brain recording failed.", exc_info=True)
            try:
                brain_plot.plotter.close()
            except Exception:
                logger.debug("Closing the brain plotter failed.", exc_info=True)
        # Let go, so they are freed on this thread: a thread that outlived the join,
        # or a failed save's traceback, would keep them alive.
        nf_plot = raw_plot = topo_plot = psd_plot = brain_plot = conn_plot = op_panel = None
        spec_plot = None
        signal_timer = conn_timer = topo_timer = psd_timer = brain_timer = raw_timer = None
        op_timer = done_timer = spec_timer = None
        _paced = shedder = None

        try:
            saved_files = self.save(
                nf_data=self.save_nf_signal,
                acq_delay=True,
                artifact_delay=True,
                method_delay=True,
                raw_data=save_raw,
                format="json",
                # The TSV and its sidecar are what analysis pipelines read; the JSON is the
                # full record.
                bids_tsv=save_tsv,
                disconnect=disconnect,
            )
        except Exception as exc:
            if not _acq_error:
                if _interrupted:
                    exc.add_note("The run had been interrupted (KeyboardInterrupt).")
                raise
            # Log, don't raise: the acquisition error is the one to raise, and raising
            # here would replace its context.
            logger.error("Saving the failed run failed too.", exc_info=True)
            _acq_error[0].add_note(f"Saving the run then failed too: {exc!r}")
            saved_files = {}
        for kind, path in saved_files.items():
            logger.info("Saved %s → %s", kind, path)

        # Only now, so that what was recorded before the failure is already on
        # disk and in nf_data.
        if _acq_error:
            # Popped: through the thread's frame, the traceback references this list and
            # would keep the run's locals alive.
            raise _acq_error.pop()
        if _interrupted:
            raise _interrupted.pop()
        if abandoned:
            raise RuntimeError(
                f"The acquisition thread did not stop within {_ACQ_STOP_TIMEOUT:g} s of "
                "the end of the run, so the session was saved up to its last whole "
                "window without it. Something it waits on — the stream or a modality — "
                "is stuck."
            )

    def _brain_kernel(self) -> tuple[np.ndarray, list[np.ndarray]]:
        """The inverse as one matrix, for the brain display, and its vertices.

        ``apply_inverse_raw`` prepared the inverse operator from scratch for
        every window, which was most of the brain display's cost. The inverse is
        linear, so applying it once to an identity "recording" — one sample per
        good channel — gives the matrix taking any window to its sources, the
        average-reference projection included.
        """
        if self.subject_fs_id != "fsaverage" or self.source_space != "surface":
            raise ValueError(
                "The brain-activation display draws fsaverage's cortex, so it needs "
                "subject_fs_id='fsaverage' and source_space='surface'."
            )
        n = len(self._acquired_ch_names(use_picks=False))
        raw = self._prepare_raw_array(np.eye(n), use_picks=False)
        stc = apply_inverse_raw(raw, self.inv, lambda2=1.0 / 9, pick_ori="normal", verbose=False)
        if len(stc.vertices) != 2 or max(v.max() for v in stc.vertices) >= N_ICO5:
            raise ValueError(
                "The brain-activation display needs an ico-5 (or coarser) surface "
                "source space on fsaverage."
            )
        return stc.data, stc.vertices

    def _read_window(
        self, winsize: Optional[float], all_channels: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """The latest ``winsize`` seconds from the stream, in SI units.

        Every good channel, or with ``all_channels`` every channel, bads
        included, in ``rec_info`` order. The only way mne-rt reads the stream,
        so that a stream declared in µV is converted once, here (see
        :func:`_si_scale`).
        """
        return self._get_data_si(winsize, exclude=() if all_channels else "bads")

    def _read_new(self, winsize: float) -> tuple[np.ndarray, np.ndarray, int]:
        """:meth:`_read_window`, and how many samples arrived since the last read."""
        before = getattr(self, "_samples_arrived", 0)
        data, ts = self._read_window(winsize)
        return data, ts, getattr(self, "_samples_arrived", 0) - before

    def _get_data_si(
        self,
        winsize: Optional[float] = None,
        picks: Any = None,
        exclude: Any = "bads",
    ) -> tuple[np.ndarray, np.ndarray]:
        """``stream.get_data``, converted to SI units if the stream is not in them."""
        # Counted before the read, which resets the stream's count: every sample
        # that arrived, whatever its timestamp says (see record_main's raw).
        n_new = getattr(self.stream, "n_new_samples", None)
        if isinstance(n_new, (int, np.integer)):
            self._samples_arrived = getattr(self, "_samples_arrived", 0) + int(n_new)
        data, ts = self.stream.get_data(winsize, picks=picks, exclude=exclude)
        scale = getattr(self, "_si_scale", None)
        if scale is None:
            return data, ts
        # Which channels came back, resolved as mne-lsl resolves them. Memoised
        # for the reads mne-rt makes many times a second (no picks).
        key = (
            tuple(exclude) if not isinstance(exclude, str) else exclude,
            tuple(self.stream.info["bads"]),
        )
        rows = self._si_rows.get(key) if picks is None else None
        if rows is None:
            from mne._fiff.pick import _picks_to_idx

            rows = _picks_to_idx(self.stream.info, picks, none="all", exclude=exclude)
            if picks is None:
                self._si_rows[key] = rows
        return data * scale[rows, np.newaxis], ts

    def _disconnect(self, *, announce: bool = False) -> None:
        """Stop the M/EEG stream, the marker stream and the mock player.

        Safe to call again on what is already disconnected. ``announce`` is
        passed on to :meth:`_teardown_marker_stream`.
        """
        self._teardown_session_streams()
        self._teardown_marker_stream(announce=announce)
        self._stop_mock_player()

    def _stop_mock_player(self) -> None:
        """Stop the mock LSL player, if one is running."""
        if getattr(self, "_mock_player", None) is not None:
            try:
                self._mock_player.stop()
            except Exception:
                pass
            self._mock_player = None

    # Offline replay

    @verbose
    def replay(
        self,
        fname: str,
        modality: Union[str, list[str]] = "sensor_power",
        duration: Optional[float] = None,
        winsize: float = 1.0,
        verbose: Union[bool, str, None] = None,
        **record_main_kwargs,
    ) -> None:
        """Replay a saved recording as a mock LSL session.

        Loads a pre-recorded M/EEG file (any MNE-readable format), streams it
        via :class:`~mne_lsl.player.PlayerLSL` at its native sampling rate,
        and passes the live stream through :meth:`record_main` — exercising
        the full real-time pipeline (artifact correction, feature extraction,
        protocol evaluation) without live hardware.

        Useful for:

        * Offline parameter tuning (test different protocols on the same data).
        * Verifying pipeline latency and modality behaviour.
        * Reproducing a session with modified parameters.

        Parameters
        ----------
        fname : str
            Path to any MNE-readable recording
            (``.fif``, ``.vhdr``, ``.edf``, ``.bdf``, ``.set``, …).
        modality : str | list of str, default "sensor_power"
            NF modality(ies) to extract.
        duration : float | None, default None
            Duration of replay in seconds.  ``None`` infers the full recording
            length from the file.
        winsize : float, default 1.0
            Analysis window length in seconds.
        verbose : bool | str | None, default None
            Override instance verbosity for this call.
        **record_main_kwargs
            Additional keyword arguments forwarded to :meth:`record_main`
            (e.g. ``protocol``, ``modality_params``, ``track``).

        Examples
        --------
        Replay a saved EEG file and run a ZScore protocol offline::

            from mne_rt.protocols import ZScoreProtocol
            nf.replay(
                "sub-01/ses-01/eeg/sub-01_ses-01_task-neurofeedback_eeg.fif",
                modality="sensor_power",
                protocol=ZScoreProtocol(),
                viewers=[],
            )
            print(f"Artifact rate: {nf.artifact_rate:.1%}")

        .. versionadded:: 1.0.0
        """
        if duration is None:
            _raw_probe = mne.io.read_raw(fname, preload=False, verbose=False)
            duration = float(_raw_probe.times[-1])
            del _raw_probe

        self.connect_to_lsl(
            mock_lsl=True,
            fname=fname,
            n_repeat=1,
            verbose=verbose,
        )
        self.record_main(
            duration=duration,
            modality=modality,
            winsize=winsize,
            verbose=verbose,
            **record_main_kwargs,
        )

    # Multi-run session

    @verbose
    def run_blocks(
        self,
        blocks: list[dict],
        rest_duration: float = 30.0,
        verbose: Union[bool, str, None] = None,
    ) -> list[dict]:
        """Run multiple NF blocks separated by rest periods.

        Each block calls :meth:`record_main` with the parameters given in the
        corresponding dict.  Blocks are separated by ``rest_duration`` seconds
        of silence (no acquisition, no feedback).

        Parameters
        ----------
        blocks : list of dict
            Each dict is passed as keyword arguments to :meth:`record_main`.
            The key ``"rest"`` (optional) overrides ``rest_duration`` for the
            pause *after* that block.  All other keys must be valid
            :meth:`record_main` parameters.

            Minimal example::

                blocks = [
                    {"duration": 120, "modality": "sensor_power"},
                    {"duration": 120, "modality": "sensor_power", "rest": 60},
                    {"duration": 120, "modality": "sensor_power"},
                ]

        rest_duration : float, default 30.0
            Default inter-block rest period in seconds.
        verbose : bool | str | None, default None
            Override instance verbosity for this call.

        Returns
        -------
        all_nf_data : list of dict
            One dict per block, each matching :attr:`nf_data` from that block's
            :meth:`record_main` call.  Also stored as :attr:`block_nf_data`.

        Raises
        ------
        Exception
            Whatever :meth:`record_main` raised for a block whose acquisition
            failed. The remaining blocks are not run, and the stream is
            disconnected as at the end of a full sequence. The blocks of this
            call that finished stay in :attr:`block_results` and
            :attr:`block_nf_data`, which always describe the most recent call,
            and on disk. If the failed block got as far as recording, its
            partial data is in :attr:`nf_data` and on disk too; if it failed
            before, for instance on an invalid argument, :attr:`nf_data` still
            holds the previous block's.

        Notes
        -----
        :meth:`save` is called internally at the end of *each* block by
        :meth:`record_main`.  Each block is written under its own BIDS
        ``run-`` entity — ``run-01``, ``run-02``, … — so one block no longer
        overwrites the previous one's files.  Pass ``"run"`` in a block dict to
        override the index.

        The stream stays connected between blocks.  Only the final block
        disconnects it, because :meth:`save`'s teardown also stops the mock
        player, which reconnecting the stream alone cannot undo.

        The returned list carries each block's feature time-series.
        :attr:`block_results` carries the rest — rewards, window onsets and
        durations, dropped-window counts and artifact rates — which are
        otherwise overwritten by the following block.

        Protocol objects are **not** reset between blocks: a
        :class:`~mne_rt.protocols.ZScoreProtocol` passed to two blocks carries
        its running statistics from one into the next.  A combiner *is* reset.
        If you want a protocol to start fresh, pass a new instance per block.

        Examples
        --------
        Three 2-minute NF runs separated by 30-second rests::

            nf.connect_to_lsl(mock_lsl=True, fname="recording.fif")
            nf.record_baseline(baseline_duration=60)
            results = nf.run_blocks(
                blocks=[
                    {"duration": 120, "modality": "sensor_power",
                     "viewers": []},
                    {"duration": 120, "modality": "sensor_power",
                     "viewers": []},
                    {"duration": 120, "modality": "sensor_power",
                     "viewers": []},
                ],
                rest_duration=30.0,
            )
            for i, block_data in enumerate(results):
                vals = block_data["sensor_power"]
                print(f"Block {i+1}: {len(vals)} windows, mean={sum(vals)/len(vals):.4f}")

        .. versionadded:: 1.0.0
        """
        if not blocks:
            raise ValueError("`blocks` must be a non-empty list of dicts.")

        # Once, up front: a block may be a one-shot iterable. Before the results are
        # reset, so a bad block keeps the last call's.
        blocks = [dict(block) for block in blocks]
        end_disconnected = blocks[-1].get("disconnect", True)

        all_nf_data: list[dict] = []
        all_artifact_rates: list[float] = []
        all_snr_data: list[list] = []
        all_results: list[dict] = []

        # Bound before the loop, so the finished blocks survive a failing one.
        self.block_nf_data = all_nf_data
        self.block_artifact_rates = all_artifact_rates
        self.block_snr_data = all_snr_data
        self.block_results = all_results

        try:
            for i, block in enumerate(blocks):
                block_kwargs = dict(block)
                post_rest = float(block_kwargs.pop("rest", rest_duration))
                _last = i == len(blocks) - 1

                logger.info(
                    "run_blocks: starting block %d/%d (duration=%.0f s)",
                    i + 1,
                    len(blocks),
                    block_kwargs.get("duration", 0),
                )
                # Popped first, or `**block_kwargs` could repeat a keyword. Only the last
                # block disconnects: save() stops the mock player.
                block_run = block_kwargs.pop("run", i + 1)
                block_disconnect = block_kwargs.pop("disconnect", _last)
                self.record_main(
                    verbose=verbose,
                    run=block_run,
                    disconnect=block_disconnect,
                    **block_kwargs,
                )
                # Everything record_main rebinds: the next block overwrites it.
                all_nf_data.append(dict(self.nf_data))
                all_artifact_rates.append(self.artifact_rate)
                all_snr_data.append(list(self.snr_data))
                all_results.append(
                    {
                        "run": block_run,
                        "nf_data": dict(self.nf_data),
                        "reward_data": {k: list(v) for k, v in self.reward_data.items()},
                        "rewarded_data": {
                            k: list(v) for k, v in getattr(self, "rewarded_data", {}).items()
                        },
                        "threshold_data": {
                            k: list(v) for k, v in getattr(self, "threshold_data", {}).items()
                        },
                        "window_onsets": list(getattr(self, "window_onsets", [])),
                        "window_durations": list(getattr(self, "window_durations", [])),
                        "n_short_windows": getattr(self, "n_short_windows", 0),
                        "artifact_rate": self.artifact_rate,
                        "n_total_windows": getattr(self, "n_total_windows", 0),
                        "n_artifact_windows": getattr(self, "n_artifact_windows", 0),
                        "snr_data": list(self.snr_data),
                        # Present only with estimate_delays=True, and overwritten by
                        # the next block like everything else here.
                        "acq_delays": list(getattr(self, "acq_delays", [])),
                        "artifact_delays": list(getattr(self, "artifact_delays", [])),
                        "method_delays": {
                            k: list(v) for k, v in getattr(self, "method_delays", {}).items()
                        },
                        "operator_events": list(getattr(self, "operator_events", [])),
                    }
                )
                if getattr(self, "_operator_ended", False):
                    # Ended from the operator panel: the whole sequence, not one block.
                    logger.info("run_blocks: ended by the operator after block %d.", i + 1)
                    if not _last and end_disconnected:
                        self._disconnect()
                    break

                if not _last and post_rest > 0:
                    logger.info("run_blocks: rest period %.0f s …", post_rest)
                    _session_timing(self.stream)[1](post_rest)
        except BaseException:
            # The remaining blocks and the last disconnect will not run: done here,
            # without replacing the error.
            if end_disconnected:
                try:
                    self._disconnect()
                except Exception:
                    logger.debug("Disconnecting after a failed block failed.", exc_info=True)
            raise

        return all_nf_data

    # Modality-params property

    @property
    def modality_params(self) -> dict:
        """Per-modality parameter overrides applied during the NF session.

        A flat or nested dict that maps modality keys (e.g. ``"sensor_power"``)
        to keyword arguments forwarded to the corresponding feature extractor.
        ``None`` is accepted on assignment and normalised to ``{}``.

        Examples
        --------
        >>> nf.modality_params = {"sensor_power": {"frange": [10, 12]},
        ...                       "erd_ers": {"frange": [8, 13]}}
        """
        return self._modality_params

    @modality_params.setter
    def modality_params(self, params: Optional[dict]) -> None:
        if params is not None and not isinstance(params, dict):
            raise ValueError("`modality_params` must be a dict or None.")
        self._modality_params = params or {}

    # Preprocessing helpers

    def _prepare_raw_array(self, data: np.ndarray, use_picks: bool = True) -> RawArray:
        """Wrap data in a RawArray; set average EEG reference for EEG data."""
        raw = RawArray(data, self._acquired_info(use_picks=use_picks), verbose=False)
        if self.data_type == "eeg":
            raw.set_eeg_reference("average", projection=True)
        return raw

    def get_blink_template(
        self,
        max_iter: int = 800,
        method: str = "infomax",
        n_components: Union[int, float, None] = 0.95,
        fit_params: Optional[dict] = None,
        random_state: Optional[int] = 0,
        iclabel_threshold: float = 0.5,
    ) -> None:
        """Identify the eye-blink ICA component from baseline EEG.

        Fits ICA on :attr:`raw_baseline` and labels its components with
        ICLabel. Sets ``self.blink_template``, the blink component's spatial
        map (``None`` when no component reaches ``iclabel_threshold``), and
        ``self.blink_template_ch_names``, the channels its rows belong to.
        ORICA removes the components that match it during the session.

        Parameters
        ----------
        max_iter : int, default 800
            Maximum number of ICA fitting iterations.
        method : str, default "infomax"
            ICA algorithm passed to :class:`mne.preprocessing.ICA`.
            Common choices: ``"infomax"``, ``"fastica"``, ``"picard"``.
        n_components : int | float | None, default 0.95
            Number of PCA components before ICA.  A float in (0, 1) retains
            enough components to explain that fraction of variance.  ``None``
            uses all channels.  Falls back to ``5`` if the initial fit fails.
        fit_params : dict | None, default None
            Extra keyword arguments forwarded to the ICA solver.  ``None``
            defaults to ``{"extended": True}`` for infomax (recommended).
        random_state : int | None, default 0
            Seed for reproducible ICA solutions.
        iclabel_threshold : float, default 0.5
            Minimum ICLabel probability for a component to be classified as
            ``"eye blink"``.  Lower values are more permissive; higher values
            require stronger confidence.

        Notes
        -----
        ICLabel needs onnxruntime or PyTorch installed.

        Examples
        --------
        For a session created with ``artifact_correction="orica"``::

            nf.record_baseline(baseline_duration=120)
            nf.get_blink_template()
            nf.record_main(duration=300, modality="sensor_power")
        """
        self.blink_template = create_blink_template(
            self.raw_baseline,
            max_iter=max_iter,
            method=method,
            n_components=n_components,
            fit_params=fit_params,
            random_state=random_state,
            iclabel_threshold=iclabel_threshold,
        )
        # The channels ICA was fitted on, the template's rows: good data channels.
        self.blink_template_ch_names = (
            self.raw_baseline.copy().pick("data", exclude="bads").ch_names
        )

    def run_orica(
        self,
        n_channels: int,
        learning_rate: float = 0.03,
        block_size: int = 256,
        online_whitening: bool = True,
        calibrate_pca: bool = False,
        forgetfac: float = 0.99,
        nonlinearity: str = "tanh",
        random_state: Optional[int] = None,
        n_components: Union[int, float, None] = None,
    ) -> None:
        """Initialise an Online Recursive ICA (ORICA) instance.

        ORICA is a streaming, adaptive ICA algorithm that updates its
        unmixing matrix incrementally as each new EEG block arrives —
        without ever storing the full recording.  It is the preferred
        real-time alternative to offline ICA when the signal statistics
        change over time (non-stationarity).

        Parameters
        ----------
        n_channels : int
            Number of EEG/MEG channels.  Must match the channel count
            of the data passed to each subsequent :meth:`~mne_rt.tools.ORICA.partial_fit`
            or :meth:`~mne_rt.tools.ORICA.fit_transform` call.
        learning_rate : float, default 0.03
            Step of the online natural-gradient update of the unmixing
            matrix W during the session. Larger values adapt faster but may
            lose what was learned from the baseline.
        block_size : int, default 256
            Number of samples per update block.  Smaller blocks give
            finer temporal resolution at the cost of noisier gradient
            estimates.  Must be ≥ ``n_channels``.
        online_whitening : bool, default True
            If ``True``, a recursive PCA whitening step is applied to
            each block before the ICA update, keeping the algorithm
            numerically stable as signal variance drifts.
        calibrate_pca : bool, default False
            If ``True``, the whitening is estimated from the baseline and
            then kept fixed.
        forgetfac : float, default 0.99
            Forgetting factor of the running covariance, per block
            (1.0 = no forgetting). Values < 1 follow gradual changes.
        nonlinearity : str, default "tanh"
            Score function of the extended-infomax update: ``"tanh"``,
            ``"pow3"`` or ``"gauss"``.
        random_state : int | None, default None
            Seed of the order in which the baseline is visited when fitting.
        n_components : int | float | None, default None
            Principal components kept before ICA (see
            :class:`~mne_rt.tools.ORICA`). :meth:`record_main` chooses as many
            as its baseline supports when it creates one.

        See Also
        --------
        mne_rt.tools.ORICA : The underlying ORICA implementation.
        RTStream.get_blink_template : Compute a blink spatial template
            to guide component identification.

        Notes
        -----
        With ``artifact_correction="orica"``, :meth:`record_main` creates one
        with the defaults if none matches the analysed channels, fits it on
        the baseline, then adapts it on each new sample and removes the
        components matching the blink template of :meth:`get_blink_template`.
        Call it before :meth:`record_main` only to tune these settings.
        """
        self.orica = ORICA(
            n_channels=n_channels,
            learning_rate=learning_rate,
            block_size=block_size,
            online_whitening=online_whitening,
            calibrate_pca=calibrate_pca,
            forgetfac=forgetfac,
            nonlinearity=nonlinearity,
            random_state=random_state,
            n_components=n_components,
        )

    def _analysed_picks(self) -> list[int]:
        """Indices in ``rec_info`` of the channels a window holds, in its order."""
        names = self.rec_info["ch_names"]
        return [names.index(ch) for ch in self._acquired_ch_names()]

    def _baseline_windows(self, winsize: float) -> np.ndarray:
        """The filtered baseline cut into consecutive ``winsize`` windows,
        shape (n_windows, n_channels, n_samples)."""
        baseline = self._filtered_baseline()
        n = int(round(winsize * float(self.raw_baseline.info["sfreq"])))
        n_windows = baseline.shape[1] // n
        return (
            baseline[:, : n_windows * n].reshape(baseline.shape[0], n_windows, n).transpose(1, 0, 2)
        )

    def _fit_potato(self, params: dict, winsize: float):
        """A RiemannianPotatoDetector fitted on the baseline's windows."""
        from mne_rt.tools import RiemannianPotatoDetector

        if getattr(self, "raw_baseline", None) is None:
            raise RuntimeError(
                'track={"bad_windows": ...} fits its detector on the baseline: call '
                "record_baseline() first."
            )
        windows = self._baseline_windows(winsize)
        if len(windows) < 10:
            raise ValueError(
                f'track={{"bad_windows": ...}} needs at least 10 baseline windows of '
                f"{winsize} s to fit its detector; the baseline holds {len(windows)}. "
                "Record a longer baseline."
            )
        return RiemannianPotatoDetector(**params).fit(windows)

    def _notch_freqs(self) -> list:
        """``notch_freq`` as a list of floats, however it was set."""
        if self.notch_freq is None:
            return []
        return [float(f) for f in np.atleast_1d(self.notch_freq)]

    def _baseline_reference(self, mods, fns, precomps, smoothing, *, normalized):
        """Each feature over the baseline's windows, computed as the session
        computes it, smoothing included: the reference a run is compared with.
        Called after the session, so its feature calls change nothing it used.

        Returns ``({modality: {"mean", "sd", "n_windows"} | None}, None)``, or
        ``(None, why)`` when the baseline's values would not be the session's.
        """
        if getattr(self, "raw_baseline", None) is None:
            return None, "no baseline was recorded"
        if normalized:
            return None, "the session's values are z-scores, the baseline's would not be"
        if self.artifact_correction:
            return None, (
                f"the session's windows are corrected ({self.artifact_correction}), "
                "the baseline is not"
            )
        try:
            data = self._filtered_baseline()
        except Exception as err:  # e.g. a channel analysed now that the baseline lacks
            logger.debug("No baseline reference.", exc_info=True)
            return None, f"the baseline could not be read as the session's windows ({err})"
        n, hop = self.window_size_s, max(1, self.window_size_s // 2)
        starts = list(range(0, data.shape[1] - n + 1, hop))[-_BASELINE_REF_WINDOWS:]
        if not starts:
            return None, "the baseline is shorter than one window"
        ref: dict = {}
        budget = _BASELINE_REF_SECONDS / max(1, len(mods))
        for m, fn, pre in zip(mods, fns, precomps):
            deadline = time.perf_counter() + budget
            # A feature's state cells (lists) are copied: the session starts from its own.
            pre = {k: list(v) if isinstance(v, list) else v for k, v in pre.items()}
            values, ema = [], None
            try:
                for s in starts:
                    v = float(fn(data[:, s : s + n], **pre)[0])
                    ema = (
                        v
                        if ema is None or not np.isfinite(ema)
                        else smoothing * v + (1 - smoothing) * ema
                    )
                    values.append(ema)
                    if time.perf_counter() > deadline:
                        break  # a slow feature: what it computed so far
            except Exception:
                logger.debug("No baseline reference for %s.", m, exc_info=True)
                ref[m] = None
                continue
            v = np.asarray(values)
            v = v[np.isfinite(v)]
            ref[m] = (
                {
                    "mean": float(v.mean()),
                    "sd": float(v.std(ddof=1)) if v.size > 1 else None,
                    "n_windows": int(v.size),
                }
                if v.size
                else None
            )
        return ref, None

    def _filtered_baseline(self) -> np.ndarray:
        """The baseline on the analysed channels, filtered as the session's stream
        filters its windows (band-pass, then each notch), so what is fitted on it
        matches what it is applied to."""
        baseline = self._baseline_data()
        if getattr(self, "_prefiltered_baseline", None) is self.raw_baseline:
            return baseline
        return self._filter_as_stream(baseline, float(self.raw_baseline.info["sfreq"]))

    def _filter_as_stream(self, data: np.ndarray, sfreq: float) -> np.ndarray:
        """``data`` (channels, times) recorded before the session, filtered as the
        session's stream will filter its windows."""
        bands = [tuple(self.bandpass_freq)] if self.bandpass_freq is not None else []
        bands += [_notch_band(f) for f in self._notch_freqs()]
        return _filter_causal(data, sfreq, bands)

    def _blink_template_on_analysed(self, method: str) -> np.ndarray:
        """The blink template on the analysed channels, in their order; refused
        without one, as ``method`` would then remove nothing or components
        picked by chance."""
        template = getattr(self, "blink_template", None)
        if template is None:
            raise RuntimeError(
                f'artifact_correction="{method}" needs a blink template: call '
                "get_blink_template() after record_baseline(). If it found no blink "
                f"component in the baseline, there is nothing for {method} to remove."
            )
        names = self._acquired_ch_names()
        template = np.asarray(template, dtype=float).ravel()
        t_names = getattr(self, "blink_template_ch_names", None)
        if t_names is not None and len(t_names) == template.size:
            missing = [ch for ch in names if ch not in t_names]
            if missing:
                raise RuntimeError(
                    f"The blink template has no value for the analysed channels {missing}; "
                    "leave them out with picks."
                )
            return template[[list(t_names).index(ch) for ch in names]]
        if template.size != len(names):
            raise RuntimeError(
                f"The blink template has {template.size} values for {len(names)} analysed channels."
            )
        return template

    def _orica_setup(self) -> np.ndarray:
        """Fit ORICA on the baseline and return the blink template, both on the
        analysed channels. Refused without a template, as ORICA would then
        remove nothing or components picked by chance."""
        template = self._blink_template_on_analysed("orica")
        names = self._acquired_ch_names()
        baseline = self._filtered_baseline()
        orica = getattr(self, "orica", None)
        if orica is None or orica.n_channels != len(names):
            # ICA needs about 20 n**2 samples for n sources: as many components
            # as the baseline supports.
            n_comp = int(np.clip(np.sqrt(baseline.shape[1] / 20), 2, len(names)))
            self.run_orica(n_channels=len(names), n_components=n_comp)
        if baseline.shape[1] < 4 * self.orica.block_size:
            raise RuntimeError(
                f"The baseline has {baseline.shape[1]} samples, too few to fit ORICA "
                f"(at least {4 * self.orica.block_size}); record a longer one, ideally "
                "a minute or more with blinks."
            )
        fitted_on = getattr(self, "_orica_fitted_on", (None, None))
        if fitted_on[0] is not self.raw_baseline or fitted_on[1] != tuple(names):
            self.orica.fit(baseline)
            self._orica_fitted_on = (self.raw_baseline, tuple(names))
        return template

    @verbose
    def fit_gedai(
        self,
        band: tuple[float, float] = (8.0, 13.0),
        shrinkage: float = 0.01,
        use_leadfield: bool = True,
        verbose: Union[bool, str, None] = None,
        *,
        multiband: Union[bool, Literal["causal"]] = False,
        wavelet_level: Union[int, str] = "auto",
        cycles_per_wavelet: Optional[int] = None,
        gedai_n_jobs: int = 1,
        causal_wavelet_low_cutoff: float = 0.5,
        causal_prefilter_mode: Literal["reference", "lowcut", "none"] = "reference",
        causal_broadband_pass: bool = True,
    ) -> None:
        """Fit a GEDAI denoiser from the recorded baseline.

        Must be called after :meth:`record_baseline` and before
        :meth:`record_main` when ``artifact_correction="gedai"``.

        Parameters
        ----------
        band : tuple of float, default (8.0, 13.0)
            Target frequency band ``(low_Hz, high_Hz)`` used when fitting
            in single-band, band-filter mode (``multiband=False`` and
            ``use_leadfield=False``). Ignored otherwise.
        shrinkage : float, default 0.01
            Tikhonov regularisation strength applied to the reference
            covariance before solving the generalised eigenvalue problem.
            Larger values improve numerical stability at the cost of
            slightly less discriminative spatial filters.
        use_leadfield : bool, default True
            If ``True`` and a forward solution is available
            (i.e., :meth:`compute_inv_operator` has been called), fit in
            **leadfield mode** — the true GEDAI algorithm (Ros et al., 2025).
            The forward gain matrix :math:`\\mathbf{L}` is used as the
            reference covariance :math:`\\mathbf{R} = \\mathbf{L}\\mathbf{L}^\\top`,
            so components that best explain the theoretical brain-source
            model are kept and non-leadfield-aligned components (artifacts)
            are removed.

            If ``False``, or if no forward solution is available, falls back
            to band-filter mode: the GEP is solved between the band-filtered
            and broadband EEG covariances (Cohen, 2022).
        multiband : bool | "causal", default False
            If ``"causal"`` (or ``True``),
            fit a :class:`~mne_rt.tools.AdaptiveMultibandGEDAIDenoiser`
            instead of the single-band :class:`~mne_rt.tools.GEDAIDenoiser`.
            This uses pyGEDAI's actual Haar reconstruction kernels with an
            explicit causal delay: it decomposes the signal into aligned
            frequency bands (layout from pyGEDAI's ``AdaptiveMultibandGedai``),
            denoises each band with its own GED against the (leadfield or
            broadband) reference covariance, and adapts each band's
            covariance over a finite trailing epoch sized by the band's
            characteristic period. It can be called every chunk, but output
            is delayed by ``self.gedai.latency`` seconds and begins with
            calibration history. ``band`` is ignored in this mode. It is
            calibrated on the unfiltered baseline, which was checked against
            session filters down to 4-30 Hz; a narrower ``bandpass_freq``
            gives a warning.

            .. important::
               Multiband mode requires the optional ``gedai`` package
               (``pip install "mne-rt[gedai]"``), which is licensed under the
               PolyForm Noncommercial License 1.0.0 (not BSD-3-Clause like
               mne-rt) and covers a patent-pending algorithm with no commercial
               patent grant. See the project README's "License" section.
        wavelet_level : int | "auto", default "auto"
            Number of wavelet bands minus one, used only when
            ``multiband`` is ``"causal"``/``True``. See
            :class:`~mne_rt.tools.AdaptiveMultibandGEDAIDenoiser`.
        cycles_per_wavelet : int | None, default None
            Defaults to six cycles for causal Haar covariance epochs.
            Causal epochs use each band's lower frequency.
        gedai_n_jobs : int, default 1
            Number of threads used to denoise bands in parallel, used only
            when ``multiband`` is not ``False``.
        causal_wavelet_low_cutoff : float, default 0.5
            Low cutoff (Hz) used by causal Haar GEDAI. Sub-cutoff wavelet
            bands are excluded and no residual from them is added back.
        causal_prefilter_mode : {"reference", "lowcut", "none"}, default "reference"
            Standalone Haar prefilter cascade for causal multiband mode.
            ``"lowcut"`` keeps only the low-cut highpass; ``"none"`` leaves
            low-frequency removal to wavelet-band exclusion. Both reduce
            delay but change calibration and output from reference mode.
        causal_broadband_pass : bool, default True
            Whether causal GEDAI includes the broadband pre-cleaning stage.
            Set to ``False`` for wavelet-only GEDAI. Wavelet SENSAI is fitted
            afresh to the selected pipeline; do not toggle this after fitting.
        verbose : bool | str | None, default None
            Override the instance-level verbosity for this call.

        Raises
        ------
        RuntimeError
            If :meth:`record_baseline` has not been called yet.

        See Also
        --------
        mne_rt.tools.GEDAIDenoiser : The underlying single-band GED denoiser class.
        mne_rt.tools.AdaptiveMultibandGEDAIDenoiser : The underlying causal
            adaptive multiband GED denoiser class.
        RTStream.compute_inv_operator : Computes the forward solution
            required for leadfield mode.

        References
        ----------
        Ros, T., Férat, V., Huang, Y., et al. (2025). Return of the GEDAI:
        Unsupervised EEG Denoising based on Leadfield Filtering. *bioRxiv*.
        https://doi.org/10.1101/2025.10.04.680449

        Examples
        --------
        Leadfield mode (recommended — requires forward solution):

        >>> nf.record_baseline(baseline_duration=120)
        >>> nf.compute_inv_operator()          # builds the forward model
        >>> nf.fit_gedai(use_leadfield=True)
        >>> nf.record_main(duration=600)  # with nf = RTStream(..., artifact_correction="gedai")

        Band-filter mode (no MRI required):

        >>> nf.record_baseline(baseline_duration=120)
        >>> nf.fit_gedai(band=(8, 13), use_leadfield=False)
        >>> nf.record_main(duration=600)  # with nf = RTStream(..., artifact_correction="gedai")

        Adaptive multiband mode (streaming Haar reconstruction with fixed delay):

        >>> nf.record_baseline(baseline_duration=120)
        >>> nf.compute_inv_operator()
        >>> nf.fit_gedai(use_leadfield=True, multiband="causal")
        >>> nf.record_main(duration=600)  # with nf = RTStream(..., artifact_correction="gedai")

        """
        if not hasattr(self, "raw_baseline") or self.raw_baseline is None:
            raise RuntimeError("Run record_baseline() before calling fit_gedai().")
        if not isinstance(multiband, bool) and multiband != "causal":
            raise ValueError("multiband must be False, True, or 'causal'")
        if multiband and self.data_type == "meg":
            # SENSAI's MEG objective differs: refuse rather than return an
            # EEG-calibrated result for MEG.
            raise ValueError(
                "multiband GEDAI is calibrated for EEG only; use the single-band "
                "fit_gedai(multiband=False) for MEG data."
            )
        if cycles_per_wavelet is None:
            cycles_per_wavelet = 6

        n_channels = len(self._acquired_ch_names())

        if use_leadfield:
            # Built on demand: without this, GEDAI would fall back to another algorithm
            # with only a log line.
            self._ensure_head_model("GEDAI leadfield mode")
        have_leadfield = use_leadfield and getattr(self, "fwd", None) is not None
        if use_leadfield and not have_leadfield:
            logger.warning(
                "use_leadfield=True but no forward solution found. "
                "Falling back to band-filter mode. "
                "Call compute_inv_operator() first to enable leadfield mode."
            )
        L = None
        if have_leadfield:
            # The rows of the channels GEDAI is fitted on and will clean, which
            # are `picks`, not necessarily every channel of the forward model.
            L = self.fwd["sol"]["data"]  # (n_ch, n_sources)
            fwd_names = self.fwd["sol"].get("row_names")
            if fwd_names is not None:
                fwd_names = list(fwd_names)
                L = L[[fwd_names.index(ch) for ch in self._acquired_ch_names()]]

        if multiband:
            self.gedai = AdaptiveMultibandGEDAIDenoiser(
                n_channels=n_channels,
                sfreq=float(self.raw_baseline.info["sfreq"]),
                wavelet_level=wavelet_level,
                cycles_per_wavelet=cycles_per_wavelet,
                shrinkage=shrinkage,
                n_jobs=gedai_n_jobs,
                wavelet_low_cutoff=causal_wavelet_low_cutoff,
                prefilter_mode=causal_prefilter_mode,
                broadband_pass=causal_broadband_pass,
            )
            # Unfiltered, as pyGEDAI expects: its prefilters do what a broad session
            # filter does (same result at 1-40, 1-30 and 4-30 Hz on simulated blinks).
            bp = self.bandpass_freq
            if bp is not None and ((bp[0] or 0) > 4.0 or (bp[1] or np.inf) < 30.0):
                warn(
                    f"Multiband GEDAI is calibrated on the unfiltered baseline, which was "
                    f"checked against session filters down to 4-30 Hz, not against "
                    f"bandpass_freq={tuple(bp)}. Its cleaning may not match the "
                    "filtered windows; widen the filter or use multiband=False.",
                    RuntimeWarning,
                    stacklevel=3,
                )
            self.gedai.fit(data=self._baseline_data(), leadfield=L)
            logger.info(
                "GEDAI fitted in delayed Haar multiband mode (%d bands, %s, %.3f s output delay).",
                self.gedai.n_bands,
                "leadfield" if have_leadfield else "band-filter",
                self.gedai.latency,
            )
            return

        self.gedai = GEDAIDenoiser(n_channels=n_channels, shrinkage=shrinkage)
        if have_leadfield:
            self.gedai.fit_from_leadfield(data=self._filtered_baseline(), leadfield=L)
            logger.info("GEDAI fitted in leadfield mode (Ros et al., 2025).")
        else:
            self.gedai.fit_from_raw(
                data=self._filtered_baseline(),
                sfreq=float(self.raw_baseline.info["sfreq"]),
                band=band,
            )
            logger.info("GEDAI fitted in band-filter mode.")

    @verbose
    def find_bad_channels(
        self,
        winsize: float = 1.0,
        detector_params: Optional[dict] = None,
        verbose: Union[bool, str, None] = None,
    ) -> list[str]:
        """Find bad channels on the baseline and leave them out from here on.

        Runs :class:`~mne_rt.tools.BadChannelDetector` over the baseline, cut
        into ``winsize`` windows and filtered as the session's windows will be,
        and marks the channels it finds bad in the stream's info. Every read of
        the stream excludes bad channels, so they are left out of everything
        fitted afterwards and of :meth:`record_main`'s windows.

        Call it right after :meth:`record_baseline`: anything already fitted on
        the channels (:meth:`fit_asr`, :meth:`fit_gedai`, :meth:`fit_maxwell`,
        ORICA, a decoder, the head model) would no longer match them, so it
        refuses then.

        Parameters
        ----------
        winsize : float, default 1.0
            Length of the windows the detector scores, in seconds.
        detector_params : dict | None
            Parameters of :class:`~mne_rt.tools.BadChannelDetector`. Unless
            given, ``history_windows`` covers the whole baseline, so a channel
            counts as bad when it is bad in at least half of it
            (``min_bad_frac``).
        verbose : bool | str | None, default None
            Override the instance-level verbosity for this call.

        Returns
        -------
        bads : list of str
            The channels newly marked bad.

        Notes
        -----
        The detector's correlation criterion needs channel positions (a
        montage); without them only the flat, variance and high-frequency noise
        criteria apply.

        Without a band-pass (``bandpass_freq=None``) it warns first: slow
        drifts and line noise stay in the windows the detector scores, so a
        channel can look bad for its drift rather than for being bad.

        Examples
        --------
        After the baseline, before the session, on a stream made with
        ``bandpass_freq=(1.0, 40.0)``::

            nf.record_baseline(baseline_duration=60)
            bads = nf.find_bad_channels()
            nf.rec_info["bads"]  # now includes them

        .. versionadded:: 1.4.0
        """
        from mne_rt.tools import BadChannelDetector

        if getattr(self, "raw_baseline", None) is None:
            raise RuntimeError(
                "find_bad_channels() looks at the baseline: call record_baseline() first."
            )
        fitted = [
            what
            for attr, what in (
                ("asr", "fit_asr()"),
                ("gedai", "fit_gedai()"),
                ("maxwell_filter", "fit_maxwell()"),
                ("orica", "run_orica()"),
                ("decoder", "set_decoder()"),
                ("inv", "the head model"),
                ("fwd", "the head model"),
                ("src", "the head model"),
            )
            if getattr(self, attr, None) is not None
        ]
        fitted = list(dict.fromkeys(fitted))
        if fitted:
            raise RuntimeError(
                f"find_bad_channels() would change the channels that {', '.join(fitted)} "
                "used: call it right after record_baseline(), before them."
            )
        windows = self._baseline_windows(winsize)
        if len(windows) < 2:
            raise ValueError(
                f"The baseline holds {len(windows)} window(s) of {winsize} s; "
                "find_bad_channels() needs at least 2."
            )
        if self.bandpass_freq is None:
            warn(
                "find_bad_channels() is running without a band-pass "
                "(bandpass_freq=None), so slow drifts and line noise stay in "
                "the windows it scores and can make a channel look bad. Set "
                "bandpass_freq, for example (1.0, 40.0), to score filtered "
                "windows instead.",
                RuntimeWarning,
                stacklevel=3,
            )
        params = {"history_windows": len(windows), **(detector_params or {})}
        detector = BadChannelDetector(
            mne.pick_info(self.rec_info, self._analysed_picks()), **params
        )
        for window in windows:
            detector.update(window)
        new = [ch for ch in detector.get_bad_channels() if ch not in self.rec_info["bads"]]
        if new:
            self.rec_info["bads"] = list(self.rec_info["bads"]) + new
            self.raw_baseline.info["bads"] = list(self.raw_baseline.info["bads"]) + [
                ch for ch in new if ch not in self.raw_baseline.info["bads"]
            ]
            logger.info("Marked %s bad; they are left out from here on.", new)
        else:
            logger.info("No bad channel found on the baseline.")
        return new

    @verbose
    def fit_cwl(
        self,
        reference_picks,
        *,
        window_duration: float = 4.0,
        overlap: float = 0.5,
        ridge: float = 1e-6,
        delay_seconds: float = 0.0,
    ):
        """Fit carbon-wire-loop reference correction from the recorded baseline.

        Parameters
        ----------
        reference_picks : sequence of str | int
            Channel names or zero-based positions for the explicit CWL/reference
            channels. EEG picks are resolved against the baseline and kept apart
            from the channels that are corrected.
        window_duration : float, default 4.0
            Ridge-regression window length in seconds.
        overlap : float, default 0.5
            Overlap fraction between adjacent fitting windows.
        ridge : float, default 1e-6
            Relative ridge added to the reference covariance.
        delay_seconds : float, default 0.0
            Physical delay applied to the reference channels.

        Returns
        -------
        cwl : CWLReferenceDenoiser
            The fitted denoiser stored on ``self.cwl``.

        Raises
        ------
        RuntimeError
            If no baseline exists or the artifact configuration is not CWL.
        ValueError
            If no reference picks, unknown picks, bad parameters, or a
            degenerate reference matrix is found.
        """
        if getattr(self, "raw_baseline", None) is None:
            raise RuntimeError("Run record_baseline() before calling fit_cwl().")
        if self.artifact_correction != "cwl":
            raise RuntimeError(
                'Create this RTStream with artifact_correction="cwl" before fit_cwl().'
            )
        if reference_picks is None:
            raise ValueError(
                "reference_picks must be a non-empty sequence of channel names or indices."
            )
        try:
            picks = list(reference_picks)
        except TypeError:
            raise ValueError(
                "reference_picks must be a non-empty sequence of channel names or indices."
            )
        if not picks:
            raise ValueError("reference_picks must contain at least one channel.")

        ch_names = list(self.raw_baseline.ch_names)
        resolved = []
        for pick in picks:
            if isinstance(pick, (int, np.integer)):
                if not 0 <= int(pick) < len(ch_names):
                    raise ValueError(f"Reference pick index {pick} does not exist in the baseline.")
                idx = int(pick)
            elif isinstance(pick, str):
                if pick not in ch_names:
                    raise ValueError(f"Reference channel {pick!r} does not exist in the baseline.")
                idx = ch_names.index(pick)
            else:
                raise ValueError(f"Reference pick must be a channel name or index, got {pick!r}.")
            if idx in resolved:
                raise ValueError(f"Reference pick {pick!r} repeats an already selected channel.")
            resolved.append(idx)

        acquired_names = self._acquired_ch_names(use_picks=False)
        if any(ch_names[i] not in acquired_names for i in resolved):
            raise ValueError("A reference channel is marked bad and is not acquired.")
        eeg_names = [name for name in acquired_names if name not in [ch_names[i] for i in resolved]]
        reference_names = [ch_names[i] for i in resolved]
        if not eeg_names:
            raise ValueError("reference_picks cannot select every baseline/acquired channel.")

        baseline = self._filtered_baseline()
        baseline_names = self.raw_baseline.copy().pick("data", exclude="bads").ch_names
        eeg = baseline[[baseline_names.index(name) for name in eeg_names]]
        reference = baseline[[baseline_names.index(name) for name in reference_names]]
        from mne_rt.tools.cwl import CWLReferenceDenoiser

        cwl = CWLReferenceDenoiser(
            window_duration=window_duration,
            overlap=overlap,
            ridge=ridge,
            delay_seconds=delay_seconds,
        )
        cwl.reference_picks = resolved
        cwl.fit(eeg, reference, sfreq=float(self.raw_baseline.info["sfreq"]))
        self.cwl = cwl
        self._cwl_eeg_picks = [acquired_names.index(name) for name in eeg_names]
        self._cwl_reference_picks = [acquired_names.index(name) for name in reference_names]
        return cwl

    def fit_asr(
        self,
        cutoff: float = 20.0,
        window_len: float = 1.0,
        max_dropout_fraction: float = 0.1,
        verbose: Union[bool, str, None] = None,
    ) -> None:
        """Fit an :class:`~mne_rt.tools.ASRDenoiser` from the recorded baseline.

        Must be called after :meth:`record_baseline` and before
        :meth:`record_main` when ``artifact_correction="asr"``.

        Parameters
        ----------
        cutoff : float, default 20.0
            Threshold in robust standard deviations of the baseline's window
            RMS per component (see :class:`~mne_rt.tools.ASRDenoiser`).
            Lower values remove more, but below about 10 clean windows are
            changed too.
        window_len : float, default 1.0
            Calibration window length in seconds.  Shorter windows give more
            estimates but with higher variance.  Recommend 0.5–1.0 s.
        max_dropout_fraction : float, default 0.1
            Fraction of calibration windows with the highest total power
            to discard before estimating clean statistics.  ``0.1`` keeps
            the 90 % cleanest windows.
        verbose : bool | str | None, default None
            Override the instance-level verbosity for this call.

        Raises
        ------
        RuntimeError
            If :meth:`record_baseline` has not been called yet.

        See Also
        --------
        mne_rt.tools.ASRDenoiser : The underlying ASR implementation.
        RTStream.record_baseline : Records and stores the baseline segment.

        References
        ----------
        Mullen, T. R., et al. (2015). Real-Time Neuroimaging and Cognitive
        Monitoring Using Wearable Dry EEG. *IEEE Trans. Biomed. Eng.*,
        62(11), 2553–2567.

        Examples
        --------
        >>> nf.record_baseline(baseline_duration=120)
        >>> nf.fit_asr(cutoff=20.0)
        >>> nf.record_main(duration=600)  # with nf = RTStream(..., artifact_correction="asr")
        """
        if not hasattr(self, "raw_baseline") or self.raw_baseline is None:
            raise RuntimeError("Run record_baseline() before calling fit_asr().")

        sfreq = float(self.raw_baseline.info["sfreq"])
        baseline = self._filtered_baseline()
        if self.bandpass_freq is None or self.bandpass_freq[0] is None:
            logger.warning(
                "ASR expects high-pass filtered data: without bandpass_freq, slow "
                "drifts count as artifacts."
            )
        self.asr = ASRDenoiser(
            cutoff=cutoff,
            max_dropout_fraction=max_dropout_fraction,
        )
        self.asr.fit(baseline, sfreq=sfreq, window_len=window_len)
        logger.info("ASR fitted (cutoff=%.1f) from baseline.", cutoff)

    @verbose
    def fit_maxwell(
        self,
        int_order: int = 8,
        ext_order: int = 3,
        origin: Union[str, tuple] = "auto",
        st_duration: Optional[float] = None,
        st_correlation: float = 0.98,
        st_update_interval: int = 1,
        calibration: Optional[str] = None,
        cross_talk: Optional[str] = None,
        coord_frame: str = "head",
        regularize: Optional[str] = "in",
        mag_scale: float = 100.0,
        empty_room_raw: Optional[Any] = None,
        verbose: Union[bool, str, None] = None,
    ) -> None:
        """Prepare real-time Maxwell filtering (SSS / tSSS) for MEG data.

        Computes the Signal Space Separation (SSS) projection operator once
        from sensor geometry.  No baseline recording is required — the SSS
        basis is entirely geometric.  Call this method at any point before
        :meth:`record_main` when ``artifact_correction="maxwell"``.

        Parameters
        ----------
        int_order : int, default 8
            Internal spherical-harmonic expansion order.
            ``8`` → 80 internal moments (MNE default, adequate for all
            standard MEG systems).
        ext_order : int, default 3
            External expansion order (``3`` → 16 external moments).
        origin : array-like of shape (3,) | "auto", default "auto"
            SSS expansion origin in metres (head frame).  ``"auto"`` places
            it at the geometric centre of the sensor array.
        st_duration : float | None, default None
            Temporal SSS (tSSS) buffer duration in seconds.

            * ``None`` — spatial SSS only.  The pre-computed projector is
              applied per chunk via a single matrix multiply.
            * ``float`` — tSSS mode.  A rolling buffer of ``st_duration``
              seconds feeds MNE's full tSSS every ``st_update_interval``
              chunks for temporal interference suppression.  The spatial SSS
              projector is always applied first (zero-latency stage 1).

            Typical values: 10 s for persistent shielding leakage, 1–4 s
            for moving subjects.
        st_correlation : float, default 0.98
            Minimum inside-outside correlation for tSSS suppression.
        st_update_interval : int, default 1
            Apply tSSS every *N* chunks.  Increase to reduce CPU load
            when ``winsize`` is small.
        calibration : str | None, default None
            Path to the fine-calibration ``.dat`` file.  Strongly
            recommended for Elekta/MEGIN systems — it corrects sensor
            position and orientation errors.
        cross_talk : str | None, default None
            Path to the cross-talk ``.fif`` file.  Compensates for flux
            leakage between adjacent sensors.
        coord_frame : {"head", "meg"}, default "head"
            Coordinate frame for the spherical-harmonic expansion.
        regularize : {"in", None}, default "in"
            Internal-moment regularisation passed to MNE.  ``"in"``
            (Tikhonov) is recommended for most datasets.
        mag_scale : float, default 100.0
            Magnetometer/gradiometer balance factor in the SSS decomposition.
        empty_room_raw : mne.io.Raw | None, default None
            Empty-room recording (shielded room, no subject).  When
            provided, the SSS operator is extracted via **system
            identification** so that noise-informed regularisation from the
            empty room is incorporated into the cached matrix.  This
            improves suppression of spatially correlated sensor noise and
            is equivalent to passing ``noise_cov`` to
            :func:`~mne.preprocessing.maxwell_filter`.

            When ``None``, geometric regularisation only is used via
            :func:`~mne.preprocessing.compute_maxwell_basis` (faster,
            adequate when shielding is good).
        verbose : bool | str | None, default None
            Override instance-level verbosity.

        Raises
        ------
        RuntimeError
            If no LSL stream has been connected yet (``connect_to_lsl()``
            must be called first so that ``self.rec_info`` is populated).
        ValueError
            If this instance was initialised with ``data_type="eeg"``
            (Maxwell filtering is MEG-only).

        Notes
        -----
        See :class:`~mne_rt.tools.RTMaxwellFilter` for the underlying filter
        class and :meth:`fit_asr` for the EEG alternative (ASR).

        Unlike :meth:`fit_asr` and :meth:`fit_gedai`, **no baseline
        recording is needed**.  The SSS operator depends only on sensor
        positions, not on brain signal statistics.  Simply call::

            nf.connect_to_lsl()
            nf.fit_maxwell()          # operator ready in seconds
            nf.record_main(duration=600)  # with nf = RTStream(..., artifact_correction="maxwell")

        If a fine-calibration file is available, passing it via
        ``calibration`` typically reduces the RMS noise floor by 10–20 %
        compared to the uncalibrated SSS.

        References
        ----------
        Taulu, S., Kajola, M., & Simola, J. (2004). Suppression of
        interference and artifacts by the Signal Space Separation Method.
        *Brain Topogr.*, 16(4), 269–275.

        Taulu, S., & Simola, J. (2006). Spatiotemporal signal space
        separation method for rejecting nearby interference in MEG
        measurements. *Phys. Med. Biol.*, 51(7), 1759–1768.

        Examples
        --------
        SSS-only (fastest, no latency):

        >>> nf.connect_to_lsl()
        >>> nf.fit_maxwell()
        >>> nf.record_main(duration=600)  # with nf = RTStream(..., artifact_correction="maxwell")

        tSSS with fine calibration and empty room:

        >>> import mne
        >>> er_raw = mne.io.read_raw_fif("empty_room.fif", preload=True)
        >>> nf.connect_to_lsl()
        >>> nf.fit_maxwell(
        ...     st_duration=10.0,
        ...     calibration="sss_cal.dat",
        ...     cross_talk="ct_sparse.fif",
        ...     empty_room_raw=er_raw,
        ... )
        >>> nf.record_main(duration=600)  # with nf = RTStream(..., artifact_correction="maxwell")
        """
        if not hasattr(self, "rec_info") or self.rec_info is None:
            raise RuntimeError(
                "connect_to_lsl() or connect_to_array() must be called before "
                "fit_maxwell() so that sensor info is available."
            )

        self.maxwell_filter = RTMaxwellFilter(
            int_order=int_order,
            ext_order=ext_order,
            origin=origin,
            st_duration=st_duration,
            st_correlation=st_correlation,
            st_update_interval=st_update_interval,
            calibration=calibration,
            cross_talk=cross_talk,
            coord_frame=coord_frame,
            regularize=regularize,
            mag_scale=mag_scale,
        )
        self.maxwell_filter.fit(self.rec_info, empty_room_raw=empty_room_raw)
        logger.info(
            "Maxwell filter ready: mode=%s, n_internal=%d.",
            self.maxwell_filter.mode,
            self.maxwell_filter.n_use_in,
        )

    def compute_inv_operator(
        self,
        loose: float = 0.2,
        depth: float = 0.8,
        noise_cov_method: str = "ad_hoc",
        reg: float = 0.1,
        *,
        src_type: Optional[str] = None,
        volume_labels: Optional[list] = None,
        data_cov: Optional[Any] = None,
        data_cov_method: str = "empirical",
        make_inverse: bool = True,
    ) -> None:
        """Compute and save the inverse operator for source localisation.

        Wraps MNE's forward-solution and inverse-operator pipeline.
        Results are saved to ``<subjects_dir>/<subject_id>/inv/``.

        Parameters
        ----------
        loose : float, default 0.2
            Orientation constraint for cortical source dipoles.
            ``0`` = fixed (normal to surface), ``1`` = fully free,
            ``0.2`` = loose (recommended — allows slight tangential
            component while favouring surface-normal currents).
        depth : float | None, default 0.8
            Depth-weighting exponent to compensate for the MNE bias
            towards superficial sources.  ``None`` disables depth
            weighting; ``0.8`` is the MNE default.  Higher values
            suppress surface bias more aggressively.
        noise_cov_method : str, default "ad_hoc"
            How to estimate the noise covariance used by the inverse
            operator.

            * ``"ad_hoc"`` *(default)* — :func:`mne.make_ad_hoc_cov`
              creates a diagonal covariance from standard sensor-noise
              floors (1 µV for EEG, 20 fT for MEG grads, 200 fT/cm for
              MEG mags).  Recommended when no dedicated noise recording
              is available: the resting-state baseline contains brain
              signal, not pure noise, so fitting an empirical covariance
              on it conflates signal and noise.
            * ``"empirical"`` — sample covariance from the baseline raw.
            * ``"shrunk"`` — Ledoit-Wolf shrinkage; more stable when
              n_channels ≈ n_samples.
            * ``"diagonal_fixed"`` — diagonal regularisation.
        reg : float, default 0.1
            Per-channel-type regularisation added to the noise covariance
            diagonal via :func:`mne.cov.regularize`.  Applied only when
            ``noise_cov_method != "ad_hoc"``.  Set to ``0`` to skip.
            Helps numerical stability when the baseline recording is short
            relative to the number of channels.
        src_type : {"surface", "volume"} | None, default None
            Overrides the session's ``source_space`` for this call.
        volume_labels : list of str | None, default None
            Restrict a volumetric source space to these atlas labels.
            Strongly recommended: a whole-brain 5 mm grid is ~14 600 source
            points, while a typical ROI set totals a few hundred — the
            difference between a real-time-capable pipeline and one that is
            not.
        data_cov : instance of Covariance | None, default None
            Data covariance for beamforming.  ``None`` estimates it from the
            baseline recording.  This is a *separate* quantity from
            ``noise_cov``: :func:`mne.beamformer.make_lcmv` adapts its spatial
            filter to the data covariance, and passing a noise covariance in
            its place yields a filter that is not adaptive at all.
        data_cov_method : str, default "empirical"
            Estimator for the data covariance when it is computed here.
        make_inverse : bool, default True
            Build a minimum-norm inverse operator.  Set ``False`` for a
            beamformer-only session.

        Raises
        ------
        RuntimeError
            If :meth:`record_baseline` has not been called yet.

        See Also
        --------
        mne.make_inverse_operator : Underlying MNE function.
        mne.compute_raw_covariance : Noise covariance estimation.
        """
        self._ensure_dirs()
        src_type = src_type if src_type is not None else self.source_space
        self.inv, self.fwd, self.noise_cov, self.src, _raw_fwd = _compute_inv_operator(
            self.raw_baseline,
            subject_fs_id=self.subject_fs_id,
            subjects_fs_dir=self.subjects_fs_dir,
            data_type=self.data_type,
            loose=loose,
            depth=depth,
            noise_cov_method=noise_cov_method,
            reg=reg,
            src_type=src_type,
            vol_pos=self.source_pos,
            vol_atlas=self.source_atlas if src_type == "volume" else "aparc+aseg",
            volume_labels=volume_labels,
            make_inverse=make_inverse,
        )

        # Data covariance — what a beamformer actually adapts to.  Estimated on
        # the same Raw the forward model was built from, so the projectors match.
        if data_cov is not None:
            self.data_cov = data_cov
        else:
            # On `_raw_fwd`, like the forward and noise covariance, so make_lcmv gets
            # matching channels and projection.
            self.data_cov = compute_raw_covariance(_raw_fwd, method=data_cov_method, verbose=False)

        # The cached SourceModels were built from the previous baseline's forward
        # model and covariances; a new baseline invalidates them.
        if getattr(self, "_source_models", None):
            logger.info(
                "New baseline: discarding %d cached source model(s).", len(self._source_models)
            )
        self._source_models = {}
        # The ROI kernels were derived from those models, so they go too.
        self._roi_kernels = {}

        inv_dir = self.subject_dir / "inv"
        _stem = f"sub-{self.subject_id}_ses-{self.session}_task-baseline"
        if self.inv is not None:
            write_inverse_operator(
                fname=inv_dir / f"{_stem}_inv.fif",
                inv=self.inv,
                overwrite=True,
            )
        write_cov(
            # must end in _cov.fif to satisfy MNE's naming check
            fname=inv_dir / f"{_stem}_desc-data_cov.fif",
            cov=self.data_cov,
            overwrite=True,
        )
        # The source space is needed to map atlas labels onto source estimates
        # and cannot be recovered from a beamformer, so persist it too.
        write_source_spaces(
            fname=inv_dir / f"{_stem}_src.fif",
            src=self.src,
            overwrite=True,
        )
        write_forward_solution(
            fname=inv_dir / f"{_stem}_fwd.fif",
            fwd=self.fwd,
            overwrite=True,
        )
        write_cov(
            fname=inv_dir / f"{_stem}_cov.fif",
            cov=self.noise_cov,
            overwrite=True,
        )

    # LSL stream viewer

    def open_stream_viewer(self, bufsize: float = 0.2) -> None:
        """Open the mne-lsl StreamViewer for raw M/EEG monitoring.

        Parameters
        ----------
        bufsize : float, default 0.2
            The size of the viewer's stream buffer in seconds, passed to
            mne-lsl's ``StreamViewer.start``.

        Raises
        ------
        RuntimeError
            If the session was connected via :meth:`connect_to_array` — the
            StreamViewer connects over real LSL, which an array-backed
            session never publishes to.
        """
        if isinstance(self.stream, ArrayStream):
            raise RuntimeError(
                "open_stream_viewer() requires a live/mock LSL stream "
                "(connect_to_lsl); it is not available for sessions "
                "connected via connect_to_array()."
            )

        import subprocess
        import sys

        # StreamViewer.start() blocks in app.exec_(): in its own process, so
        # acquisition still starts.
        code = (
            "from mne_lsl.stream_viewer import StreamViewer; "
            f"StreamViewer(stream_name={self.stream.name!r}).start({bufsize})"
        )
        subprocess.Popen([sys.executable, "-c", code])
        time.sleep(0.5)  # give the viewer process time to connect to the stream

    # Data I/O

    def _session_windows(self, *, with_t0: bool = False):
        """The per-window table: onsets, durations, and the marker columns.

        The counterpart of :meth:`_session_meta`, and shared for the same
        reason: :meth:`save` writes this into the JSON and the TSV, and
        :meth:`create_report` renders the column dictionary from it.  Building
        it twice is how the two come to describe different tables.

        Kept out of ``data``: everything there is treated as a modality — by
        ``meta["modalities"]``, ``meta["n_windows"]``, the TSV columns and
        ``TransferProtocol`` alike.
        """
        nf_data = getattr(self, "nf_data", {}) or {}
        # Only rows already in `data`: the daemon acquisition thread may still append.
        n_rows = max((len(v) for v in nf_data.values()), default=0)

        def _take(name):
            return list(getattr(self, name, []) or [])[:n_rows]

        onsets = _take("window_onsets")
        finite = [t for t in onsets if np.isfinite(t)]
        t0 = float(finite[0]) if finite else None
        windows: dict = {}
        if t0 is not None:
            windows = {
                # Session-relative, so the first window is exactly 0.0.
                # `None` where the stream had not timestamped the window yet.
                "onset": [None if not np.isfinite(t) else float(t - t0) for t in onsets],
                "duration": [float(d) for d in _take("window_durations")],
                # Absolute, for alignment against a stimulus log without
                # having to reapply the offset.
                "onset_lsl": [None if not np.isfinite(t) else float(t) for t in onsets],
            }
        # Even with every onset unknown the gate ran: this says why the subject got
        # nothing.
        conditions = _take("window_conditions")
        if conditions:
            windows["condition"] = conditions
            windows["n_markers"] = [int(v) for v in _take("window_marker_counts")]
            windows["gated"] = [int(v) for v in _take("window_gated")]
        paused = _take("window_paused")
        if paused:
            windows["paused"] = [int(v) for v in paused]
        rejected = _take("window_rejected")
        if rejected:
            windows["rejected"] = [int(v) for v in rejected]
        artifact = _take("window_artifact")
        if artifact:
            windows["artifact"] = [int(v) for v in artifact]
        return (windows, t0) if with_t0 else windows

    def _session_meta(self, *, start_iso: Optional[str] = None) -> dict:
        """Describe the session that just ran.

        The single source of truth for the ``meta`` block: :meth:`save` writes it
        into the JSON and :meth:`create_report` renders it into the HTML.  They
        used to be written independently, which is how a report can end up
        claiming something the saved record contradicts.

        Every field is read defensively, so this is also callable after a
        baseline-only session, where most of them do not exist yet.
        """
        nf_data = getattr(self, "nf_data", {}) or {}
        if start_iso is None and hasattr(self, "_session_start_time"):
            start_iso = self._session_start_time.isoformat()
        return {
            "subject_id": self.subject_id,
            "session": self.session,
            "data_type": self.data_type,
            "modalities": list(nf_data.keys()),
            # Instance name -> base modality, so a reader can group the
            # bands of one measure without knowing the separator.
            "modality_bases": {s.name: s.base for s in getattr(self, "_mod_specs", []) or []},
            "sfreq_hz": float(getattr(self, "_sfreq", 0)),
            "winsize_s": float(getattr(self, "winsize", 0)),
            "duration_s": float(getattr(self, "duration", 0)),
            "n_windows": {m: len(v) for m, v in nf_data.items()},
            "artifact_correction": str(self.artifact_correction),
            "artifact_rate": getattr(self, "artifact_rate", None),
            # None when not tracked, so a reader can tell "none" from "not checked".
            "bad_window_rate": getattr(self, "bad_window_rate", None),
            "bad_channels_found": getattr(self, "bad_channels_found", None),
            "hop_s": float(getattr(self, "winsize", 0)) / 2.0,
            # The stream's filters, and whether the baseline went through them, so
            # a reader can compare the two (SessionReplay does).
            "bandpass_hz": (
                [float(f) if f is not None else None for f in self.bandpass_freq]
                if getattr(self, "bandpass_freq", None) is not None
                else None
            ),
            "notch_hz": self._notch_freqs() if hasattr(self, "notch_freq") else [],
            "baseline_id": _baseline_id(getattr(self, "raw_baseline", None)),
            # Where the values went: none means no participant display got them.
            "feedback_outputs": getattr(self, "feedback_outputs", None),
            "baseline_filtered": (
                getattr(self, "raw_baseline", None) is not None
                and getattr(self, "_prefiltered_baseline", None) is self.raw_baseline
            ),
            "zscore_normalize": bool(getattr(self, "_zscore_normalize", False)),
            # Each feature on the baseline, for RunComparison; or why there is none.
            "baseline_reference": getattr(self, "_baseline_ref", None),
            "baseline_reference_note": getattr(self, "_baseline_ref_note", None),
            # Unconditional: when every window is dropped this is the
            # only durable record of why the session came out empty.
            "n_short_windows": int(getattr(self, "n_short_windows", 0)),
            # As for n_short_windows: when the gate never opened, the only record of why.
            "gate_conditions": getattr(self, "gate_conditions", None),
            "n_gated_windows": int(getattr(self, "n_gated_windows", 0)),
            "marker_id": dict(getattr(self, "marker_id", {}) or {}),
            "start_time": start_iso,
            "end_time": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }

    def save(
        self,
        nf_data: bool = True,
        acq_delay: bool = True,
        artifact_delay: bool = True,
        method_delay: bool = True,
        raw_data: bool = False,
        bids_tsv: bool = False,
        format: Literal["json"] = "json",
        delay_include_trace: bool = False,
        disconnect: bool = True,
    ) -> dict[str, Path]:
        """Save session outputs and, by default, disconnect the LSL stream.

        All output files share the stem set at the start of
        :meth:`record_main` — see Notes for its shape. Two sessions saved
        without a ``run`` index **do** overwrite each other; pass ``run=`` to
        :meth:`record_main`, as :meth:`run_blocks` does.

        Parameters
        ----------
        nf_data : bool, default True
            Save feature time-series as
            ``beh/<stem>_beh.json``.  The JSON contains a
            ``"meta"`` block (subject, modalities, sfreq, duration, artifact
            correction, artifact rate, SNR, start/end timestamps) and a
            ``"data"`` block with per-modality value lists.  When
            ``track`` of :meth:`record_main` included ``"snr"``, the
            per-window SNR series is included in ``"data"`` under the key
            ``"snr_db"``.  For each modality with a protocol, ``"data"`` also
            holds ``"reward_<modality>"`` (the reward magnitude per window),
            ``"rewarded_<modality>"`` (1 when the window was rewarded) and
            ``"threshold_<modality>"`` (the threshold it was judged against).
        acq_delay : bool, default True
            Include acquisition-loop timing in the delays file (only
            written when ``estimate_delays=True`` was set in
            :meth:`record_main`).
        artifact_delay : bool, default True
            Include artifact-correction timing in the delays file.
        method_delay : bool, default True
            Include per-modality feature-extraction timing in the delays
            file.
        raw_data : bool, default False
            Save the pre-correction M/EEG acquired during the main
            session as ``eeg/<stem>_eeg.fif``.
        bids_tsv : bool, default False
            Additionally write a BIDS-compliant tab-separated values file
            ``beh/<stem>_beh.tsv`` alongside the JSON.
            Columns are: one per modality, the ``reward_``, ``rewarded_`` and
            ``threshold_`` columns of each modality with a protocol, and
            ``snr_db`` when available.  Each row is one
            analysis window.  This file passes a BIDS validator and can be
            loaded directly by EEGLAB, Fieldtrip, or any TSV reader.
        format : str, default "json"
            Serialisation format for NF data and delays.  Currently only
            ``"json"`` is supported.
        delay_include_trace : bool, default False
            Embed the full per-window delay trace (ms) in the delays JSON
            alongside the summary statistics.  Can be large for long sessions.
        disconnect : bool, default True
            Disconnect the stream once saved. ``False`` keeps it open for
            another :meth:`record_main` call; see Notes.

        Returns
        -------
        saved : dict[str, Path]
            Maps output type (``"nf_data"``, ``"nf_tsv"``, ``"delays"``,
            ``"raw"``) to the saved file path.  Only keys for files actually
            written are included.

        Raises
        ------
        ValueError
            If ``format`` is not ``"json"``. Nothing is written and the stream
            stays connected.

        Notes
        -----
        Output filenames are built from the BIDS stem
        ``sub-<ID>_ses-<session>_task-neurofeedback``, plus a ``_run-<NN>``
        entity when :meth:`record_main` was given one.

        Disconnects the LSL stream as a side effect, because the stream is not
        normally needed once the session ends.  Pass ``disconnect=False`` to
        keep it — :meth:`run_blocks` does, since a block is not the end of the
        session.  Note the mock player is *stopped* rather than paused, and
        :meth:`connect_to_lsl` builds a new one, so a disconnected mock session
        cannot be resumed by reconnecting the stream alone.

        Examples
        --------
        :meth:`record_main` saves on its own; call this to save again, with
        other outputs::

            paths = nf.save(raw_data=True, bids_tsv=True, disconnect=False)
            paths["nf_data"]  # the session JSON
        """
        # Before anything else, so a bad value neither disconnects the stream
        # nor writes a JSON file the caller did not ask for.
        if format != "json":
            raise ValueError(f'`format` must be "json", the only one supported; got {format!r}.')
        if disconnect:
            self._disconnect()

        self._ensure_dirs()

        # With the `task-` and any `run-` entity; the fallback, for save() without
        # record_main(), builds the same.
        stem = getattr(
            self,
            "_session_stem",
            _build_bids_stem(self.subject_id, self.session, "neurofeedback", None),
        )
        saved: dict[str, Path] = {}

        # helpers

        def _summarize(vals: list, include_trace: bool = False) -> dict:
            """Convert a list of wall-clock seconds to a ms summary dict."""
            if not vals:
                return {"n": 0}
            arr = np.asarray(vals, dtype=float) * 1000.0
            out: dict = {
                "mean_ms": round(float(arr.mean()), 4),
                "std_ms": round(float(arr.std()), 4),
                "min_ms": round(float(arr.min()), 4),
                "max_ms": round(float(arr.max()), 4),
                "p95_ms": round(float(np.percentile(arr, 95)), 4),
                "n": int(len(arr)),
            }
            if include_trace:
                out["trace_ms"] = [round(v, 4) for v in arr.tolist()]
            return out

        def _ser(v: Any) -> Any:
            if isinstance(v, np.ndarray):
                return v.tolist()
            if isinstance(v, (np.floating, np.integer)):
                v = float(v)
            if isinstance(v, float) and not np.isfinite(v):
                return None  # JSON has no NaN: a rejected window's value is missing
            return v

        # feature time-series

        if nf_data and hasattr(self, "nf_data"):
            start_iso = (
                self._session_start_time.isoformat()
                if hasattr(self, "_session_start_time")
                else None
            )
            payload: dict = {
                "meta": self._session_meta(start_iso=start_iso),
                "data": {m: [_ser(v) for v in vals] for m, vals in self.nf_data.items()},
            }
            # Per-window timing, kept out of `data`, where everything is a modality.
            # Truncated to the rows in `data`: the acquisition thread may still append.
            _windows, _t0 = self._session_windows(with_t0=True)
            if _t0 is not None:
                payload["meta"]["t0_lsl"] = _t0
                # The acquisition stream's own LSL clock. With a remote sender and
                # no clocksync this is the sender's, not this host's.
                payload["meta"]["clock"] = "lsl_stream_clock"
            if _windows:
                payload["windows"] = _windows
            if getattr(self, "_raw_chunks", None):
                # Where the saved raw file starts on the stream's clock, to place it
                # against the windows' onset_lsl.
                _, payload["meta"]["raw_t0_lsl"], payload["meta"]["raw_t1_lsl"] = self._raw_layout()
            # The markers as received: one in a dropped short window is in no column
            # above.
            _markers = list(getattr(self, "markers", []) or [])
            if _markers:
                payload["markers"] = {
                    "onset_lsl": [_ser(t) for t, _ in _markers],
                    "code": [int(c) for _, c in _markers],
                }
            # The operator panel's pauses, marks, notes and end, on the same clock.
            _op = list(getattr(self, "operator_events", []) or [])
            if _op:
                payload["operator"] = {
                    "onset_lsl": [_ser(t) for t, _, _ in _op],
                    "kind": [k for _, k, _ in _op],
                    "text": [x for _, _, x in _op],
                }

            snr = getattr(self, "snr_data", [])
            if snr:
                payload["data"]["snr_db"] = [_ser(v) for v in snr]
            reward = getattr(self, "reward_data", {})
            for m, vals in reward.items():
                if vals:
                    payload["data"][f"reward_{m}"] = [_ser(v) for v in vals]
            rewarded = _matching_verdicts(self)
            for m, vals in rewarded.items():
                if vals:
                    payload["data"][f"rewarded_{m}"] = [int(v) for v in vals]
            threshold = getattr(self, "threshold_data", {}) or {}
            for m, vals in threshold.items():
                if vals:
                    payload["data"][f"threshold_{m}"] = [_ser(v) for v in vals]
            payload["columns"] = describe_nf_columns(
                nf_data=self.nf_data,
                windows=payload.get("windows"),
                reward=reward,
                snr=snr,
                meta=payload["meta"],
                threshold=threshold,
                rewarded=rewarded,
            )
            p = self.subject_dir / "beh" / f"{stem}_beh.json"
            with open(p, "w") as fh:
                json.dump(payload, fh, indent=2)
            saved["nf_data"] = p

            if bids_tsv:
                tsv_p = self.subject_dir / "beh" / f"{stem}_beh.tsv"
                # sidecar=False: BIDS would name it `<stem>_beh.json`, the payload's own
                # filename, so the descriptions go into the payload, under "columns".
                write_nf_beh_tsv(
                    tsv_p,
                    nf_data=self.nf_data,
                    windows=payload.get("windows"),
                    reward=reward,
                    snr=snr,
                    threshold=threshold,
                    rewarded=rewarded,
                    sidecar=False,
                    meta=payload["meta"],
                )
                saved["nf_tsv"] = tsv_p

        # Timing / delay statistics

        if getattr(self, "estimate_delays", False) and (
            acq_delay or artifact_delay or method_delay
        ):
            delays_payload: dict = {}
            if acq_delay and hasattr(self, "acq_delays"):
                delays_payload["acquisition"] = _summarize(self.acq_delays, delay_include_trace)
            if artifact_delay and hasattr(self, "artifact_delays"):
                delays_payload["artifact_correction"] = _summarize(
                    self.artifact_delays, delay_include_trace
                )
            if acq_delay and hasattr(self, "latencies"):
                delays_payload["latency"] = {
                    k: _summarize(v, delay_include_trace) for k, v in self.latencies.items()
                }
            if method_delay and hasattr(self, "method_delays"):
                delays_payload["methods"] = {
                    m: _summarize([float(v) for v in vals], delay_include_trace)
                    for m, vals in self.method_delays.items()
                }
            p = self.subject_dir / "delays" / f"{stem}_delays.json"
            with open(p, "w") as fh:
                json.dump(delays_payload, fh, indent=2)
            saved["delays"] = p

        # Raw M/EEG (pre-correction)

        if raw_data:
            chunks = getattr(self, "_raw_chunks", None)
            if chunks:
                raw_all, _, skips = self._continuous_raw()
                # The analysed channels: `picks`, bads left out.
                raw_nf = RawArray(raw_all, self._acquired_info(), verbose=False)
                if skips:
                    raw_nf.set_annotations(
                        mne.Annotations(
                            [a for a, _ in skips], [d for _, d in skips], "BAD_ACQ_SKIP"
                        )
                    )
                p = self.subject_dir / "eeg" / f"{stem}_eeg.fif"
                raw_nf.save(p, overwrite=True, verbose=False)
                saved["raw"] = p
            else:
                warn(
                    "save(raw_data=True) but no raw chunks were accumulated. "
                    "Did record_main() complete successfully?",
                    RuntimeWarning,
                    stacklevel=2,
                )

        return saved

    def _raw_layout(self) -> tuple[list, Optional[float], Optional[float]]:
        """The kept pieces in order, each with the zeros to put before it.

        Returns ``([(piece, n_zeros), ...], t0, t1)``: the stream times of the
        recording's first and last samples, ``None`` if no piece was timed. A
        gap is measured from the previous timed piece's last sample, so clock
        drift and jitter do not open one; a clock that goes back opens none, and
        a jump longer than the session is the clock's, not a stall, so it is not
        filled either.
        """
        chunks = list(getattr(self, "_raw_chunks", []) or [])
        n_pieces = len(chunks)
        starts = (list(getattr(self, "_raw_starts", []) or []) + [np.nan] * n_pieces)[:n_pieces]
        ends = (list(getattr(self, "_raw_ends", []) or []) + [np.nan] * n_pieces)[:n_pieces]
        sfreq = float(self._sfreq)
        longest = (float(getattr(self, "duration", 0) or 0) + 60.0) * sfreq
        layout, t0, n, last_end = [], None, 0, None
        for chunk, start, end in zip(chunks, starts, ends):
            if not chunk.shape[1]:
                continue
            zeros = 0
            if np.isfinite(start):
                if t0 is None:
                    t0 = float(start) - n / sfreq  # untimed pieces before it come first
                if last_end is not None:
                    zeros = max(0, int(round((start - last_end) * sfreq)) - 1)
                if zeros > longest:
                    logger.warning(
                        "The stream's clock jumped %.0f s, longer than the session; the "
                        "saved raw file joins the samples on either side.",
                        zeros / sfreq,
                    )
                    zeros = 0
            layout.append((chunk, zeros))
            n += zeros + chunk.shape[1]
            if np.isfinite(end):
                last_end = float(end)
        return layout, t0, last_end

    def _continuous_raw(self) -> tuple[np.ndarray, Optional[float], list]:
        """The session's recording from the kept pieces, each at its time.

        Returns ``(data, t0, skips)``: the samples, the stream time of the first
        (``None`` if no piece was timed), and ``(onset, duration)`` in seconds
        of each gap the session did not read, filled with zeros.
        """
        layout, t0, _ = self._raw_layout()
        sfreq = float(self._sfreq)
        n_ch = layout[0][0].shape[0] if layout else 0
        # One allocation: a long session's recording is the largest thing saved.
        data = np.zeros((n_ch, sum(z + c.shape[1] for c, z in layout)))
        skips, n = [], 0
        for chunk, zeros in layout:
            if zeros:
                skips.append((n / sfreq, zeros / sfreq))
                n += zeros
            data[:, n : n + chunk.shape[1]] = chunk
            n += chunk.shape[1]
        return data, t0, skips

    @classmethod
    def load_nf_data(cls, path: Union[str, Path]) -> dict:
        """Load a saved NF data file produced by :meth:`save`.

        Parameters
        ----------
        path : str | Path
            Path to a ``*_nf.json`` file.

        Returns
        -------
        payload : dict
            Dict with two keys:

            * ``"meta"`` — session metadata: subject ID, session
              type, modalities, sfreq, winsize, duration, n_windows,
              artifact correction, start/end timestamps.
            * ``"data"`` — ``{modality: [values, …]}`` per-modality lists.

        Examples
        --------
        >>> d = RTStream.load_nf_data("subjects/sub-sub01/ses-01/beh/sub-sub01_ses-01_task-neurofeedback_beh.json")
        >>> import numpy as np
        >>> alpha = np.array(d["data"]["sensor_power"])
        >>> print(f"Mean alpha power: {alpha.mean():.3e}")
        >>> print(f"Session sfreq: {d['meta']['sfreq_hz']} Hz")
        """
        with open(Path(path)) as fh:
            return json.load(fh)

    # Reporting

    # report helpers

    def _report_runs(self, report, modalities: list) -> None:
        """The subject's neurofeedback runs up to this one, compared, if there
        are at least two."""
        from mne_rt import _runs

        try:
            files, labels, starts = _runs.subject_runs(
                self.subject_dir.parent, bids_task="neurofeedback"
            )
        except ValueError as err:  # several subjects in one folder, say
            logger.info("The report has no run comparison: %s", err)
            return
        stem = getattr(self, "_session_stem", None)
        this = self.subject_dir / "beh" / f"{stem}_beh.json" if stem else None
        started = self._session_meta().get("start_time")
        # Its file, unless an earlier recording under the same name (no run=)
        # is still there: then this one is not saved yet.
        k = files.index(this) if this is not None and this in files else None
        if k is not None and started and starts[k] and starts[k] != started:
            k = None
        if k is not None:
            keep = list(range(k + 1))
        else:  # not saved yet: the runs recorded before it (a file with no time, before 1.4)
            this = None
            keep = [i for i, t in enumerate(starts) if not started or not t or t < started]
        files, labels = [files[i] for i in keep], [labels[i] for i in keep]
        if len(files) < 2:
            return
        try:
            runs = _runs.load_runs(files, labels)
        except (OSError, ValueError) as err:
            logger.warning("The report has no run comparison: %s", err)
            return
        shared = [m for m in modalities if all(m in r._mods for r in runs)]
        if not shared:
            return
        m = shared[-1] if getattr(self, "_combined_name", None) in shared else shared[0]
        conds = _runs.conditions(runs)
        task, rest = _runs.task_and_rest(conds, None, None)
        # A run with no rewards for the feature had no feedback: a transfer run.
        transfer = np.array([m not in r._rewarded for r in runs])
        n = len(runs)
        rows = _runs.table_rows(
            runs,
            runs,
            m,
            conds=conds,
            task=task,
            rest=rest,
            transfer=transfer,
            offsets=[0.0] * n,
            align=None,
            values="As recorded",
        )

        def fmt(v, spec):
            return "—" if v is None or (isinstance(v, float) and not np.isfinite(v)) else spec % v

        header = ("Run", "Reward rate", *(f"in {c}" for c in conds), "Task − rest (d)")
        table = [
            (
                r["run"]
                + (" (no feedback)" if r["transfer"] else "")
                + (" ← this run" if this is not None and k == n - 1 else ""),
                fmt(r["reward_rate_%"], "%.0f%%"),
                *(fmt(r[f"reward_rate_{c}_%"], "%.0f%%") for c in conds),
                fmt(r["cohen_d"], "%+.2f"),
            )
            for k, r in enumerate(rows)
        ]
        d = np.array([r["cohen_d"] for r in rows], dtype=float)
        rate = np.array([r["reward_rate_%"] for r in rows], dtype=float)
        x = np.arange(n)
        fig, (ax_d, ax_r) = plt.subplots(1, 2, figsize=(10, 3.6), layout="constrained")
        fb = ~transfer & np.isfinite(d)
        ax_d.axhline(0.0, color="0.7", lw=1)
        ax_d.plot(x[fb], d[fb], "o", color="0.15", ms=7)
        ax_d.plot(
            x[transfer & np.isfinite(d)],
            d[transfer & np.isfinite(d)],
            "o",
            mfc="white",
            mec="0.15",
            ms=7,
        )
        s_d, b_d = _runs.slope(d, ~transfer)
        if np.isfinite(s_d):
            fx = np.array([x[fb].min(), x[fb].max()])
            ax_d.plot(fx, b_d + s_d * fx, "--", color="0.4", lw=1)
        ax_d.set_title(
            f"Regulation effect, {task} − {rest} (Cohen's d)"
            + (f"\nslope {round(s_d, 2) + 0.0:+.2f} per run" if np.isfinite(s_d) else ""),
            fontsize=10,
        )
        ax_r.bar(x[np.isfinite(rate)], rate[np.isfinite(rate)], color="0.55", width=0.6)
        s_r, _ = _runs.slope(rate, ~transfer)
        ax_r.set_ylim(0, 100)
        for k in np.flatnonzero(transfer):
            ax_r.text(k, 2, "no\nfeedback", ha="center", va="bottom", fontsize=8, color="0.4")
        names = [r.label for r in runs]
        if this is not None:  # the run this report is about
            names[-1] += "\n(this run)"
        ax_r.set_title(
            "Reward rate (%)"
            + (f"\nslope {round(s_r, 1) + 0.0:+.1f} points per run" if np.isfinite(s_r) else ""),
            fontsize=10,
        )
        for ax in (ax_d, ax_r):
            ax.set_xticks(
                x,
                names,
                rotation=30 if n > 6 else 0,
                ha="right" if n > 6 else "center",
            )
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(-0.6, n - 0.4)
        caption = (
            f"{_label_for(m)} in each neurofeedback run of sub-{self.subject_id} saved so far, "
            "in the order recorded. The regulation effect compares the windows of "
            f"{task} with those of {rest} within each run; hollow points are runs without "
            "feedback, left out of the slope. Windows overlap and follow one another, so d "
            "describes a run and is no test."
            if task is not None and rest is not None
            else f"{_label_for(m)} in each neurofeedback run of sub-{self.subject_id} saved "
            "so far; the runs have no task and rest conditions to compare."
        )
        report.add_figure(
            fig=fig, title="Runs so far", caption=caption, section="Runs", tags=("runs",)
        )
        plt.close(fig)
        report.add_html(
            self._html_table(table, header=header),
            title="Runs so far (table)",
            section="Runs",
            tags=("runs",),
        )

    @staticmethod
    def _html_table(rows: list, *, header: Optional[tuple] = None) -> str:
        """Render ``[(label, value), ...]`` as a plain, readable HTML table."""
        style = "border-collapse:collapse;margin:0.5em 0;font-size:0.95em"
        cell = "border:1px solid #ccc;padding:4px 10px"
        out = [f"<table style='{style}'>"]
        if header is not None:
            out.append(
                "<tr>"
                + "".join(f"<th style='{cell};text-align:left'>{h}</th>" for h in header)
                + "</tr>"
            )
        for row in rows:
            out.append(
                "<tr>"
                + "".join(f"<td style='{cell}'>{'' if v is None else v}</td>" for v in row)
                + "</tr>"
            )
        out.append("</table>")
        return "".join(out)

    @staticmethod
    def _report_note(text: str, *, level: str = "info") -> str:
        """A coloured callout.  ``level`` is ``"info"``, ``"warn"`` or ``"bad"``."""
        colours = {
            "info": ("#eef4fb", "#2f6fad"),
            "warn": ("#fdf5e3", "#b8860b"),
            "bad": ("#fdecea", "#c0392b"),
        }
        bg, fg = colours.get(level, colours["info"])
        return (
            f"<div style='background:{bg};border-left:4px solid {fg};"
            f"padding:8px 12px;margin:0.6em 0'>{text}</div>"
        )

    def _report_times(self, n_rows: int) -> tuple:
        """Session-relative window onsets in seconds, and whether they are real.

        Returns ``(times, is_measured)``.  Real onsets come from
        :attr:`window_onsets`; the fallback is the nominal ``index * hop`` grid,
        which the acquisition loop is known to drift away from — so the caption
        has to say which one the reader is looking at.
        """
        onsets = list(getattr(self, "window_onsets", []) or [])[:n_rows]
        finite = [t for t in onsets if np.isfinite(t)]
        if finite:
            # One finite onset is enough: the unknown ones (routine at session start)
            # stay NaN rather than discard the measured times; save() writes None.
            t0 = finite[0]
            return np.asarray([t - t0 for t in onsets], dtype=float), True
        hop = float(getattr(self, "winsize", 1.0)) / 2.0
        return np.arange(n_rows, dtype=float) * hop, False

    def _report_condition_spans(self, times: np.ndarray) -> dict:
        """Contiguous ``{condition: [(start, stop), ...]}`` runs over the session."""
        conditions = list(getattr(self, "window_conditions", []) or [])[: len(times)]
        if not conditions or len(times) == 0:
            return {}
        # From the configured hop, not the first two onsets, either of which may be NaN.
        hop = float(getattr(self, "winsize", 1.0)) / 2.0 or 1.0
        spans: dict = {}
        run_start, run_label = times[0], conditions[0]
        for i in range(1, len(conditions) + 1):
            label = conditions[i] if i < len(conditions) else object()
            if label != run_label:
                stop = times[i - 1] + hop
                # A run bounded by a window whose onset is unknown cannot be
                # drawn; skip it rather than emitting a NaN-wide span.
                if run_label is not None and np.isfinite(run_start) and np.isfinite(stop):
                    spans.setdefault(str(run_label), []).append((float(run_start), float(stop)))
                if i < len(conditions):
                    run_start, run_label = times[i], label
        return spans

    def _report_timeline_figure(
        self, modalities: list, *, markers: bool = True, quality: bool = True
    ) -> tuple:
        """Markers, window states, features with rewards, and SNR on one time axis.

        Returns ``(fig, is_measured)``; ``fig`` is None when no row has data. See
        :meth:`_report_times`.
        """
        n_rows = max(
            (len(v) for v in (getattr(self, "nf_data", {}) or {}).values()),
            default=len(getattr(self, "window_onsets", []) or []),
        )
        times, measured = self._report_times(n_rows)
        hop = float(getattr(self, "winsize", 1.0)) / 2.0 or 1.0
        # Each window at its end: when its condition was read, its feature computed
        # and its reward given, so it lines up with the markers that caused them.
        times = times + 2 * hop
        spans = self._report_condition_spans(times - hop)
        gate = getattr(self, "gate_conditions", None) or []
        rewards = getattr(self, "reward_data", {}) or {}
        rewarded = _matching_verdicts(self)
        protocols = getattr(self, "_protocols", {}) or {}
        combined = getattr(self, "_combined_name", None)

        # Markers are on the stream's clock, so only the measured axis can place them.
        marker_list = list(getattr(self, "markers", []) or []) if markers and measured else []
        onsets = [t for t in (getattr(self, "window_onsets", []) or [])[:n_rows] if np.isfinite(t)]
        t0 = onsets[0] if onsets else 0.0
        inverse = {v: k for k, v in (getattr(self, "marker_id", {}) or {}).items()}
        codes = sorted({int(c) for _, c in marker_list})
        states = {
            name: np.asarray(flags[:n_rows], dtype=bool)
            for name, flags in (
                ("withheld by the gate", getattr(self, "window_gated", None)),
                ("paused by the operator", getattr(self, "window_paused", None)),
                ("rejected (bad window)", getattr(self, "window_rejected", None)),
                ("over the artifact limit", getattr(self, "window_artifact", None)),
            )
            if flags is not None and np.any(flags)
        }
        snr = list(getattr(self, "snr_data", []) or []) if quality else []

        rows = (
            (["markers"] if codes else [])
            + (["windows"] if states else [])
            + list(modalities)
            + (["snr"] if snr else [])
        )
        if not rows:
            return None, measured
        heights = [
            0.5 + 0.3 * len(codes)
            if r == "markers"
            else 0.4 + 0.3 * len(states)
            if r == "windows"
            else 1.6
            if r == "snr"
            else 2.4
            for r in rows
        ]
        fig, axes = plt.subplots(
            len(rows),
            1,
            figsize=(12, sum(heights)),
            sharex=True,
            squeeze=False,
            gridspec_kw={"height_ratios": heights},
        )
        # Shade the gated conditions when there is a gate; otherwise every named
        # condition, so an ungated but marked session still shows its structure.
        shade = [c for c in spans if not gate or c in gate]
        palette = ["#9ecae1", "#a1d99b", "#fdd0a2", "#dadaeb", "#c7e9c0"]
        for i, row in enumerate(rows):
            ax = axes[i, 0]
            for j, condition in enumerate(shade):
                for k, (lo, hi) in enumerate(spans[condition]):
                    ax.axvspan(
                        lo,
                        hi,
                        color=palette[j % len(palette)],
                        alpha=0.35,
                        lw=0,
                        # Named once, on the top row's legend.
                        label=condition if i == 0 and k == 0 else None,
                    )
            ax.grid(True, axis="x", alpha=0.25)
            if row == "markers":
                for r, code in enumerate(codes):
                    t_m = [float(t) - t0 for t, c in marker_list if int(c) == code]
                    ax.plot(t_m, [r] * len(t_m), "|", ms=12, mew=1.6, color="#2f6fad")
                ax.set_yticks(range(len(codes)))
                ax.set_yticklabels([f"{inverse.get(c, c)} ({c})" for c in codes], fontsize=8)
                ax.set_ylim(-0.6, len(codes) - 0.4)
                ax.set_ylabel("Markers", fontsize=8)
            elif row == "windows":
                colours = ["#7f8c8d", "#e67e22", "#c0392b"]
                for r, (name, flags) in enumerate(states.items()):
                    bars = [
                        (times[w] - hop, hop)
                        for w in np.flatnonzero(flags)
                        if w < len(times) and np.isfinite(times[w])
                    ]
                    ax.broken_barh(bars, (r - 0.35, 0.7), color=colours[r % len(colours)])
                ax.set_yticks(range(len(states)))
                ax.set_yticklabels(list(states), fontsize=8)
                ax.set_ylim(-0.6, len(states) - 0.4)
            elif row == "snr":
                ax.plot(times[: len(snr)], snr[: len(times)], lw=1.2, color="#2f6fad")
                ax.set_ylabel("SNR (dB)", fontsize=8)
                ax.grid(True, alpha=0.25)
            else:
                mod = row
                vals = np.asarray(self.nf_data.get(mod, []), dtype=float)
                t = times[: len(vals)]
                ax.plot(t, vals, lw=1.4, color="#31424e", zorder=3)
                # Rewarded windows, from the protocol's own record rather than a
                # threshold re-applied here: those can disagree for an adaptive one.
                if mod in rewarded:
                    hit = np.asarray(rewarded[mod], dtype=bool)[: len(vals)]
                else:  # reward_data set by hand: a magnitude above 0
                    hit = np.asarray(rewards.get(mod, []), dtype=float)[: len(vals)] > 0
                if hit.size and hit.any():
                    ax.plot(
                        t[: len(hit)][hit],
                        vals[: len(hit)][hit],
                        ".",
                        ms=5,
                        color="#c0392b",
                        zorder=4,
                        label=f"rewarded ({int(hit.sum())}/{len(hit)})",
                    )
                judged = np.asarray(
                    (getattr(self, "threshold_data", {}) or {}).get(mod, []), dtype=float
                )[: len(vals)]
                threshold = getattr(protocols.get(mod), "current_threshold", None)
                if judged.size and np.isfinite(judged).any():
                    # The level each window was judged against, as it moved.
                    ax.plot(
                        t[: len(judged)],
                        judged,
                        ls="--",
                        lw=1.0,
                        color="#c0392b",
                        alpha=0.7,
                        label="threshold",
                    )
                elif threshold is not None and np.isfinite(threshold):
                    # A snapshot, not a trace: an adaptive protocol moved during the
                    # run and only its final value survives.
                    ax.axhline(
                        float(threshold),
                        ls="--",
                        lw=1.0,
                        color="#c0392b",
                        alpha=0.7,
                        label="final threshold",
                    )
                # _label_for already appends the instance label.
                ylabel = _label_for(mod)
                unit = _unit_for(mod, (getattr(self, "mod_params_dict", {}) or {}).get(mod))
                ax.set_ylabel(f"{ylabel}\n{unit}" if unit else ylabel, fontsize=8)
                if mod == combined:
                    ax.set_facecolor("#fbfbfd")
                ax.grid(True, alpha=0.25)
            handles, labels = ax.get_legend_handles_labels()
            if handles:
                seen: dict = {}
                for h, lbl in zip(handles, labels):
                    seen.setdefault(lbl, h)
                ax.legend(seen.values(), seen.keys(), fontsize=7, loc="upper right", ncol=3)
        axes[-1, 0].set_xlabel("Time from first window (s)" if measured else "Nominal time (s)")
        finite = times[np.isfinite(times)]
        if finite.size:
            # The session's span: a marker from long before it would squash the traces.
            axes[-1, 0].set_xlim(finite[0] - 2 * hop, finite[-1] + hop)
        fig.tight_layout()
        return fig, measured

    def _report_source_rows(self, modalities: list) -> list:
        """One row per source-space instance: ROIs, pairs, band, inverse method."""
        params = getattr(self, "mod_params_dict", {}) or {}
        rows = []
        for mod in modalities:
            base = split_modality(mod)[0]
            if not base.startswith("source"):
                continue
            entry = params.get(mod, {}) or {}
            rois = entry.get("rois")
            if isinstance(rois, (list, tuple)):
                names = []
                for roi in rois:
                    names.extend(roi.keys()) if isinstance(roi, dict) else names.append(str(roi))
                rois = ", ".join(names)
            pairs = entry.get("pairs") or ([entry["pair"]] if entry.get("pair") else None)
            frange = entry.get("frange")
            rows.append(
                (
                    mod,
                    entry.get("atlas") or getattr(self, "source_atlas", None),
                    entry.get("inverse_method") or entry.get("method"),
                    f"{frange[0]}–{frange[1]} Hz" if frange else None,
                    rois,
                    " ; ".join("↔".join(map(str, p)) for p in pairs) if pairs else None,
                )
            )
        return rows

    def create_report(
        self,
        overwrite: bool = True,
        include_psd: bool = True,
        include_nf_signal: bool = True,
        open_browser: bool = False,
        *,
        run: Optional[int] = None,
        include_markers: bool = True,
        include_quality: bool = True,
        include_source: bool = True,
        include_columns: bool = True,
        include_runs: bool = True,
    ) -> Path:
        """Generate a self-contained HTML report for the session.

        The report is organised into sections: a session summary, the
        neurofeedback traces, markers and gating, data quality, the source-space
        configuration, the baseline recording, and the column dictionary.
        Sections whose data the session does not have are omitted, so a plain
        sensor-space run produces a shorter report rather than empty panels.

        The summary is rendered from the same ``meta`` block :meth:`save` writes
        into the JSON, so the two cannot disagree.

        Parameters
        ----------
        overwrite : bool, default True
            Overwrite an existing report file with the same name.
        include_psd : bool, default True
            Add a baseline power-spectral-density plot (1–40 Hz).
        include_nf_signal : bool, default True
            Add the session timeline: markers, windows withheld, rejected or over
            the artifact limit, each feature with its rewarded windows, and SNR,
            on one time axis with the conditions shaded.
        open_browser : bool, default False
            Open the saved report in the default web browser.
        run : int | None
            BIDS ``run-`` entity.  Defaults to the run :meth:`record_main`
            recorded, so the blocks of a :meth:`run_blocks` session each get
            their own report instead of overwriting one another.
        include_markers : bool, default True
            Add the gating summary and the timeline's markers, if a marker stream
            was attached.
        include_quality : bool, default True
            Add artifact rate, dropped windows, the latency summary, and the
            timeline's SNR.
        include_source : bool, default True
            Add the ROIs, atlas and inverse method of each source-space
            modality.
        include_columns : bool, default True
            Add the data dictionary describing every saved column.
        include_runs : bool, default True
            When the subject has earlier neurofeedback runs saved, add the runs
            so far: each run's reward rate and regulation effect (task minus
            rest, as Cohen's d), with its slope over the runs, as
            :class:`~mne_rt.viz.RunComparison` computes them. Runs without
            rewards (transfer runs) are marked and left out of the slope.

            .. versionadded:: 1.4.0

        Returns
        -------
        report_path : pathlib.Path
            Full path of the saved HTML report file.

        Raises
        ------
        RuntimeError
            If :meth:`record_baseline` has not been called yet.

        Examples
        --------
        ::

            nf.record_main(duration=300, modality="sensor_power", run=1)
            path = nf.create_report(open_browser=True)
        """
        if getattr(self, "raw_baseline", None) is None:
            raise RuntimeError(
                "create_report() needs a baseline recording. Call record_baseline() first."
            )
        self._ensure_dirs()

        # Prefer the parsed specs so the report can never disagree with what
        # the loop actually ran; fall back for a report built without one.
        modalities = [s.name for s in getattr(self, "_mod_specs", []) or []] or [
            m for m in (getattr(self, "nf_data", {}) or {})
        ]
        combined = getattr(self, "_combined_name", None)
        if (
            combined
            and combined in (getattr(self, "nf_data", {}) or {})
            and combined not in modalities
        ):
            # The trace the subject actually saw when a combiner is used; it is
            # not in `_mod_specs`, and leaving it out omits the feedback itself.
            modalities = modalities + [combined]
        meta = self._session_meta()
        title = f"Neurofeedback — sub-{self.subject_id} ses-{self.session}"
        report = Report(title=title, image_format="png")

        # Session summary
        gate = meta["gate_conditions"]
        n_total = int(getattr(self, "n_total_windows", 0))
        # `n_gated_windows` counts the windows gated *out* (feedback withheld): named
        # once, here, so the split is not inverted.
        n_withheld = int(meta["n_gated_windows"])
        n_delivered = max(0, n_total - n_withheld) if n_total else 0
        summary = [
            ("Subject", f"sub-{meta['subject_id']}"),
            ("Session", f"ses-{meta['session']}"),
            ("Data type", meta["data_type"]),
            ("Modalities", ", ".join(meta["modalities"]) or "—"),
            ("Sampling rate", f"{meta['sfreq_hz']:.1f} Hz" if meta["sfreq_hz"] else "—"),
            (
                "Window / hop",
                f"{meta['winsize_s']:.2f} s / {meta['hop_s']:.2f} s" if meta["winsize_s"] else "—",
            ),
            ("Duration", f"{meta['duration_s']:.1f} s" if meta["duration_s"] else "—"),
            ("Windows analysed", n_total or "—"),
            ("Windows dropped (short)", meta["n_short_windows"]),
            ("Artifact correction", meta["artifact_correction"]),
            (
                "Artifact rate",
                f"{meta['artifact_rate']:.1%}" if meta["artifact_rate"] is not None else "—",
            ),
            ("Z-score normalised", "yes" if meta["zscore_normalize"] else "no"),
            ("Gate conditions", ", ".join(gate) if gate else "none (ungated)"),
            ("Windows with feedback", f"{n_delivered} of {n_total}" if gate and n_total else "—"),
            ("Windows withheld", n_withheld if gate else "—"),
            ("Started", meta["start_time"] or "—"),
            ("Ended", meta["end_time"]),
        ]
        report.add_html(
            self._html_table(summary), title="Session summary", section="Summary", tags=("summary",)
        )

        # Neurofeedback traces
        shown = modalities if include_nf_signal and (getattr(self, "nf_data", None) or None) else []
        fig_nf, measured = self._report_timeline_figure(
            shown, markers=include_markers, quality=include_quality
        )
        if fig_nf is not None:
            caption = (
                "Markers, window states, features with their rewards, and SNR on one "
                "time axis, from the recorded window onsets; each window is drawn at its "
                "end, when its feature was computed."
                if measured
                else "No window onsets were recorded, so the time axis is the nominal "
                "index × hop grid and drifts from real time; markers are left out."
            )
            if gate:
                caption += f" Shaded spans are the gated condition(s): {', '.join(gate)}."
            report.add_figure(
                fig=fig_nf,
                title="Session timeline",
                caption=caption,
                section="Neurofeedback",
                tags=("neurofeedback",),
            )
            plt.close(fig_nf)

        if include_runs:
            self._report_runs(report, modalities)

        # Markers and gating
        if include_markers and (getattr(self, "markers", None) or meta["gate_conditions"]):
            notes = []
            if gate and n_total and n_delivered == 0:
                notes.append(
                    self._report_note(
                        f"<b>No feedback was delivered.</b> Every one of the {n_total} "
                        f"windows fell outside <code>gate_conditions={gate}</code>. Check "
                        "that the paradigm publishes the expected codes, and that both "
                        "streams are clock-synchronised if they come from different hosts.",
                        level="bad",
                    )
                )
            elif gate and n_total and n_withheld == 0:
                notes.append(
                    self._report_note(
                        "Every window was inside the gate, so gating never suppressed "
                        "feedback. That is expected only if the task ran continuously.",
                        level="warn",
                    )
                )
            counts: dict = {}
            for condition in getattr(self, "window_conditions", []) or []:
                counts[str(condition)] = counts.get(str(condition), 0) + 1
            rows = [
                (
                    name,
                    meta["marker_id"].get(name, "—"),
                    n,
                    f"{n / max(1, sum(counts.values())):.1%}",
                    "yes" if (not gate or name in gate) else "no",
                )
                for name, n in sorted(counts.items(), key=lambda kv: -kv[1])
            ]
            html = "".join(notes)
            if rows:
                html += self._html_table(
                    rows, header=("Condition", "Code", "Windows", "Share", "In gate")
                )
            html += self._html_table(
                [
                    ("Markers received", len(getattr(self, "markers", []) or [])),
                    ("Marker codes", ", ".join(f"{k}={v}" for k, v in meta["marker_id"].items())),
                    ("Windows with feedback", f"{n_delivered} of {n_total or '?'}"),
                    ("Windows withheld by the gate", n_withheld),
                ]
            )
            report.add_html(html, title="Gating", section="Markers", tags=("markers",))

        # Data quality
        if include_quality:
            rows = [
                ("Windows analysed", n_total or "—"),
                (
                    "Artifact-flagged windows",
                    f"{getattr(self, 'n_artifact_windows', 0)}"
                    + (f" ({meta['artifact_rate']:.1%})" if meta["artifact_rate"] else ""),
                ),
                ("Windows dropped (short)", meta["n_short_windows"]),
            ]
            notes = []
            if meta["n_short_windows"]:
                notes.append(
                    self._report_note(
                        f"{meta['n_short_windows']} window(s) were discarded for arriving "
                        "short. A non-integral <code>winsize × sfreq</code> drops every "
                        "window; a few scattered drops are normal.",
                        level="warn" if n_total else "bad",
                    )
                )
            hop_ms = meta["hop_s"] * 1e3
            for key, label in (
                ("sample_to_read", "Latency — sample to read"),
                ("sample_to_output", "Latency — sample to output"),
            ):
                vals = (getattr(self, "latencies", None) or {}).get(key) or []
                if vals:
                    arr = np.asarray(vals, dtype=float) * 1e3
                    rows.append(
                        (
                            label,
                            f"median {np.median(arr):.1f} ms, p95 {np.percentile(arr, 95):.1f} ms",
                        )
                    )
            delays = getattr(self, "method_delays", {}) or {}
            for name, vals in delays.items():
                if not vals:
                    continue
                arr = np.asarray(vals, dtype=float) * 1e3
                rows.append(
                    (
                        f"Latency — {name}",
                        f"mean {arr.mean():.1f} ms, p95 {np.percentile(arr, 95):.1f} ms",
                    )
                )
            if delays and hop_ms:
                # p95 of the summed per-window cost: summing each method's p95 assumes they
                # peak together.
                traces = [np.asarray(v, dtype=float) for v in delays.values() if v]
                width = min(len(t) for t in traces)
                total_p95 = float(
                    np.percentile(np.sum([t[:width] for t in traces], axis=0) * 1e3, 95)
                )
                rows.append(("Latency — total p95", f"{total_p95:.1f} ms of a {hop_ms:.0f} ms hop"))
                if total_p95 > hop_ms:
                    notes.append(
                        self._report_note(
                            f"Feature computation (p95 {total_p95:.0f} ms) exceeds the "
                            f"{hop_ms:.0f} ms hop, so the loop cannot keep up and feedback "
                            "lags behind the subject.",
                            level="bad",
                        )
                    )
            report.add_html(
                "".join(notes) + self._html_table(rows),
                title="Data quality",
                section="Quality",
                tags=("quality",),
            )

        # Source space
        # Tables, not renderings: a 3-D view needs the optional pyvista.
        if include_source:
            rows = self._report_source_rows(modalities)
            if rows:
                report.add_html(
                    self._html_table(
                        rows,
                        header=("Modality", "Atlas", "Inverse", "Band", "ROIs", "Pairs"),
                    ),
                    title="Source-space configuration",
                    section="Source space",
                    tags=("source",),
                )

        # Baseline
        report.add_raw(
            self.raw_baseline,
            title="Baseline recording",
            psd=False,
            butterfly=False,
            tags=("baseline",),
        )
        if include_psd:
            spectrum = self.raw_baseline.compute_psd(fmax=40.0)
            # One axes per channel type in the spectrum (compute_psd drops ECG, EMG,
            # misc and bads), or the plot refuses the axes list.
            n_axes = max(1, len(set(spectrum.info.get_channel_types(unique=True))))
            # constrained_layout, not tight_layout: MNE's PSD plot adds an inset
            # axes that tight_layout cannot place, and warns about it every time.
            fig_psd, ax_psd = plt.subplots(
                n_axes, 1, figsize=(10, 4 * n_axes), layout="constrained"
            )
            axes = list(np.atleast_1d(ax_psd))
            spectrum.plot(axes=axes, show=False)
            # On the figure: MNE titles each panel with its channel type.
            fig_psd.suptitle("Baseline PSD (up to 40 Hz)")
            report.add_figure(
                fig=fig_psd, title="Baseline PSD", section="Baseline", tags=("baseline",)
            )
            plt.close(fig_psd)

        # Column dictionary
        if include_columns and (getattr(self, "nf_data", None) or None):
            columns = describe_nf_columns(
                nf_data=self.nf_data,
                # Without `windows`, the six columns a reader most needs are absent; save()
                # describes them in the same sidecar.
                windows=self._session_windows(),
                reward=getattr(self, "reward_data", {}) or {},
                snr=getattr(self, "snr_data", []) or [],
                meta=meta,
                threshold=getattr(self, "threshold_data", {}) or {},
                rewarded=_matching_verdicts(self),
            )
            # The sidecar also carries scalar session metadata (sfreq_hz and
            # friends) beside the per-column dicts; only the dicts are columns.
            rows = [
                (
                    name,
                    entry.get("LongName", ""),
                    entry.get("Units", ""),
                    entry.get("Description", ""),
                )
                for name, entry in columns.items()
                if isinstance(entry, dict)
            ]
            report.add_html(
                self._html_table(rows, header=("Column", "Long name", "Units", "Description")),
                title="Saved columns",
                section="Data dictionary",
                tags=("columns",),
            )

        # BIDS order puts `run-` after `task-`, and the stem record_main built
        # already has it — without one, block 2 overwrites block 1's report.
        if run is not None:
            # Zero-padded, matching the stem record_main builds, so a report
            # asked for by number sits beside the beh files of the same run.
            stem = _build_bids_stem(
                self.subject_id, self.session, "neurofeedback", f"{int(run):02d}"
            )
            # run_blocks rebinds nf_data per block, so only the last run is held:
            # refuse another name rather than save it under the wrong file.
            current = getattr(self, "_session_stem", None)
            if current is not None and current != stem:
                raise ValueError(
                    f"run={run} does not match the run this session last recorded "
                    f"({current!r}). The stream holds only the most recent run's data, so "
                    "a report for an earlier one would carry the wrong traces. Call "
                    "create_report() with no run= for the run just recorded."
                )
        else:
            stem = getattr(
                self,
                "_session_stem",
                _build_bids_stem(self.subject_id, self.session, "neurofeedback", None),
            )
        report_path = self.subject_dir / "reports" / f"{stem}_report.html"
        report.save(report_path, overwrite=overwrite, open_browser=open_browser)
        return report_path

    def __del__(self) -> None:
        """Release the thread pool, stop the mock player, disconnect the stream."""
        if getattr(self, "executor", None) is not None:
            try:
                # `wait=False`: a record_main that raised may have left work
                # queued, and blocking here would hang interpreter shutdown.
                self.executor.shutdown(wait=False)
            except Exception:
                pass
        try:
            self._disconnect()
        except Exception:
            pass
