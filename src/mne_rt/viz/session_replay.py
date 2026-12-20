"""Replay a saved session: its raw data, features, rewards and events in step.

Classes
-------
SessionReplay
    Scrub or play through a session saved by :meth:`mne_rt.RTStream.save`, for
    debriefing and teaching.
"""

from __future__ import annotations

import datetime
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Optional, Union

import mne
import numpy as np
import pyqtgraph as pg
from mne.defaults import _handle_default
from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QPushButton,
    QSlider,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from mne_rt._logging import logger, set_log_level
from mne_rt.viz import _panel, _theme
from mne_rt.viz._decimate import peak_decimate
from mne_rt.viz._labels import _label_for
from mne_rt.viz._layout import fit_to_screen
from mne_rt.viz._sensor_selector import SensorSelector, sensor_positions
from mne_rt.viz.nf_plot import _COLORS, _REWARD_ALPHA, _REWARD_COLOR, _THRESHOLD_COLOR

SPEEDS = (0.5, 1.0, 2.0, 4.0, 8.0)
SPANS = (5.0, 10.0, 20.0, 30.0)
_TICK_S = 0.05  # playback timer
_GIF_MAX_FRAMES = 900  # a GIF's frames are held until written: ~0.4 MB each
_MAX_RAW_SHOWN = 20  # raw channels shown at first; the scalp map chooses others
_PAUSED_COLOR = (255, 183, 77, 40)
_MARKER_COLOR = "#c0c0d8"
_OPERATOR_COLOR = "#ffb74d"
_ARTIFACT_COLOR = "#ffb74d"
_REJECTED_COLOR = "#e57373"
_DEBRIEF_COLOR = "#80deea"
_NOT_SENT_COLOR = "#55557a"
_STRIP_PX = 26


def _floats(values) -> np.ndarray:
    """A saved column as floats, ``None`` (a window with no value) as NaN."""
    return np.array([np.nan if v is None else float(v) for v in values], dtype=float)


def _per_window(values, n: int) -> np.ndarray:
    """A per-window column, NaN where a short one (a file written in part) ends."""
    out = np.full(n, np.nan)
    v = _floats(values)[:n]
    out[: v.size] = v
    return out


def _flags(values, n: int) -> np.ndarray:
    """A per-window flag column, one per window: False where a short one ends."""
    out = np.zeros(n, dtype=bool)
    v = np.asarray(values or [], dtype=bool)[:n]
    out[: v.size] = v
    return out


def _spans(t0: np.ndarray, t1: np.ndarray, on: np.ndarray) -> list[tuple[float, float]]:
    """Contiguous ``(start, stop)`` of the windows where ``on``, merged."""
    out: list[list[float]] = []
    for a, b, flag in zip(t0, t1, on):
        if not flag or not (np.isfinite(a) and np.isfinite(b)):
            continue
        if out and a <= out[-1][1] + 1e-9:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def _baseline_beside(fname: Path) -> Optional[Path]:
    """``eeg/sub-X_ses-Y_task-baseline_eeg.fif``, as record_baseline saves it."""
    if not fname.name.endswith("_beh.json") or "_task-" not in fname.name:
        return None
    prefix = fname.name[: fname.name.index("_task-")]
    path = fname.parent.parent / "eeg" / f"{prefix}_task-baseline_eeg.fif"
    return path if path.exists() else None


def _raw_beside(fname: Path) -> Optional[Path]:
    """``eeg/<stem>_eeg.fif`` next to ``beh/<stem>_beh.json``, if saved."""
    if not fname.name.endswith("_beh.json"):
        return None
    stem = fname.name[: -len("_beh.json")]
    path = fname.parent.parent / "eeg" / f"{stem}_eeg.fif"
    return path if path.exists() else None


def _read_debrief(payload: dict) -> list[dict]:
    """The ``"debrief"`` notes, a dict each; a column short or missing is filled."""
    deb = payload.get("debrief") or {}
    cols = {k: list(deb.get(k, [])) for k in ("kind", "text", "written")}
    out, skipped = [], 0
    for i, t in enumerate(list(deb.get("onset", []))):
        try:
            t = float(t)
        except (TypeError, ValueError):
            t = float("nan")
        if not np.isfinite(t):
            skipped += 1
            continue
        text = str(cols["text"][i]) if i < len(cols["text"]) else ""
        kind = str(cols["kind"][i]) if i < len(cols["kind"]) else ("note" if text else "mark")
        written = str(cols["written"][i]) if i < len(cols["written"]) else ""
        out.append({"onset": t, "kind": kind, "text": text, "written": written})
    if skipped:
        logger.warning("Debrief: %d note(s) without a valid time left out.", skipped)
    return sorted(out, key=lambda d: d["onset"])


def _note_key(d: dict) -> tuple:
    return (round(d["onset"], 3), d["kind"], d["text"], d["written"])


def _judged(ns, m: str) -> np.ndarray:
    """The windows whose ``m`` the protocol judged, from a loaded session.

    Where the session saved the level each window was judged against, the
    windows with one; for an older file, those whose feedback was on.
    """
    if m not in ns._rewarded:
        return np.zeros(ns._win_t0.size, dtype=bool)
    thr = ns._thresholds.get(m)
    if thr is not None and np.isfinite(thr).any():
        return np.isfinite(thr)
    return ~ns._paused & ~ns._gated & np.isfinite(ns._values[m])


def _reward_spans(pi, ns, m: str) -> None:
    """The windows ``m`` was rewarded in, as green spans behind the trace."""
    if m not in ns._rewarded:
        return
    r, g, b = _REWARD_COLOR
    for a, z in _spans(ns._slot_t0, ns._win_t1, ns._rewarded[m]):
        span = pg.LinearRegionItem((a, z), movable=False, brush=pg.mkBrush(r, g, b, _REWARD_ALPHA))
        span.setZValue(-15)
        for line in span.lines:
            line.setPen(pg.mkPen(None))
        pi.addItem(span)


def _paused_spans(pi, ns) -> None:
    for a, z in _spans(ns._slot_t0, ns._win_t1, ns._paused):
        span = pg.LinearRegionItem((a, z), movable=False, brush=pg.mkBrush(*_PAUSED_COLOR))
        span.setZValue(-14)
        pi.addItem(span)


def _threshold_steps(pi, ns, m: str, px: float) -> None:
    """The level each window was judged against, held over its own stretch."""
    if m not in ns._thresholds:
        return
    x = np.column_stack([ns._slot_t0, ns._win_t1]).ravel()
    y = np.repeat(ns._thresholds[m], 2)
    pen = pg.mkPen(_THRESHOLD_COLOR, width=1.5 * px)
    pen.setDashPattern([6, 4])
    pi.plot(np.where(np.isfinite(x), x, np.nan), y, pen=pen, connect="finite")


def _condition_bars(strip, ns, colors: dict) -> None:
    """Each condition's spans on a strip, named, in its colour."""
    for cond, color in colors.items():
        on = np.array([c == cond for c in ns._conditions], dtype=bool)
        col = pg.mkColor(color)
        col.setAlpha(150)
        for a, z in _spans(ns._slot_t0, ns._win_t1, on):
            strip.addItem(pg.BarGraphItem(x0=[a], x1=[z], y0=[0.1], y1=[0.9], brush=col, pen=None))
            text = pg.TextItem(str(cond), color=_theme.BG, anchor=(0, 0.5))
            text.setPos(a, 0.5)
            strip.addItem(text)


def _window_at(ns, t: float) -> Optional[dict]:
    """The last window of a loaded session that ended by ``t``."""
    done = np.flatnonzero(np.isfinite(ns._win_t1) & (ns._win_t1 <= t + 1e-9))
    if not done.size:
        return None
    k = int(done[-1])
    return {
        "index": k,
        "onset": float(ns._win_t0[k]),
        "values": {m: float(v[k]) for m, v in ns._values.items()},
        "rewarded": {m: bool(r[k]) for m, r in ns._rewarded.items()},
        "thresholds": {m: float(v[k]) for m, v in ns._thresholds.items()},
        "condition": ns._conditions[k] if k < len(ns._conditions) else None,
        "paused": bool(ns._paused[k]) if k < ns._paused.size else False,
        "rejected": bool(ns._rejected[k]) if k < ns._rejected.size else False,
        "gated": bool(ns._gated[k]) if k < ns._gated.size else False,
        "artifact": bool(ns._artifact[k]) if k < ns._artifact.size else False,
        "snr": float(ns._snr[k]) if ns._snr is not None else float("nan"),
    }


def _fit(frame: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """``frame`` cropped or padded (black) to ``size`` (width, height)."""
    w, h = size
    out = np.zeros((h, w, 3), np.uint8)
    fh, fw = min(h, frame.shape[0]), min(w, frame.shape[1])
    out[:fh, :fw] = frame[:fh, :fw]
    return out


class SessionReplay(QMainWindow):
    """Scrub or play through a saved session.

    The session's features, one row each over the whole session, with the
    windows the protocol rewarded and the threshold each was judged against
    (saved from 1.4), the windows the operator paused, the
    conditions, the markers and the operator's marks and notes; its quality,
    the SNR and the windows over the artifact limit or rejected, and when a
    channel was found bad; above them, the raw signal up to the cursor, when it
    was saved, its channels chosen on a scalp map. Click or drag the cursor, or
    the slider, play at 0.5x to 8x, or step window by window; the wheel zooms
    the session and a double click shows all of it. The status bar reads out
    the window under the cursor; *Analyse window* opens its spectrum, against
    the baseline's, and its topomap, following the cursor.

    Beside them, the values the session sent to the participant's display (on
    OSC or LSL) for the window under the cursor, as bars against the threshold
    each was judged against, green when rewarded; none when the window was
    paused, gated or rejected, as none was sent. The display itself was another
    program's. Notes and marks added while replaying (:meth:`add_note`) are
    saved in the session's file, under ``"debrief"``, apart from the operator's.

    Parameters
    ----------
    fname : str | Path | dict
        The session's ``beh/<stem>_beh.json``, written by
        :meth:`mne_rt.RTStream.save`, or its content as loaded by
        :meth:`mne_rt.RTStream.load_nf_data`.
    raw : str | Path | mne.io.Raw | None
        The raw file the session saved (``save=("raw",)``), if it is not
        ``eeg/<stem>_eeg.fif`` beside ``fname``'s folder; ``None`` uses that one,
        or shows none. Another recording cannot be placed in the session's time
        and is not shown.
    baseline : str | Path | mne.io.Raw | None
        The session's baseline, drawn under the analysed window's spectrum, if
        it is not ``eeg/sub-<id>_ses-<id>_task-baseline_eeg.fif`` beside
        ``fname``'s folder; ``None`` uses that one, or draws none. Filtered as
        the session's stream filtered its windows, when it was recorded before.
    span : float
        Seconds of raw signal shown, ending at the cursor: 5, 10, 20 or 30.
    speed : float
        Playback speed: 0.5, 1, 2, 4 or 8 times real time.
    verbose : bool | str | int | None
        Control verbosity of the logging output.

    Notes
    -----
    The raw file is placed by the stream time of its first sample, saved since
    1.4.0. A file from an earlier version holds the analysed windows end to end,
    overlapping, and is not shown.

    Keys: space plays or pauses, the left and right arrows step one window,
    ``+`` and ``-`` scale the raw signal.

    .. versionadded:: 1.4.0
    """

    #: Emitted when the window is closed, *before* Qt tears down the widget.
    closed = Signal()

    def __init__(
        self,
        fname: Union[str, Path, dict],
        raw: Union[str, Path, mne.io.BaseRaw, None] = None,
        *,
        baseline: Union[str, Path, mne.io.BaseRaw, None] = None,
        span: float = 10.0,
        speed: float = 1.0,
        verbose=None,
    ) -> None:
        set_log_level(verbose)
        # Everything that can refuse, before the window exists: a half-built
        # QMainWindow left behind is torn down later, in someone else's loop.
        if float(span) not in SPANS:
            raise ValueError(f"span must be one of {SPANS}, got {span}.")
        if float(speed) not in SPEEDS:
            raise ValueError(f"speed must be one of {SPEEDS}, got {speed}.")
        if isinstance(fname, dict):
            payload, path = fname, None
        else:
            path = Path(fname)
            payload = json.loads(path.read_text())
        ns = SimpleNamespace()
        self._load_session(ns, payload)
        ns._path = path
        ns._removed: set = set()  # removed here: not brought back from the file
        self._load_raw(ns, raw if raw is not None else (_raw_beside(path) if path else None))
        if baseline is not None:
            self._load_baseline(ns, baseline, found=False)
        elif path is not None and _baseline_beside(path) is not None:
            self._load_baseline(ns, _baseline_beside(path), found=True)
        else:
            ns._baseline = None
        super().__init__()
        vars(self).update(vars(ns))
        self._span, self._speed = float(span), float(speed)
        self._t = 0.0
        self._playing = False
        self._build_ui()
        self.setWindowTitle(
            "MNE-RT — Replay" + (f": {path.name[: -len('_beh.json')]}" if path else "")
        )
        fit_to_screen(self, 1400, 860)
        self._timer = QTimer(self)
        self._timer.setInterval(int(_TICK_S * 1000))
        self._timer.timeout.connect(self._tick)
        self._psd = self._topo = None
        self._analysed: Optional[int] = None
        self._analysis_timer = QTimer(self)
        self._analysis_timer.setSingleShot(True)
        self._analysis_timer.setInterval(120)
        self._analysis_timer.timeout.connect(self._analyse_window)
        self.seek(self._t_min)

    # The session

    @staticmethod
    def _load_session(ns, payload: dict) -> None:
        meta = payload.get("meta", {})
        windows = payload.get("windows") or {}
        if not windows.get("onset"):
            raise ValueError(
                "The session has no window times (its stream had not timestamped "
                "any window), so it cannot be replayed."
            )
        data = payload.get("data", {})
        ns._mods = [m for m in meta.get("modalities", data) if m in data]
        if not ns._mods:
            raise ValueError("The session has no feature to replay.")
        ns._t0_lsl = meta.get("t0_lsl")
        onset = _floats(windows["onset"])
        n = len(onset)
        dur = _floats(windows.get("duration", [meta.get("winsize_s", np.nan)] * n))
        ns._win_t0, ns._win_t1 = onset, onset + dur
        # Each window's own stretch of time, from the previous window's end to its
        # own, where its value is drawn: windows overlap, so their full extents
        # would too. Never longer than the window (after a gap, say).
        prev = np.concatenate([[-np.inf], ns._win_t1[:-1]])
        ns._slot_t0 = np.fmax(np.nan_to_num(prev, nan=-np.inf), ns._win_t0)
        ns._values = {m: _per_window(data[m], n) for m in ns._mods}
        ns._rewarded = {}
        for m in ns._mods:
            r = data.get(f"reward_{m}")
            if r is not None:
                ns._rewarded[m] = np.nan_to_num(_per_window(r, n)) > 0
        # The level each window was judged against (saved from 1.4), NaN where none.
        ns._thresholds = {
            m: _per_window(data[f"threshold_{m}"], n)
            for m in ns._mods
            if data.get(f"threshold_{m}") is not None
        }
        ns._conditions = list(windows.get("condition") or [None] * n)
        ns._paused = _flags(windows.get("paused"), n)
        ns._rejected = _flags(windows.get("rejected"), n)
        ns._gated = _flags(windows.get("gated"), n)
        ns._artifact = _flags(windows.get("artifact"), n)
        snr = data.get("snr_db")
        ns._snr = _floats(snr)[:n] if snr is not None else None
        # A channel found bad, at the end of the window that found it.
        ns._bad_found = {}
        for ch, k in (meta.get("bad_channels_found") or {}).items():
            if 0 <= int(k) < n and np.isfinite(ns._win_t1[int(k)]):
                ns._bad_found[str(ch)] = float(ns._win_t1[int(k)])

        def _rel(times):
            return _floats(times) - ns._t0_lsl if ns._t0_lsl is not None else np.full(0, np.nan)

        markers = payload.get("markers") or {}
        ns._marker_t = _rel(markers.get("onset_lsl", []))
        names = {int(c): str(k) for k, c in (meta.get("marker_id") or {}).items()}
        ns._marker_label = [
            names.get(int(c), str(c)) for c in list(markers.get("code", []))[: ns._marker_t.size]
        ]
        op = payload.get("operator") or {}
        ns._op_t = _rel(op.get("onset_lsl", []))
        ns._op_kind = list(op.get("kind", []))[: ns._op_t.size]
        ns._op_text = list(op.get("text", []))[: ns._op_t.size]
        ns._debrief = _read_debrief(payload)
        ns._outputs = meta.get("feedback_outputs")
        ns._meta = meta
        finite = ns._win_t1[np.isfinite(ns._win_t1)]
        ns._t_min = float(np.nanmin(ns._win_t0)) if np.isfinite(ns._win_t0).any() else 0.0
        ns._t_max = float(finite.max()) if finite.size else 1.0

    @staticmethod
    def _load_raw(ns, raw) -> None:
        ns._raw = None
        if raw is None:
            return
        if not isinstance(raw, mne.io.BaseRaw):
            raw = mne.io.read_raw_fif(raw, preload=True, verbose=False)
        raw_t0 = ns._meta.get("raw_t0_lsl")
        if raw_t0 is None or ns._t0_lsl is None:
            logger.warning(
                "The session's raw file cannot be placed: it was saved before "
                "mne-rt 1.4, as the analysed windows end to end, overlapping. "
                "Replaying without it."
            )
            return
        picks = mne.pick_types(raw.info, meg=True, eeg=True, seeg=True, ecog=True, dbs=True)
        if not len(picks):
            logger.warning("The raw file has no M/EEG channel; replaying without it.")
            return
        offset = float(raw_t0) - float(ns._t0_lsl)  # its first sample's time
        # The rate its samples came at, from its first and last sample's stream
        # times: an amplifier a little off its nominal rate drifts a second an
        # hour or more from it.
        sfreq = raw.info["sfreq"]
        raw_t1 = ns._meta.get("raw_t1_lsl")
        if raw_t1 is not None and raw.n_times > 1 and float(raw_t1) > float(raw_t0):
            sfreq = (raw.n_times - 1) / (float(raw_t1) - float(raw_t0))
        # Placed by the session's own start time, so it must be the session's own
        # file: that one ends with the last window.
        end = offset + raw.n_times / sfreq
        if abs(end - ns._t_max) > 1.0:
            logger.warning(
                "The raw file ends %.1f s from the session's last window, so it is not "
                "the file the session saved; replaying without it.",
                end - ns._t_max,
            )
            return
        raw = raw.copy().pick(picks).load_data(verbose=False)
        ns._raw = raw
        ns._raw_offset = offset
        ns._raw_sf = sfreq
        ns._raw_shown = list(raw.ch_names[:_MAX_RAW_SHOWN])
        ns._raw_gain = 1.0
        types = raw.get_channel_types()
        scal = _handle_default("scalings")
        ns._raw_data = raw.get_data() * np.array([scal.get(t, 1.0) for t in types])[:, None]
        units = {_handle_default("units").get(t, "") for t in types}
        ns._raw_unit = units.pop() if len(units) == 1 else ""
        # One spacing for all: five robust standard deviations of a typical channel.
        spread = np.median(np.std(ns._raw_data, axis=1)) if ns._raw_data.size else 1.0
        ns._raw_step = 5.0 * float(spread) if spread > 0 else 1.0
        scale = raw.info["sfreq"] / sfreq  # the file's seconds are nominal ones
        ns._skips = [
            (offset + a["onset"] * scale, a["duration"] * scale)
            for a in raw.annotations
            if a["description"] == "BAD_ACQ_SKIP"
        ]

    @staticmethod
    def _load_baseline(ns, baseline, found: bool) -> None:
        """The baseline on the raw's channels, filtered as the session's windows.

        One found beside the session is used only if it is the one the session
        ran with: the file is overwritten by each baseline recorded.
        """
        from mne_rt.rt_stream import _baseline_id

        ns._baseline = None
        if ns._raw is None:
            return
        if not isinstance(baseline, mne.io.BaseRaw):
            baseline = mne.io.read_raw_fif(baseline, preload=True, verbose=False)
        want, got = ns._meta.get("baseline_id"), _baseline_id(baseline)
        if (found and (want is None or got != want)) or (got and want and got != want):
            logger.warning(
                "The baseline file is not the one this session ran with (a later baseline "
                "overwrote it); analysing without it."
            )
            return
        missing = sorted(set(ns._raw.ch_names) - set(baseline.ch_names))
        if missing or baseline.info["sfreq"] != ns._raw.info["sfreq"]:
            logger.warning(
                "The baseline does not match the session's raw (%s); analysing without it.",
                f"no {', '.join(missing[:3])}" if missing else "another rate",
            )
            return
        data = baseline.get_data(picks=ns._raw.ch_names)
        meta = ns._meta
        if not meta.get("baseline_filtered"):
            from mne_rt.rt_stream import _filter_causal, _notch_band

            bands = [tuple(meta["bandpass_hz"])] if meta.get("bandpass_hz") else []
            bands += [_notch_band(float(f)) for f in meta.get("notch_hz") or []]
            if bands:
                data = _filter_causal(data, baseline.info["sfreq"], bands)
        ns._baseline = data

    # Navigation

    @property
    def time(self) -> float:
        """The cursor's time in seconds from the first window's onset."""
        return self._t

    def seek(self, t: float) -> None:
        """Move the cursor to ``t`` seconds from the first window's onset."""
        self._t = float(np.clip(t, self._t_min, self._t_max))
        for line in self._cursors:
            line.blockSignals(True)
            line.setPos(self._t)
            line.blockSignals(False)
        self._slider.blockSignals(True)
        self._slider.setValue(int(round((self._t - self._t_min) * 1000)))
        self._slider.blockSignals(False)
        self._time_label.setText(f"{self._clock(self._t)} / {self._clock(self._t_max)}")
        self._follow()
        self._draw_raw()
        self._readout()
        self._draw_sent()
        if (self._psd is not None or self._topo is not None) and not (
            self._analysis_timer.isActive()
        ):
            self._analysis_timer.start()  # at most every 120 ms, while playing too

    def show_all(self) -> None:
        """Show the whole session, after zooming in."""
        if self._feature_plots:
            self._feature_plots[0].setXRange(self._t_min, self._t_max, padding=0.01)

    def _follow(self) -> None:
        """Keep the cursor in view when zoomed in: the view turns a page."""
        if not self._feature_plots:
            return
        x0, x1 = self._feature_plots[0].viewRange()[0]
        if x0 <= self._t <= x1:
            return
        width = x1 - x0
        start = self._t - 0.1 * width if self._t > x1 else self._t - 0.9 * width
        self._feature_plots[0].setXRange(start, start + width, padding=0)

    def play(self) -> None:
        """Play from the cursor, at the chosen speed."""
        if self._t >= self._t_max:
            self.seek(self._t_min)
        self._playing = True
        self._play.setText("⏸  Pause")
        self._timer.start()

    def pause(self) -> None:
        """Stop playing."""
        self._playing = False
        self._play.setText("▶  Play")
        self._timer.stop()

    def step(self, n: int = 1) -> None:
        """Move the cursor to the end of the window ``n`` windows on (or back)."""
        ends = self._win_t1[np.isfinite(self._win_t1)]
        if not ends.size:
            return
        if n > 0:  # the first end after the cursor is one on
            k = int(np.searchsorted(ends, self._t + 1e-6, side="right")) + n - 1
        else:  # the last end before it is one back
            k = int(np.searchsorted(ends, self._t - 1e-6, side="left")) + n
        self.seek(float(ends[int(np.clip(k, 0, ends.size - 1))]))

    def window_at(self, t: Optional[float] = None) -> Optional[dict]:
        """The last window that ended by ``t``, as the session saw it then.

        Parameters
        ----------
        t : float | None
            Seconds from the first window's onset; ``None`` for the cursor.

        Returns
        -------
        window : dict | None
            ``"index"``, ``"onset"``, ``"values"`` (by modality), ``"rewarded"``
            (by modality with a protocol), ``"thresholds"`` (by modality with a
            saved threshold, NaN where the window was not judged), ``"condition"``, ``"paused"``,
            ``"rejected"``, ``"gated"``, ``"artifact"`` and ``"snr"`` (NaN when
            not tracked); ``None`` before the first window ended.
        """
        return _window_at(self, self._t if t is None else float(t))

    def export(
        self,
        fname,
        start: Optional[float] = None,
        stop: Optional[float] = None,
        *,
        speed: Optional[float] = None,
        fps: Optional[int] = None,
        width: Optional[int] = None,
        progress=None,
    ) -> Optional[Path]:
        """Write the replay between two times to an MP4 or a GIF.

        Each frame moves the cursor on by ``speed / fps`` seconds of session,
        so the clip plays as the window would, whether or not the machine
        keeps up while writing it. The window is what is recorded, as it is
        now: its size, zoom, channels and the windows beside it are not.

        Parameters
        ----------
        fname : path-like
            Where to write: ``.mp4`` (H.264) or ``.gif``.
        start, stop : float | None
            Seconds from the first window's onset; ``None`` for the session's
            start and end.
        speed : float | None
            Seconds of session per second of clip; ``None`` for the window's.
        fps : int | None
            Frames per second of the clip; ``None`` for 30 (MP4) or 10 (GIF).
            A GIF's must divide 100: its frames last whole hundredths of a
            second.
        width : int | None
            The clip's width in pixels, scaled from the window's; ``None`` for
            the window's own, at most 1440 (a HiDPI screen's grab has twice
            its pixels), or 800 for a GIF: a GIF is several times an MP4's
            size.
        progress : callable | None
            Called with the fraction done after each frame; returning ``False``
            stops the export and deletes the file.

        Returns
        -------
        fname : Path | None
            The file written, or ``None`` if ``progress`` stopped it.

        Notes
        -----
        A GIF is for short clips: its frames are kept until it is written, so
        it takes at most 900 (90 s at 10 fps). An MP4 is written as it goes.
        """
        fname = Path(fname)
        kind = fname.suffix.lower()
        if kind not in (".mp4", ".gif"):
            raise ValueError(f"fname must end in .mp4 or .gif, got {fname.name!r}.")
        start = self._t_min if start is None else float(np.clip(start, self._t_min, self._t_max))
        stop = self._t_max if stop is None else float(np.clip(stop, self._t_min, self._t_max))
        if stop <= start:
            raise ValueError(f"stop ({stop:g}) must be after start ({start:g}).")
        speed = self._speed if speed is None else float(speed)
        fps = (30 if kind == ".mp4" else 10) if fps is None else int(fps)
        if speed <= 0 or fps <= 0 or (width is not None and width <= 0):
            raise ValueError("speed, fps and width must be positive.")
        width = width or (None if kind == ".mp4" else 800)
        # The last frame at stop, not lost to rounding (0.3 * 10 = 2.9999...).
        n = int(np.floor((stop - start) / speed * fps + 1e-9)) + 1
        if kind == ".gif":
            if 100 % fps:
                raise ValueError(
                    f"A GIF's frames last whole hundredths of a second: fps must divide 100 "
                    f"(10, 20, 25 or 50), got {fps}."
                )
            if n > _GIF_MAX_FRAMES:
                raise ValueError(
                    f"A GIF of {n} frames is too long to hold (at most {_GIF_MAX_FRAMES}): "
                    "export a shorter span, at a higher speed, or an .mp4."
                )
        was, view = self._t, self._feature_plots[0].viewRange()[0] if self._feature_plots else None
        self.pause()
        write, close = self._clip_writer(fname, kind, fps)
        done = False
        try:
            for k in range(n):
                self.seek(min(start + k * speed / fps, stop))
                write(self._frame(width))
                if progress is not None and progress((k + 1) / n) is False:
                    return None
            done = True
        finally:
            close()
            if not done:
                fname.unlink(missing_ok=True)
            self.seek(was)
            if view is not None:
                self._feature_plots[0].setXRange(*view, padding=0)
        logger.info("Replay: %d frames (%.1f s of session) written to %s", n, stop - start, fname)
        return fname

    def _frame(self, width: Optional[int]) -> np.ndarray:
        """The window as it is drawn, an RGB array with an even height and width."""
        from qtpy.QtGui import QImage
        from qtpy.QtWidgets import QApplication

        QApplication.processEvents()  # the views laid out at the new cursor
        img = self.grab().toImage()
        width = width or min(img.width(), 1440)
        if img.width() != width:
            img = img.scaledToWidth(int(width), Qt.TransformationMode.SmoothTransformation)
        img = img.convertToFormat(QImage.Format.Format_RGB888)
        w, h = img.width(), img.height()
        ptr = img.constBits()
        if hasattr(ptr, "setsize"):  # PyQt's pointer; PySide gives a memoryview
            ptr.setsize(img.sizeInBytes())
        rows = np.frombuffer(ptr, np.uint8, count=img.sizeInBytes()).reshape(h, img.bytesPerLine())
        frame = rows[:, : w * 3].reshape(h, w, 3)
        return frame[: h // 2 * 2, : w // 2 * 2].copy()  # H.264 needs even sides

    @staticmethod
    def _clip_writer(fname: Path, kind: str, fps: int):
        """``write(frame)`` and ``close()`` for an MP4 or a GIF."""
        if kind == ".mp4":
            import imageio_ffmpeg

            state = {}

            def write(frame):
                if "gen" not in state:
                    h, w = frame.shape[:2]
                    state["size"] = (w, h)
                    state["gen"] = imageio_ffmpeg.write_frames(
                        str(fname),
                        (w, h),
                        fps=fps,
                        codec="libx264",
                        quality=None,
                        macro_block_size=2,
                        ffmpeg_log_level="error",
                        output_params=["-crf", "26", "-movflags", "+faststart"],
                    )
                    state["gen"].send(None)
                h, w = frame.shape[:2]
                if (w, h) != state["size"]:  # the window was resized: ffmpeg's input is one size
                    frame = _fit(frame, state["size"])
                state["gen"].send(frame.tobytes())

            def close():
                if "gen" in state:
                    state["gen"].close()

            return write, close
        from PIL import Image

        frames = []

        def write(frame):
            # Quantised now: a palette image is a third of the RGB frame.
            frames.append(Image.fromarray(frame).quantize(256, dither=Image.Dither.NONE))

        def close():
            if frames:
                frames[0].save(
                    fname,
                    save_all=True,
                    append_images=frames[1:],
                    duration=1000 // fps,
                    loop=0,
                    optimize=False,
                )

        return write, close

    def _export_dialog(self) -> None:
        from qtpy.QtWidgets import QFileDialog, QProgressDialog

        x0, x1 = (
            self._feature_plots[0].viewRange()[0]
            if self._feature_plots
            else (self._t_min, self._t_max)
        )
        x0, x1 = max(x0, self._t_min), min(x1, self._t_max)
        stem = self._path.stem if self._path is not None else "session"
        default = str(Path.home() / f"{stem}_{x0:.0f}-{x1:.0f}s.mp4")
        fname, _ = QFileDialog.getSaveFileName(
            self, "Export clip", default, "MP4 video (*.mp4);;GIF animation (*.gif)"
        )
        if not fname:
            return
        dialog = QProgressDialog("Writing the clip…", "Cancel", 0, 1000, self)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)

        def progress(frac):
            dialog.setValue(int(frac * 1000))
            return not dialog.wasCanceled()

        try:
            out = self.export(fname, x0, x1, progress=progress)
        except (OSError, ValueError, RuntimeError) as err:
            logger.warning("Replay: the clip could not be written (%s).", err)
            self.statusBar().showMessage(f"Clip not written: {err}", 10000)
            return
        finally:
            dialog.close()
        if out is not None:
            self.statusBar().showMessage(f"Clip written: {Path(out).name}", 5000)

    def _tick(self) -> None:
        t = self._t + _TICK_S * self._speed
        if t >= self._t_max:
            self.seek(self._t_max)
            self.pause()
            return
        self.seek(t)

    @staticmethod
    def _clock(t: float) -> str:
        m, s = divmod(max(0.0, t), 60.0)
        return f"{int(m):02d}:{s:04.1f}"

    # Drawing

    def _draw_raw(self) -> None:
        if self._raw is None:
            return
        sf = self._raw_sf
        a, b = self._t - self._span, self._t
        i0 = int(np.clip(np.floor((a - self._raw_offset) * sf), 0, self._raw_data.shape[1]))
        i1 = int(np.clip(np.ceil((b - self._raw_offset) * sf) + 1, 0, self._raw_data.shape[1]))
        x = self._raw_offset + np.arange(i0, i1) / sf
        rows = [self._raw.ch_names.index(ch) for ch in self._raw_shown]
        y = self._raw_data[rows, i0:i1] * self._raw_gain
        if x.size:
            x, y = peak_decimate(x, y, max(200, self._raw_view.width()))
        for k, (ch, curve) in enumerate(zip(self._raw_shown, self._raw_curves)):
            curve.setData(x, y[k] - k * self._raw_step if x.size else [])
            # Red from the window that found it bad on.
            bad = ch in self._bad_found and self._t >= self._bad_found[ch]
            if getattr(curve, "_bad", None) != bad:
                curve.setPen(self._bad_pen if bad else self._raw_pen)
                curve._bad = bad
        self._raw_plot.setXRange(a, b, padding=0)
        w = self.window_at()
        self._raw_window.setVisible(w is not None)
        if w is not None:
            k = w["index"]
            self._raw_window.setRegion((self._win_t0[k], self._win_t1[k]))
        for region, (start, dur) in zip(self._skip_regions, self._skips):
            region.setVisible(start + dur > a and start < b)

    def _readout(self) -> None:
        w = self.window_at()
        if w is None:
            self._status.showMessage("Before the first window.")
            return
        parts = [f"Window {w['index'] + 1} at {self._clock(w['onset'])}"]
        for m, v in w["values"].items():
            text = f"{_label_for(m)}: {v:.4g}" if np.isfinite(v) else f"{_label_for(m)}: —"
            thr = w["thresholds"].get(m, float("nan"))
            if np.isfinite(thr):
                text += f" (threshold {thr:.4g})"
            if w["rewarded"].get(m):
                text += ", rewarded"
            parts.append(text)
        if np.isfinite(w["snr"]):
            parts.append(f"SNR {w['snr']:.1f} dB")
        if w["condition"] is not None:
            parts.append(f"condition {w['condition']}")
        flags = (
            ("paused", "paused"),
            ("rejected", "rejected"),
            ("gated", "gated"),
            ("artifact", "over the artifact limit"),
        )
        for key, text in flags:
            if w[key]:
                parts.append(text)
        self._status.showMessage("  |  ".join(parts))

    def _build_ui(self) -> None:
        self.setStyleSheet(_panel.QSS)
        central = QWidget(self)
        lay = QVBoxLayout(central)
        lay.setContentsMargins(6, 6, 6, 6)
        self.setCentralWidget(central)
        px = _theme.pixel_ratio(self)
        self._cursors: list[pg.InfiniteLine] = []
        self._raw_curves: list = []
        self._skip_regions: list = []
        if self._raw is not None:
            lay.addWidget(self._build_raw(central, px), stretch=3)

        feats = pg.GraphicsLayoutWidget(central)
        feats.setBackground(_theme.BG)
        self._feats = feats
        self._feature_plots: list = []
        row = 0
        if any(c is not None for c in self._conditions):
            self._condition_strip(feats, row)
            row += 1
        if self._artifact.any() or self._rejected.any() or self._bad_found:
            self._quality_strip(feats, row)
            row += 1
        rows = [(m, _label_for(m), self._values[m]) for m in self._mods]
        if self._snr is not None:
            rows.append((None, "SNR (dB)", self._snr))
        for k, (m, label, values) in enumerate(rows):
            last = k == len(rows) - 1
            color = _COLORS[k % len(_COLORS)] if m is not None else _theme.FG
            self._feature_row(feats, row + k, m, label, values, color, px, last)
        feats.scene().sigMouseClicked.connect(self._clicked)
        middle = QWidget(central)
        side_by_side = QHBoxLayout(middle)
        side_by_side.setContentsMargins(0, 0, 0, 0)
        side_by_side.addWidget(feats, stretch=1)
        side_by_side.addWidget(self._build_side(middle, px))
        lay.addWidget(middle, stretch=2 + len(rows))
        self._draw_debrief()

        bar = QWidget(self)
        controls = QHBoxLayout(bar)
        controls.setContentsMargins(0, 4, 0, 0)
        back = QPushButton("◀", bar)
        back.setToolTip("Back one window (←)")
        back.clicked.connect(lambda: self.step(-1))
        self._play = QPushButton("▶  Play", bar)
        self._play.setToolTip("Play or pause (space)")
        self._play.clicked.connect(self._toggle)
        fwd = QPushButton("▶|", bar)
        fwd.setToolTip("On one window (→)")
        fwd.clicked.connect(lambda: self.step(1))
        for w in (back, self._play, fwd):
            controls.addWidget(w)
        self._slider = QSlider(Qt.Orientation.Horizontal, bar)
        self._slider.setRange(0, int(round((self._t_max - self._t_min) * 1000)))
        self._slider.valueChanged.connect(lambda v: self.seek(self._t_min + v / 1000.0))
        controls.addWidget(self._slider, stretch=1)
        self._time_label = QLabel(bar)
        controls.addWidget(self._time_label)
        whole = QPushButton("Whole session", bar)
        whole.setToolTip("Zoom out to the whole session (or double-click the plots)")
        whole.clicked.connect(self.show_all)
        controls.addWidget(whole)
        controls.addWidget(_panel.key_label("Speed", bar))
        self._speed_box = QComboBox(bar)
        self._speed_box.addItems([f"{s:g}x" for s in SPEEDS])
        self._speed_box.setCurrentIndex(SPEEDS.index(self._speed))
        self._speed_box.currentIndexChanged.connect(lambda i: setattr(self, "_speed", SPEEDS[i]))
        controls.addWidget(self._speed_box)
        self._analyse = QPushButton("Analyse window", bar)
        self._analyse.setCheckable(True)
        self._analyse.setEnabled(self._raw is not None)
        self._analyse.setToolTip(
            "The spectrum of the window under the cursor, against the baseline's, and its topomap"
            if self._raw is not None
            else 'Needs the session\'s raw file (save=("raw",))'
        )
        self._analyse.toggled.connect(self._set_analysis)
        controls.addWidget(self._analyse)
        export = QPushButton("Export clip", bar)
        export.setToolTip(
            "The part of the session in view, as an MP4 or a GIF, at the chosen speed"
        )
        export.clicked.connect(self._export_dialog)
        controls.addWidget(export)
        if self._raw is not None:
            controls.addWidget(_panel.key_label("Raw span", bar))
            self._span_box = QComboBox(bar)
            self._span_box.addItems([f"{s:g} s" for s in SPANS])
            self._span_box.setCurrentIndex(SPANS.index(self._span))
            self._span_box.currentIndexChanged.connect(self._set_span)
            controls.addWidget(self._span_box)
        lay.addWidget(bar)

        self._status = QStatusBar(self)
        self.setStatusBar(self._status)
        # The keys are the window's: a focused button, slider or plot would take
        # space and the arrows first.
        for child in self.findChildren(QWidget):
            child.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._note_edit.setFocusPolicy(Qt.FocusPolicy.ClickFocus)  # typed into

    def _build_raw(self, parent, px: float) -> QWidget:
        """The raw plot, and beside it the channels shown and their scale."""
        top = QWidget(parent)
        row = QHBoxLayout(top)
        row.setContentsMargins(0, 0, 0, 0)
        self._raw_view = pg.GraphicsLayoutWidget(top)
        self._raw_view.setBackground(_theme.BG)
        self._raw_plot = self._raw_view.addPlot()
        _theme.style_axes(self._raw_plot, px)
        self._raw_plot.setMouseEnabled(x=False, y=False)
        self._raw_plot.hideButtons()
        _theme.axis_label(self._raw_plot, "bottom", "Session", units="s")
        self._raw_pen = pg.mkPen(_theme.FG, width=1)
        self._bad_pen = pg.mkPen(_REJECTED_COLOR, width=1)
        self._raw_window = pg.LinearRegionItem(movable=False, brush=pg.mkBrush(255, 255, 255, 18))
        self._raw_window.setZValue(-12)
        for line in self._raw_window.lines:
            line.setPen(pg.mkPen(255, 255, 255, 70))
        self._raw_plot.addItem(self._raw_window)
        for start, dur in self._skips:
            region = pg.LinearRegionItem(
                (start, start + dur), movable=False, brush=pg.mkBrush(90, 90, 120, 90)
            )
            region.setZValue(-10)
            self._raw_plot.addItem(region)
            self._skip_regions.append(region)
        self._set_raw_title()
        row.addWidget(self._raw_view, stretch=1)

        panel = QWidget(top)
        panel.setFixedWidth(220)
        side = QVBoxLayout(panel)
        side.setContentsMargins(4, 0, 0, 0)
        box = _panel.group(side, "Channels")
        names = list(self._raw.ch_names)
        self._selector = SensorSelector(
            names,
            sensor_positions(names, self._raw.info),
            self._raw_shown,
            min_selected=1,
            size=190,
            background=_theme.BG,
            outline=_theme.DIM,
            accent=_panel.ACCENT,
            hint="click: show or hide",
            hint_color=_panel.HINT,
        )
        self._selector.set_bads(self._bad_found)
        self._selector.selectionChanged.connect(self.set_raw_channels)
        box.addWidget(self._selector, alignment=Qt.AlignmentFlag.AlignHCenter)
        show_all = QPushButton(f"All {len(names)}", panel)
        show_all.clicked.connect(lambda: self.set_raw_channels(names))
        box.addWidget(show_all)
        box = _panel.group(side, "Scale")
        w, r = _panel.row(panel)
        smaller = QPushButton("−", w)
        smaller.setToolTip("Smaller (-)")
        smaller.clicked.connect(lambda: self.scale_raw(0.5))
        self._gain_label = _panel.value_label("×1", w)
        larger = QPushButton("+", w)
        larger.setToolTip("Larger (+)")
        larger.clicked.connect(lambda: self.scale_raw(2.0))
        for item in (smaller, self._gain_label, larger):
            r.addWidget(item)
        box.addWidget(w)
        side.addStretch(1)
        row.addWidget(panel)
        self._draw_raw_channels()
        return top

    def set_raw_channels(self, channels) -> None:
        """Show these raw channels, in the recording's order.

        Parameters
        ----------
        channels : list of str
            Channels of the raw file; at least one.
        """
        if self._raw is None:
            return
        wanted = set(channels)
        shown = [ch for ch in self._raw.ch_names if ch in wanted]
        if not shown:
            raise ValueError("Show at least one raw channel.")
        self._raw_shown = shown
        self._selector.set_selected(shown)
        self._draw_raw_channels()
        self._draw_raw()

    def scale_raw(self, factor: float) -> None:
        """Multiply the raw signal's amplitude on screen by ``factor``."""
        if self._raw is None:
            return
        self._raw_gain = float(np.clip(self._raw_gain * factor, 1 / 64, 64))
        self._gain_label.setText(f"×{self._raw_gain:g}")
        self._draw_raw()

    def _draw_raw_channels(self) -> None:
        for curve in self._raw_curves:
            self._raw_plot.removeItem(curve)
        self._raw_curves = [self._raw_plot.plot(pen=self._raw_pen) for _ in self._raw_shown]
        self._raw_plot.getAxis("left").setTicks(
            [[(-k * self._raw_step, ch) for k, ch in enumerate(self._raw_shown)]]
        )
        n = len(self._raw_shown)
        self._raw_plot.setYRange(-(n - 0.5) * self._raw_step, 0.5 * self._raw_step, padding=0)

    def _set_raw_title(self) -> None:
        self._raw_plot.setTitle(
            f"Raw signal, the {self._span:g} s up to the cursor"
            + (f" ({self._raw_unit})" if self._raw_unit else ""),
            color=_theme.LABEL_TEXT,
            size=f"{_theme.LABEL_PT}pt",
        )

    def _session_axis(self, plot) -> None:
        """Zoom and pan in time only, within the session, all rows together."""
        plot.setMouseEnabled(x=True, y=False)
        plot.hideButtons()
        plot.getViewBox().setMenuEnabled(False)
        pad = 0.01 * (self._t_max - self._t_min)
        win = float(np.nanmedian(self._win_t1 - self._win_t0))
        plot.setLimits(
            xMin=self._t_min - pad,
            xMax=self._t_max + pad,
            minXRange=max(2 * win, 1.0) if np.isfinite(win) else 1.0,
        )
        plot.setXRange(self._t_min, self._t_max, padding=0.01)
        if self._feature_plots:
            plot.setXLink(self._feature_plots[0])
        self._feature_plots.append(plot)

    def _strip(self, layout, row: int, label: str):
        """A thin band on the session axis, named on the left."""
        strip = layout.addPlot(row=row, col=0)
        strip.hideAxis("bottom")
        axis = strip.getAxis("left")
        axis.setWidth(110)
        axis.setTicks([[(0.5, label)]])
        axis.setPen(pg.mkPen(None))
        axis.setTextPen(pg.mkPen(_theme.TICK_TEXT))
        strip.setYRange(0, 1, padding=0)
        layout.ci.layout.setRowFixedHeight(row, _STRIP_PX * _theme.pixel_ratio(self))
        self._session_axis(strip)
        return strip

    def _bars(self, strip, on, color: str, name: Optional[str] = None) -> None:
        col = pg.mkColor(color)
        col.setAlpha(150)
        for a, z in _spans(self._slot_t0, self._win_t1, on):
            strip.addItem(pg.BarGraphItem(x0=[a], x1=[z], y0=[0.1], y1=[0.9], brush=col, pen=None))
            if name is not None:
                text = pg.TextItem(name, color=_theme.BG, anchor=(0, 0.5))
                text.setPos(a, 0.5)
                strip.addItem(text)

    def _condition_strip(self, layout, row: int) -> None:
        """Each condition's spans, named."""
        strip = self._strip(layout, row, "Condition")
        names = list(dict.fromkeys(c for c in self._conditions if c is not None))
        _condition_bars(
            strip, self, {c: _theme.SERIES[k % len(_theme.SERIES)] for k, c in enumerate(names)}
        )

    def _quality_strip(self, layout, row: int) -> None:
        """Windows over the artifact limit, rejected windows, channels found bad."""
        strip = self._strip(layout, row, "Quality")
        self._bars(strip, self._artifact & ~self._rejected, _ARTIFACT_COLOR)
        self._bars(strip, self._rejected, _REJECTED_COLOR)
        found: dict[float, list[str]] = {}
        for ch, t in self._bad_found.items():
            found.setdefault(t, []).append(ch)
        for t, chs in found.items():
            strip.addItem(
                pg.InfiniteLine(
                    t,
                    pen=pg.mkPen(_REJECTED_COLOR, width=1.5),
                    label=f"{', '.join(chs)} bad",
                    labelOpts={"position": 0.5, "color": _REJECTED_COLOR, "anchors": [(0, 0.5)]},
                )
            )
        tips = []
        if self._artifact.any():
            tips.append("amber: over the artifact limit")
        if self._rejected.any():
            tips.append("red: rejected")
        if self._bad_found:
            tips.append("line: a channel found bad")
        strip.setToolTip("; ".join(tips))

    def _feature_row(self, layout, row, m, label, values, color, px, last) -> None:
        """One feature (or the SNR) over the session, with its rewards and events."""
        pi = layout.addPlot(row=row, col=0)
        _theme.style_axes(pi, px, values=last)
        _theme.axis_label(pi, "left", label, color=color)
        pi.getAxis("left").setWidth(110)
        if last:
            _theme.axis_label(pi, "bottom", "Session", units="s")
        else:
            pi.getAxis("bottom").setHeight(0)
        pi.setAutoVisible(y=True)  # the values in view set the scale when zoomed
        _reward_spans(pi, self, m)
        _paused_spans(pi, self)
        _threshold_steps(pi, self, m, px)
        pi.plot(self._win_t1, values, pen=pg.mkPen(color, width=2 * px), connect="finite")
        for t, name in zip(self._marker_t, self._marker_label):
            pi.addItem(
                pg.InfiniteLine(
                    t,
                    pen=pg.mkPen(_MARKER_COLOR, width=1, style=Qt.PenStyle.DotLine),
                    label=name if m == self._mods[0] else None,
                    labelOpts={"position": 0.92, "color": _MARKER_COLOR},
                )
            )
        for t, kind, text in zip(self._op_t, self._op_kind, self._op_text):
            if kind not in ("mark", "note"):
                continue
            pi.addItem(
                pg.InfiniteLine(
                    t,
                    pen=pg.mkPen(_OPERATOR_COLOR, width=1.5, style=Qt.PenStyle.DashLine),
                    label=(text or kind)[:24] if m == self._mods[0] else None,
                    labelOpts={"position": 0.8, "color": _OPERATOR_COLOR},
                )
            )
        cursor = pg.InfiniteLine(self._t_min, movable=True, pen=pg.mkPen("#ffffff", width=2))
        cursor.sigPositionChanged.connect(lambda line: self.seek(line.value()))
        pi.addItem(cursor)
        self._cursors.append(cursor)
        self._session_axis(pi)

    def _clicked(self, event) -> None:
        """A click on the session moves the cursor there; a double click zooms out."""
        self._note_edit.clearFocus()  # the keys play and step again
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if event.double():
            self.show_all()
            return
        pos = event.scenePos()
        for plot in self._feature_plots:
            vb = plot.getViewBox()
            if vb.sceneBoundingRect().contains(pos):
                self.seek(vb.mapSceneToView(pos).x())
                return

    def _set_span(self, index: int) -> None:
        self._span = SPANS[index]
        self._set_raw_title()
        self._draw_raw()

    def _toggle(self) -> None:
        self.pause() if self._playing else self.play()

    def keyPressEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        key = event.key()
        if key == Qt.Key.Key_Space:
            self._toggle()
        elif key == Qt.Key.Key_Left:
            self.step(-1)
        elif key == Qt.Key.Key_Right:
            self.step(1)
        elif key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.scale_raw(2.0)
        elif key == Qt.Key.Key_Minus:
            self.scale_raw(0.5)
        elif key == Qt.Key.Key_Escape:
            self._note_edit.clearFocus()
        else:
            super().keyPressEvent(event)

    # What the participant's display was sent

    def _build_side(self, parent, px: float) -> QWidget:
        side = QWidget(parent)
        per_row = min(3, len(self._mods))  # more modalities wrap onto rows
        side.setFixedWidth(max(260, 40 + 130 * per_row))
        col = QVBoxLayout(side)
        col.setContentsMargins(4, 0, 0, 0)
        title = "Sent to the display" if self._outputs else "Feedback values"
        sent = _panel.group(col, title)
        view = pg.GraphicsLayoutWidget(side)
        view.setBackground(_theme.BG)
        self._sent_bars: dict = {}
        for k, m in enumerate(self._mods):
            pi = view.addPlot(row=k // per_row, col=k % per_row)
            # Each its own axis: the modalities are on scales of their own.
            _theme.style_axes(pi, px, values=False)
            pi.getAxis("left").setWidth(44)
            pi.setMouseEnabled(x=False, y=False)
            pi.hideButtons()
            pi.setTitle(_label_for(m), color=_COLORS[k % len(_COLORS)], size="9pt")
            vals = np.r_[self._values[m], self._thresholds.get(m, []), 0.0]
            vals = vals[np.isfinite(vals)]
            lo, hi = float(vals.min()), float(vals.max())
            pad = 0.08 * ((hi - lo) or 1.0)
            # The session's whole range: a bar's height reads the same all along.
            pi.setYRange(lo - pad, hi + pad, padding=0)
            pi.setXRange(-0.6, 0.6, padding=0)
            bar = pg.BarGraphItem(x=[0.0], height=[0.0], width=0.7, brush=_NOT_SENT_COLOR)
            pi.addItem(bar)
            thr = pg.InfiniteLine(
                angle=0, pen=pg.mkPen(_THRESHOLD_COLOR, width=2 * px, style=Qt.PenStyle.DashLine)
            )
            thr.setVisible(False)
            pi.addItem(thr)
            text = pg.TextItem("", color=_theme.LABEL_TEXT, anchor=(0.5, 0.0))
            text.setPos(0.0, hi + pad)
            pi.addItem(text)
            self._sent_bars[m] = (bar, thr, text)
        view.setMinimumHeight(160 * (1 + (len(self._mods) - 1) // per_row))
        sent.addWidget(view, stretch=1)
        self._sent_note = QLabel("", side)
        self._sent_note.setWordWrap(True)
        sent.addWidget(self._sent_note)

        notes = _panel.group(col, "Debrief notes")
        self._note_edit = QLineEdit(side)
        self._note_edit.setPlaceholderText("A note at the cursor")
        self._note_edit.returnPressed.connect(self._add_typed_note)
        notes.addWidget(self._note_edit)
        buttons, blay = _panel.row(side)
        add = QPushButton("Add note", side)
        add.clicked.connect(self._add_typed_note)
        mark = QPushButton("Mark", side)
        mark.setToolTip("A mark at the cursor, with no text")
        mark.clicked.connect(lambda: (self._note_edit.clearFocus(), self.add_note("")))
        remove = QPushButton("Remove", side)
        remove.clicked.connect(lambda: (self._note_edit.clearFocus(), self._remove_selected()))
        for b in (add, mark, remove):
            blay.addWidget(b)
        notes.addWidget(buttons)
        self._note_list = QListWidget(side)
        self._note_list.itemDoubleClicked.connect(
            lambda item: self.seek(self._debrief[self._note_list.row(item)]["onset"])
        )
        notes.addWidget(self._note_list, stretch=1)
        self._note_hint = QLabel(
            "Saved in the session's file." if self._path else "Not saved: no session file.", side
        )
        self._note_hint.setWordWrap(True)
        self._note_hint.setStyleSheet(f"color:{_panel.HINT}; font-size:10px;")
        notes.addWidget(self._note_hint)
        return side

    def _draw_sent(self) -> None:
        w = self.window_at()
        sent = w is not None and not (w["paused"] or w["gated"] or w["rejected"])
        for m, (bar, thr, text) in self._sent_bars.items():
            v = w["values"][m] if w is not None else float("nan")
            on = bool(sent and np.isfinite(v))
            color = _REWARD_COLOR if (on and w["rewarded"].get(m)) else None
            brush = pg.mkBrush(*color) if color else _COLORS[self._mods.index(m) % len(_COLORS)]
            bar.setOpts(height=[v if on else 0.0], brush=brush if on else _NOT_SENT_COLOR)
            t = w["thresholds"].get(m, float("nan")) if w is not None else float("nan")
            thr.setVisible(bool(on and np.isfinite(t)))
            if np.isfinite(t):
                thr.setPos(t)
            text.setText(f"{v:.3g}" if on else "—")
        if w is None:
            why = "Before the first window."
        elif w["paused"]:
            why = "Paused by the operator: nothing sent."
        elif w["gated"]:
            why = "Outside the feedback conditions: nothing sent."
        elif w["rejected"]:
            why = "Rejected as an artifact: nothing sent."
        else:
            why = f"Window {w['index'] + 1}" + (", rewarded" if any(w["rewarded"].values()) else "")
        if self._outputs == []:
            why += ". The session had no OSC or LSL output: no display got these."
        self._sent_note.setText(why)

    # Debrief notes

    @property
    def debrief(self) -> list[dict]:
        """The notes and marks added while replaying, oldest first.

        Each is a dict: ``"onset"`` (seconds, as the windows' onsets),
        ``"kind"`` (``"note"`` or ``"mark"``), ``"text"`` and ``"written"`` (when
        it was added, ISO 8601).
        """
        return [dict(d) for d in self._debrief]

    def add_note(self, text: str, t: Optional[float] = None) -> None:
        """Add a note at ``t`` (the cursor if ``None``); no text makes a mark.

        Saved at once in the session's file, under ``"debrief"``, when the
        replay was opened from one.

        Parameters
        ----------
        text : str
            The note.
        t : float | None
            Seconds from the first window's onset; ``None`` for the cursor.
        """
        text = str(text).strip()
        t = self._t if t is None else float(t)
        if not np.isfinite(t):
            raise ValueError(f"t must be a finite time, got {t}.")
        t = float(np.clip(t, self._t_min, self._t_max))
        self._debrief.append(
            {
                "onset": round(t, 3),
                "kind": "note" if text else "mark",
                "text": text,
                "written": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
            }
        )
        self._debrief.sort(key=lambda d: d["onset"])
        self._debrief_changed()

    def remove_note(self, index: int) -> None:
        """Remove the note at ``index`` in :attr:`debrief`, and from the file."""
        self._removed.add(_note_key(self._debrief.pop(index)))
        self._debrief_changed()

    def _add_typed_note(self) -> None:
        self.add_note(self._note_edit.text())
        self._note_edit.clear()
        self._note_edit.clearFocus()  # space and the arrows play and step again

    def _remove_selected(self) -> None:
        row = self._note_list.currentRow()
        if 0 <= row < len(self._debrief):
            self.remove_note(row)

    def _debrief_changed(self) -> None:
        if self._path is not None:
            self._save_debrief()
        self._draw_debrief()

    def _save_debrief(self) -> None:
        tmp = self._path.with_name(self._path.name + ".tmp")
        try:
            # Read again: another replay of this session may have added notes,
            # kept unless removed here.
            payload = json.loads(self._path.read_text())
            mine = {_note_key(d) for d in self._debrief}
            for d in _read_debrief(payload):
                key = _note_key(d)
                if key not in mine and key not in self._removed:
                    self._debrief.append(d)
                    mine.add(key)
            self._debrief.sort(key=lambda d: d["onset"])
            payload["debrief"] = {
                key: [d[key] for d in self._debrief] for key in ("onset", "kind", "text", "written")
            }
            # Written beside it and moved over it: a crash mid-write leaves the
            # session's file whole.
            tmp.write_text(json.dumps(payload, indent=2))
            os.replace(tmp, self._path)
        except (OSError, ValueError) as err:
            tmp.unlink(missing_ok=True)
            logger.warning("Debrief: could not save in %s (%s).", self._path.name, err)
            self._note_hint.setText(f"Not saved: {err}. The notes stay in this window.")
            return
        self._note_hint.setText("Saved in the session's file.")
        logger.info("Debrief: %d note(s) saved in %s", len(self._debrief), self._path.name)

    def _draw_debrief(self) -> None:
        for pi, line in getattr(self, "_debrief_lines", []):
            pi.removeItem(line)
        self._debrief_lines = []
        first = self._feature_plots[-len(self._mods) - (self._snr is not None)]
        for d in self._debrief:
            for pi in self._feature_plots:
                line = pg.InfiniteLine(
                    d["onset"],
                    pen=pg.mkPen(_DEBRIEF_COLOR, width=1.5, style=Qt.PenStyle.DashDotLine),
                    label=(d["text"] or "mark")[:24] if pi is first else None,
                    labelOpts={"position": 0.65, "color": _DEBRIEF_COLOR},
                )
                pi.addItem(line)
                self._debrief_lines.append((pi, line))
        self._note_list.clear()
        for d in self._debrief:
            self._note_list.addItem(f"{self._clock(d['onset'])}  {d['text'] or '(mark)'}")

    # The window under the cursor, analysed

    def _set_analysis(self, on: bool) -> None:
        if not on:
            for w in (self._psd, self._topo):
                if w is not None:
                    w.close()
            self._psd = self._topo = None
            return
        from mne_rt.viz.psd_plot import PSDPlot
        from mne_rt.viz.topomap_plot import TopomapPlot

        info = self._raw.info
        self._psd = PSDPlot(info, display_smoothing=1.0)
        if self._baseline is not None:
            n = int(round(float(self._meta.get("winsize_s") or 1.0) * info["sfreq"]))
            self._psd.set_baseline(self._baseline, n_times=n)
        # Dropped after Qt finished closing it, not inside its closeEvent: the last
        # reference gone there would delete the widget mid-close.
        self._psd.closed.connect(
            lambda: QTimer.singleShot(0, lambda: self._analysis_closed("_psd"))
        )
        self._psd.show()
        locs = np.array([ch["loc"][:3] for ch in info["chs"]])
        if np.any(np.isfinite(locs).all(axis=1) & (np.abs(locs).sum(axis=1) > 0)):
            self._topo = TopomapPlot(info, info["sfreq"])
            self._topo.closed.connect(
                lambda: QTimer.singleShot(0, lambda: self._analysis_closed("_topo"))
            )
            self._topo.show()
        self._analysed = None
        self._analyse_window()

    def _analysis_closed(self, which: str) -> None:
        view = getattr(self, which)
        if view is not None and view.isVisible():  # reopened since
            return
        setattr(self, which, None)
        if self._psd is None and self._topo is None:
            self._analyse.blockSignals(True)
            self._analyse.setChecked(False)
            self._analyse.blockSignals(False)

    def _analyse_window(self) -> None:
        """Push the raw of the window under the cursor, when it changed."""
        w = self.window_at()
        if w is None or w["index"] == self._analysed:
            return
        k = w["index"]
        sf = self._raw_sf
        i0 = int(round((self._win_t0[k] - self._raw_offset) * sf))
        i1 = int(round((self._win_t1[k] - self._raw_offset) * sf))
        self._analysed = k
        title = f"window {k + 1} at {self._clock(self._win_t0[k])}"
        if i0 < 0 or i1 > self._raw.n_times or i1 - i0 < 2:
            # Not left showing the previous window under this one's name.
            for view, name in ((self._psd, "Power spectrum"), (self._topo, "Topomap")):
                if view is not None:
                    view.setWindowTitle(f"MNE-RT — {name}, {title}: outside the saved raw")
            self._status.showMessage(f"Window {k + 1} is outside the saved raw.")
            return
        data = self._raw.get_data(start=i0, stop=i1)
        for view, name in ((self._psd, "Power spectrum"), (self._topo, "Topomap")):
            if view is not None:
                view.push(data)
                view.setWindowTitle(f"MNE-RT — {name}, {title}")

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self._timer.stop()
        self._analysis_timer.stop()
        self._set_analysis(False)
        self.closed.emit()
        super().closeEvent(event)
