"""ModalityMixin — real-time feature extraction for all modalities.

Mixed into :class:`RTStream`. Assumes the following attributes exist on
``self`` at call time:

- ``rec_info``      — MNE :class:`~mne.Info`
- ``data_type``     — ``"eeg"`` | ``"meg"``
- ``_sfreq``        — sampling frequency (Hz)
- ``winsize``       — analysis window length (s)
- ``picks``         — channel selection (may be ``None``)
- ``params``        — current modality parameter dict (set before each prep call)
- ``subject_fs_id`` — FreeSurfer subject identifier
- ``subjects_fs_dir``
- ``subject_dir``   — :class:`~pathlib.Path` to subject data folder
- ``visit``         — visit number
- ``raw_baseline``  — baseline :class:`~mne.io.RawArray` (source modalities)
- ``fwd``, ``noise_cov`` — forward solution / covariance (LCMV)
- ``_prepare_raw_array(data)`` — wraps data in ``RawArray``, applies EEG ref if needed

New modalities added:
- ``erd_ers``          — event-related desynchronisation/synchronisation (%)
- ``laterality``       — inter-hemispheric power asymmetry index
- ``hjorth``           — Hjorth complexity, or mobility in Hz (no FFT)
- ``spectral_centroid``— frequency-weighted centre-of-mass of the PSD within a band
- ``decode``           — fitted :class:`~mne_rt.RTDecode` classifier queried
  once per window (``self.decoder``, set via
  :meth:`~mne_rt.RTStream.set_decoder`)
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional
from warnings import warn

import mne
import numpy as np
from mne import read_labels_from_annot
from mne.beamformer import apply_lcmv_raw, make_lcmv
from mne.minimum_norm import apply_inverse_raw, read_inverse_operator
from mne_connectivity import spectral_connectivity_time
from mne_features.univariate import (
    compute_app_entropy,
    compute_samp_entropy,
    compute_spect_entropy,
    compute_svd_entropy,
)
from scipy.optimize import curve_fit
from scipy.signal import butter, sosfiltfilt, welch

from mne_rt._logging import logger
from mne_rt._modality import Modality, register_modality
from mne_rt.source import SourceModel, _roi_sides, atlas_nodes, resolve_rois
from mne_rt.tools import (
    butter_bandpass,
    compute_bandpower,
    compute_fft,
    compute_instantaneous_phase,
    estimate_aperiodic_component,
    learn_graph,
    resolve_connectivity_method,
    resolve_n_cycles,
    timed,
)
from mne_rt.tools import microstates as microstate_tools

#: Inverse solutions the source-space modalities accept.
_SOURCE_METHODS = frozenset({"MNE", "dSPM", "sLORETA", "eLORETA", "LCMV"})

#: Connectivity metrics that are meaningless on a magnitude (phase-free) source
#: estimate, because they are defined in terms of relative phase.
_PHASE_SENSITIVE_METRICS = frozenset({"imcoh", "cohy", "plv", "ciplv", "pli", "wpli"})


def model_supports_phase(model) -> bool:
    """Whether a source model preserves phase.

    A free-orientation estimate combines three orientations by norm, giving a
    non-negative magnitude with no phase — so any phase-based connectivity
    measure computed on it is meaningless.  Fixed-orientation solutions (LCMV
    with ``pick_ori="max-power"``, or a surface minimum-norm estimate with
    ``pick_ori="normal"``) keep the signed time course.
    """
    return bool(model.supports_kernel)


def _connectivity_values(con, take_imag: bool) -> np.ndarray:
    """Per-pair connectivity values from a ``spectral_connectivity_time`` result.

    Uses the default *raveled* output rather than ``output="dense"``: the dense
    form allocates a real-valued matrix and silently discards the imaginary part
    (``ComplexWarning``), which would zero out every ``imcoh`` value.

    Parameters
    ----------
    con : instance of SpectralConnectivity
            Result of :func:`~mne_connectivity.spectral_connectivity_time`,
            computed with explicit ``indices`` and ``faverage=True``.
    take_imag : bool
            Take the imaginary part (imaginary coherence) rather than the value
            as returned.

    Returns
    -------
    values : ndarray, shape (n_pairs,)
            One real value per requested connection, averaged over epochs and
            the (already band-averaged) frequency axis.
    """
    values = np.asarray(con.get_data())  # (n_epochs, n_pairs, n_freqs)
    values = values.reshape(values.shape[0], values.shape[1], -1).mean(axis=(0, 2))
    if take_imag:
        return np.imag(values)
    if np.iscomplexobj(values):
        # e.g. "cohy" requested directly — report the real (co-coherence) part.
        return np.real(values)
    return values


def _graph_params(params: dict, name: str) -> dict:
    """alpha and beta, checked before the session rather than in every window."""
    alpha, beta = float(params["alpha"]), float(params["beta"])
    if not alpha > 0 or not beta >= 0:
        raise ValueError(
            f"{name}: alpha must be > 0 and beta >= 0; got alpha={alpha}, beta={beta}."
        )
    return {"alpha": alpha, "beta": beta}


class EdgeValues(float):
    """A connectivity modality's value, carrying the per-pair values it came from.

    Arithmetic on it gives a plain float, so z-scoring, smoothing, protocols and
    saving see the value exactly as before; the connectivity viewer reads the
    rest.

    Attributes
    ----------
    edges : ndarray, shape (n_pairs,)
        One value per configured pair.
    labels : list of (str, str)
        The pairs, as channel or ROI names.
    metric : str
        The connectivity method, e.g. ``"coh"``, or ``"graph"``.
    signed : bool
        Whether ``edges`` keep their sign (``imcoh``, ``corr``).
    space : str
        ``"sensor"`` or ``"source"``.
    nodes : list of str | None
        A source-space modality's nodes for the viewer's circle: every ROI of
        its atlas, the configured ones among them.
    sides : dict | None
        The hemisphere (-1 left, 1 right) of each node whose name does not say,
        such as ``"Broca"``, from its atlas labels.
    """

    def __reduce__(self):
        # Else copy and pickle call float's __new__ with the value alone, and fail.
        return (
            _edge_values,
            (
                float(self),
                self.edges,
                self.labels,
                self.metric,
                self.space,
                self.signed,
                self.nodes,
                self.sides,
            ),
        )

    def __new__(cls, value, edges, labels, metric, *, space, signed=True, nodes=None, sides=None):
        obj = super().__new__(cls, value)
        obj.edges = np.atleast_1d(np.asarray(edges, dtype=float))
        obj.labels = [tuple(pair) for pair in labels]
        obj.metric = str(metric)
        obj.signed = bool(signed)
        obj.space = space
        obj.nodes = None if nodes is None else list(nodes)
        obj.sides = dict(sides) if sides else None
        return obj


def _edge_values(value, edges, labels, metric, space, signed, nodes, sides=None):
    return EdgeValues(
        value, edges, labels, metric, space=space, signed=signed, nodes=nodes, sides=sides
    )


class ModalityMixin:
    """Feature-extraction engine for all MNE-RT NF modalities.

    :class:`ModalityMixin` is mixed into :class:`~mne_rt.RTStream` and provides
    the **prep / compute** pair for every modality:

    * **Prep** (``_<modality>_prep()``) — runs *once* before the main loop.
      Returns a ``dict`` of pre-computed artefacts (filter coefficients, index
      arrays, connectivity indices, …) that are passed as keyword arguments to
      the compute step.
    * **Compute** (``_<modality>(data, **prep_kwargs)``) — runs *every window*
      inside a thread-pool worker.  Decorated with :func:`~mne_rt.tools.timed` so
      it returns ``(value, elapsed_seconds)``.

    The session runs each pair through :class:`mne_rt._modality.Modality`, the
    contract modalities written as classes implement directly.

    .. rubric:: Supported modalities (22 total)


    **Sensor-space power & time-domain**

    ``sensor_power``, ``band_ratio``, ``erd_ers``, ``laterality``,
    ``laterality_erd_ers``, ``hjorth``, ``spectral_centroid``, ``argmax_freq``,
    ``individual_peak_power``, ``entropy``, ``instantaneous_phase``,
    ``scp``, ``peak_alpha_freq``, ``microstates``

    **Sensor-space connectivity & graph**

    ``sensor_connectivity``, ``connectivity_ratio``, ``cfc_sensor``,
    ``sensor_graph``

    **Source-space**

    ``source_power``, ``source_connectivity``, ``source_graph``

    **Decoding**

    ``decode`` — single-trial classification via a fitted
    :class:`~mne_rt.RTDecode` instance (see
    :meth:`~mne_rt.RTStream.set_decoder`)

    Notes
    -----
    All methods are private (single-underscore prefix) and are called
    internally by :meth:`~mne_rt.RTStream.record_main`. The modalities move from
    here to classes of their own, such as :class:`SensorPower`; a modality of
    your own is a :class:`~mne_rt.Modality` subclass.

    Examples
    --------
    A session picks its modalities by name, each with its defaults changed
    where given:

    >>> nf.record_main(
    ...     duration=300, modality=["sensor_power", "band_ratio"],
    ...     modality_params={"sensor_power": {"frange": [10, 12]}},
    ... )
    """

    # Shared helpers

    def _acquired_ch_names(self, use_picks: bool = True) -> list:
        """Channels present in the array ``stream.get_data()`` returns.

        This is **not** ``rec_info["ch_names"]``: ``get_data()`` defaults to
        ``exclude="bads"``, so a channel marked bad — at connect time, or later
        by :class:`~mne_rt.BadChannelDetector` during the baseline — is absent
        from the array while still listed in the info.

        Everything that indexes the acquired array by position, or wraps it in
        a :class:`~mne.io.RawArray`, must use this list. Using
        ``rec_info["ch_names"]`` instead shifts every position once a channel is
        bad, which is what made :meth:`record_baseline` raise
        ``len(data) does not match len(info["ch_names"])`` and made the
        connectivity modalities silently compute on the wrong channel pairs.

        Bads are deliberately left in ``rec_info``: the forward model and
        beamformer exclude them by themselves, and
        :class:`~mne_rt.tools.RTMaxwellFilter` needs them marked in order to
        reconstruct them through the SSS expansion.
        """
        bads = set(self.rec_info["bads"])
        names = [ch for ch in self.rec_info["ch_names"] if ch not in bads]
        picks = getattr(self, "picks", None) if use_picks else None
        if picks is None:
            return names
        if isinstance(picks, str):
            # A channel type ("eeg", "data", …), resolved as mne-lsl resolves it:
            # the window holds that type only.
            from mne._fiff.pick import _picks_to_idx

            idx = _picks_to_idx(self.rec_info, picks, none="all", exclude="bads")
            return [self.rec_info["ch_names"][i] for i in idx]
        # An unknown name is an error: dropped, the feature would run on the rest.
        unknown = [ch for ch in picks if ch not in self.rec_info["ch_names"]]
        if unknown:
            raise ValueError(f"`picks` names channels the stream does not have: {unknown}.")
        # In the order given, as get_data returns them; once each, bads left out.
        good = set(names)
        picked = list(dict.fromkeys(ch for ch in picks if ch in good))
        if not picked:
            raise ValueError(f"Every channel in `picks` is marked bad: {list(picks)}.")
        return picked

    def _baseline_data(self) -> np.ndarray:
        """``raw_baseline`` cut to the analysed channels, in their order.

        The baseline holds every good channel, while a window holds ``picks``:
        anything compared or fitted against the windows has to see the same rows.
        """
        if getattr(self, "rec_info", None) is None:  # no stream: nothing to cut to
            return self.raw_baseline.get_data()
        return self.raw_baseline.get_data(picks=self._acquired_ch_names())

    def _get_source_model(self, *, method: str, atlas: str):
        """Return a :class:`~mne_rt.SourceModel`, building it at most once.

        Memoised on ``(method, atlas)`` so that several source modalities — for
        example the same connectivity measure in two frequency bands — share one
        forward model and one beamformer instead of each paying to build their own.
        """
        cache = getattr(self, "_source_models", None)
        if cache is None:
            cache = self._source_models = {}
        key = (str(method), str(atlas))
        if key not in cache:
            # from_stream needs src, fwd and data_cov, which record_baseline does not
            # build; compute_inv_operator() clears this cache, so it runs first.
            self._ensure_head_model(f"Source modality {method!r}")
            cache = self._source_models
            cache[key] = SourceModel.from_stream(self, method=method, atlas=atlas)
            logger.info("Built %r for method=%s atlas=%s", cache[key], method, atlas)
        return cache[key]

    def _get_roi_kernel(self, model, rois, mri_resolution: bool):
        """Return the sensor → ROI operator, building it at most once.

        Several instances of one modality — the same ROI pairs in three
        frequency bands, say — ask for an identical kernel, and building it is
        the expensive part of source preparation for a volume atlas at
        ``mri_resolution=True``.

        The model is keyed by identity rather than by ``id()``: the cache holds
        a reference, so an entry cannot outlive its model and be matched by a
        later object that happens to reuse the address. :class:`~mne_rt.ROI` is
        a frozen dataclass, so keying on the ROIs themselves distinguishes
        same-named regions defined over different labels.
        """
        cache = getattr(self, "_roi_kernels", None)
        if cache is None:
            cache = self._roi_kernels = {}
        key = (model, tuple(rois), bool(mri_resolution))
        if key not in cache:
            cache[key] = model.roi_kernel(rois, mri_resolution=mri_resolution)
        return cache[key]

    def _ensure_head_model(self, reason: str, *, need_inverse: bool = False) -> None:
        """Build the forward/inverse model if nothing has built it yet.

        :meth:`~mne_rt.RTStream.record_baseline` used to do this
        unconditionally, which meant every baseline — including sensor-space
        ones that never look at a source — fetched the ``fsaverage`` anatomy
        over the network. It is built here instead, on the first request that
        actually needs it.

        Parameters
        ----------
        reason : str
            What asked for it, quoted in the error when no baseline exists.
        need_inverse : bool, default False
            Require a minimum-norm inverse operator as well as the forward
            model.  A beamformer needs only the latter, and
            ``compute_inv_operator(make_inverse=False)`` deliberately produces
            no inverse, so callers that dereference :attr:`inv` have to say so
            — otherwise this returns satisfied and they fail later with nothing
            to explain it.
        """
        _have_src = getattr(self, "src", None) is not None
        _have_inv = getattr(self, "inv", None) is not None
        if _have_src and (_have_inv or not need_inverse):
            return
        if getattr(self, "raw_baseline", None) is None:
            raise RuntimeError(
                f"{reason} needs a head model, which needs a baseline recording. "
                "Run record_baseline() first, or call compute_inv_operator() "
                "yourself if you have a baseline from elsewhere."
            )
        logger.info("Building the head model for %s …", reason)
        self.compute_inv_operator(make_inverse=True)

    def _get_inverse_operator(self):
        """Return the fitted inverse operator, from memory or from disk.

        :meth:`~mne_rt.RTStream.compute_inv_operator` leaves the operator on the
        instance and also writes it under ``inv/``; prefer the in-memory copy and
        fall back to the file so a session restarted against an existing subject
        directory still works.
        """
        inv = getattr(self, "inv", None)
        if inv is not None:
            return inv

        stem = f"sub-{self.subject_id}_ses-{self.session}_task-baseline"
        fname = self.subject_dir / "inv" / f"{stem}_inv.fif"
        if Path(fname).is_file():
            return read_inverse_operator(fname=fname)

        # Nothing on disk either: built here, as raising would only ask the
        # caller to run this very step.
        self._ensure_head_model("A source-space modality", need_inverse=True)
        inv = getattr(self, "inv", None)
        if inv is None:
            raise RuntimeError(
                "No inverse operator available for a source-space modality, and "
                "building one produced none. Call compute_inv_operator() with "
                f"make_inverse=True. Looked for {fname}."
            )
        return inv

    # Prep methods  (run once before the main loop, return kwargs dict)

    # Feature-extraction methods  (decorated with @timed)

    # Decoding

    def _decode_prep(self) -> dict:
        decoder = getattr(self, "decoder", None)
        if decoder is None:
            raise RuntimeError(
                "The 'decode' modality requires a fitted RTDecode instance. "
                "Call set_decoder(RTDecode(...).fit(X, y)) before record_main()."
            )
        if not decoder.fitted:
            raise RuntimeError(
                "The RTDecode instance passed to set_decoder() must be "
                "fit() on calibration epochs before record_main()."
            )
        if not decoder._supports_proba:
            raise AttributeError(
                f"The 'decode' modality requires predict_proba(); the estimator "
                f"{type(decoder.estimator).__name__} attached via set_decoder() "
                "does not implement it. Pass an estimator that does, e.g. "
                "LogisticRegression or SVC(probability=True)."
            )

        class_index = self.params["class_index"]
        n_classes = len(decoder.classes_)
        if not (0 <= class_index < n_classes):
            raise ValueError(
                f"`class_index={class_index}` is out of range for the fitted "
                f"decoder, which has {n_classes} classes "
                f"(decoder.classes_={list(decoder.classes_)!r})."
            )

        picks = getattr(self, "picks", None)
        n_expected = len(self._acquired_ch_names())  # the window's channels: bads out
        if decoder.n_channels_ != n_expected:
            raise ValueError(
                f"The fitted decoder expects {decoder.n_channels_} channels but "
                f"the current session provides {n_expected} (picks={picks!r}). "
                "Re-fit RTDecode on calibration data matching this session's "
                "channel selection before record_main()."
            )

        fitted_on = getattr(decoder, "n_times_", None)
        n_times = getattr(self, "window_size_s", None)
        # One sample apart is the same length: mne.Epochs' tmax is inclusive.
        if fitted_on is not None and n_times is not None and abs(fitted_on - n_times) > 1:
            sfreq = self.rec_info["sfreq"]
            warn(
                f"The decoder was fitted on {fitted_on / sfreq:.3g} s epochs but the "
                f"session's windows are {n_times / sfreq:.3g} s; fit it on epochs of the "
                "session's winsize."
            )
        return {"decoder": decoder, "class_index": class_index}

    @timed
    def _decode(self, data: np.ndarray, decoder, class_index: int) -> float:
        """Probability of ``decoder.classes_[class_index]`` for one window."""
        return float(decoder.predict_proba(data)[class_index])


# Modalities written as classes. Each runs as record_main(modality="<name>"),
# its defaults are its constructor's, and what can be refused is refused in
# prepare, before the session.


class _BuiltinModality(Modality):
    """A modality of MNE-RT's own: a window it raises on ends the run, as it always has."""

    _lenient = False


def _check_band(ctx, param: str, band, method: str, relative: bool = False) -> None:
    """Refuse a band the windows' spectrum cannot resolve, before the session.

    The band is computed once on a window of the session's length, with the
    method the session will use, so each method's own frequency grid is checked.
    """
    seconds = f"{ctx.n_times / ctx.sfreq:g} s windows"
    if len(band) != 2 or not band[0] < band[1]:
        raise ValueError(f"{ctx.name}: {param}={list(band)} must be (low, high) in Hz.")
    probe = np.random.default_rng(0).standard_normal((1, ctx.n_times))
    try:
        with warnings.catch_warnings():  # the windows' own warnings, if any, are the ones to see
            warnings.simplefilter("ignore")
            compute_bandpower(probe, ctx.sfreq, tuple(band), method=method, relative=relative)
    except ValueError as err:
        raise ValueError(
            f"{ctx.name}: {param}={list(band)} cannot be computed on {seconds} "
            f"with method={method!r}. {err}"
        ) from None


def _hemispheres(ch_names: list, name: str) -> tuple:
    """Rows of the left and right channels, by the 10-20 convention (odd left, even right)."""

    def side(ch):
        digits = [c for c in ch if c.isdigit()]
        return None if not digits else ("left" if int(digits[-1]) % 2 else "right")

    left = [i for i, ch in enumerate(ch_names) if side(ch) == "left"]
    right = [i for i, ch in enumerate(ch_names) if side(ch) == "right"]
    if not left or not right:
        warn(
            f"{name}: could not tell left from right channels by their names; "
            "splitting them by position instead.",
            UserWarning,
            stacklevel=3,
        )
        mid = len(ch_names) // 2
        left, right = list(range(mid)), list(range(mid, len(ch_names)))
    return left, right


def _band_power(window, sfreq, frange, method, relative=False) -> float:
    return float(compute_bandpower(window, sfreq, frange, method=method, relative=relative).mean())


class SensorPower(_BuiltinModality):
    """Mean band power across channels.

    See :ref:`modality-sensor_power` for its formula.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band, ``(low, high)`` in Hz.
    method : {"welch", "fft", "periodogram", "multitaper"}
        How each window's spectrum is estimated.
    relative : bool
        Whether to divide by the window's total power.
    """

    name = "sensor_power"

    def __init__(self, frange=(8, 13), method="welch", relative=False):
        self.frange = tuple(frange)
        self.method = method
        self.relative = relative

    def prepare(self, ctx):
        _check_band(ctx, "frange", self.frange, self.method, self.relative)
        self._sfreq = ctx.sfreq

    def __call__(self, window):
        return _band_power(window, self._sfreq, self.frange, self.method, self.relative)


class BandRatio(_BuiltinModality):
    """Ratio of the mean power in two bands.

    See :ref:`modality-band_ratio` for its formula.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange_1 : tuple of float
        The numerator's band, ``(low, high)`` in Hz.
    frange_2 : tuple of float
        The denominator's band.
    method : {"welch", "fft", "periodogram", "multitaper"}
        How each window's spectrum is estimated.
    """

    name = "band_ratio"

    def __init__(self, frange_1=(8, 13), frange_2=(4, 8), method="welch"):
        self.frange_1 = tuple(frange_1)
        self.frange_2 = tuple(frange_2)
        self.method = method

    def prepare(self, ctx):
        _check_band(ctx, "frange_1", self.frange_1, self.method)
        _check_band(ctx, "frange_2", self.frange_2, self.method)
        self._sfreq = ctx.sfreq

    def __call__(self, window):
        bp1 = _band_power(window, self._sfreq, self.frange_1, self.method)
        bp2 = _band_power(window, self._sfreq, self.frange_2, self.method)
        return float(bp1 / (bp2 + 1e-30))


class ErdErs(_BuiltinModality):
    """Band power's change from the baseline's, in percent.

    Negative is desynchronisation (ERD), positive synchronisation (ERS). See
    :ref:`modality-erd_ers` for its formula.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band, ``(low, high)`` in Hz.
    method : {"welch", "fft", "periodogram", "multitaper"}
        How the spectrum is estimated, on the baseline and on each window.
    """

    name = "erd_ers"
    needs = ("baseline",)

    def __init__(self, frange=(8, 13), method="welch"):
        self.frange = tuple(frange)
        self.method = method

    def prepare(self, ctx):
        _check_band(ctx, "frange", self.frange, self.method)
        self._sfreq = ctx.sfreq
        baseline = ctx.stream.raw_baseline.get_data(picks=ctx.info["ch_names"])
        self._baseline_power = _band_power(baseline, ctx.sfreq, self.frange, self.method)

    def __call__(self, window):
        now = _band_power(window, self._sfreq, self.frange, self.method)
        return float((now - self._baseline_power) / (self._baseline_power + 1e-300) * 100.0)


class Laterality(_BuiltinModality):
    """Log power of the right hemisphere's channels minus the left's.

    Positive is right dominance. Channels are sided by the 10-20 convention
    (odd numbers left, even right). See :ref:`modality-laterality`.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band, ``(low, high)`` in Hz.
    method : {"welch", "fft", "periodogram", "multitaper"}
        How each window's spectrum is estimated.
    """

    name = "laterality"

    def __init__(self, frange=(8, 13), method="welch"):
        self.frange = tuple(frange)
        self.method = method

    def prepare(self, ctx):
        _check_band(ctx, "frange", self.frange, self.method)
        self._sfreq = ctx.sfreq
        self._left, self._right = _hemispheres(ctx.info["ch_names"], ctx.name)

    def __call__(self, window):
        left = _band_power(window[self._left], self._sfreq, self.frange, self.method)
        right = _band_power(window[self._right], self._sfreq, self.frange, self.method)
        return float(np.log(right + 1e-300) - np.log(left + 1e-300))


class LateralityErdErs(_BuiltinModality):
    """The right hemisphere's ERD/ERS minus the left's, each from its own baseline.

    Right-hand motor imagery desynchronises the left hemisphere, so the value
    falls during the task. See :ref:`modality-laterality_erd_ers`.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band, ``(low, high)`` in Hz.
    method : {"welch", "fft", "periodogram", "multitaper"}
        How the spectrum is estimated, on the baseline and on each window.
    """

    name = "laterality_erd_ers"
    needs = ("baseline",)

    def __init__(self, frange=(8, 13), method="welch"):
        self.frange = tuple(frange)
        self.method = method

    def prepare(self, ctx):
        _check_band(ctx, "frange", self.frange, self.method)
        self._sfreq = ctx.sfreq
        self._left, self._right = _hemispheres(ctx.info["ch_names"], ctx.name)
        baseline = ctx.stream.raw_baseline.get_data(picks=ctx.info["ch_names"])
        self._base_left = _band_power(baseline[self._left], ctx.sfreq, self.frange, self.method)
        self._base_right = _band_power(baseline[self._right], ctx.sfreq, self.frange, self.method)

    def __call__(self, window):
        left = _band_power(window[self._left], self._sfreq, self.frange, self.method)
        right = _band_power(window[self._right], self._sfreq, self.frange, self.method)
        erd_left = (left - self._base_left) / (self._base_left + 1e-300) * 100.0
        erd_right = (right - self._base_right) / (self._base_right + 1e-300) * 100.0
        return float(erd_right - erd_left)


class IndividualPeakPower(_BuiltinModality):
    """Power within 2 Hz of the participant's own peak frequency.

    The peak is the strongest in ``frange`` above the baseline's aperiodic
    background, fitted once before the session. See
    :ref:`modality-individual_peak_power`.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        Where to look for the peak, ``(low, high)`` in Hz.
    method : str
        How the baseline's aperiodic background is fitted, as
        :func:`~mne_rt.tools.estimate_aperiodic_component` takes it.
    """

    name = "individual_peak_power"
    needs = ("baseline",)
    _half_width = 2.0

    def __init__(self, frange=(8, 13), method="welch"):
        self.frange = tuple(frange)
        self.method = method

    def prepare(self, ctx):
        _, peaks = estimate_aperiodic_component(
            raw_baseline=ctx.stream.raw_baseline, picks=ctx.picks, method=self.method
        )
        # Rows are (centre frequency, power above the aperiodic fit, bandwidth).
        lo, hi = self.frange
        candidates = [p for p in np.atleast_2d(peaks) if lo < p[0] < hi]
        if candidates:
            # The strongest: a noisy baseline often shows a rhythm as several peaks.
            self.cf = float(max(candidates, key=lambda p: p[1])[0])
        else:
            self.cf = (lo + hi) / 2.0
            warn(
                f"{ctx.name}: no spectral peak in the band in the baseline; "
                f"centre frequency defaulted to mid-range ({self.cf:.1f} Hz).",
                UserWarning,
                stacklevel=2,
            )
        self._band = (self.cf - self._half_width, self.cf + self._half_width)
        _check_band(ctx, "the peak's band", self._band, "welch")
        self._sfreq = ctx.sfreq

    def __call__(self, window):
        return _band_power(window, self._sfreq, self._band, "welch")


# Time domain and spectral shape


def _bandpass(ctx, frange):
    """The order-5 Butterworth band-pass the time-domain modalities filter with."""
    return butter_bandpass(frange[0], frange[1], ctx.sfreq, order=5)


def _baseline_rows(ctx):
    """The baseline's data, cut to the windows' rows."""
    return ctx.stream.raw_baseline.get_data(picks=ctx.info["ch_names"])


class Hjorth(_BuiltinModality):
    """Hjorth mobility or complexity, averaged over channels.

    Mobility, in Hz, follows the dominant frequency; complexity is 1 for a
    pure sine and grows as the signal gets irregular. See :ref:`modality-hjorth`.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band-pass applied first, ``(low, high)`` in Hz.
    measure : {"complexity", "mobility"}
        Which parameter to feed back.
    """

    name = "hjorth"

    def __init__(self, frange=(8, 13), measure="complexity"):
        self.frange = tuple(frange)
        self.measure = measure

    def prepare(self, ctx):
        if self.measure not in ("mobility", "complexity"):
            raise ValueError(
                f"hjorth's measure must be 'mobility' or 'complexity', not {self.measure!r}."
            )
        self._sos = _bandpass(ctx, self.frange)
        self._sfreq = float(ctx.sfreq)

    def __call__(self, window):
        x = sosfiltfilt(self._sos, window)
        dx = np.diff(x, axis=1)
        ddx = np.diff(dx, axis=1)
        var_x = np.var(x, axis=1) + 1e-300
        var_dx = np.var(dx, axis=1) + 1e-300
        var_ddx = np.var(ddx, axis=1) + 1e-300
        mobility = np.sqrt(var_dx / var_x)  # rad/sample
        if self.measure == "mobility":
            return float(mobility.mean() * self._sfreq / (2 * np.pi))
        complexity = np.sqrt(var_ddx / var_dx) / mobility
        return float(complexity.mean())


class SpectralCentroid(_BuiltinModality):
    """The spectrum's centre of mass within a band, in Hz, averaged over channels.

    It rises as activity shifts towards the band's upper edge. See
    :ref:`modality-spectral_centroid`.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band, ``(low, high)`` in Hz.
    """

    name = "spectral_centroid"

    def __init__(self, frange=(8, 13)):
        self.frange = tuple(frange)

    def prepare(self, ctx):
        freqs = np.fft.rfftfreq(ctx.n_times, d=1.0 / ctx.sfreq)
        self._mask = (freqs >= self.frange[0]) & (freqs <= self.frange[1])
        if not self._mask.any():
            raise ValueError(
                f"{ctx.name}: frange={list(self.frange)} holds no frequency bin of "
                f"{ctx.n_times / ctx.sfreq:g} s windows (resolution "
                f"{ctx.sfreq / ctx.n_times:.3g} Hz): widen it or use longer windows."
            )
        self._freqs = freqs[self._mask]

    def __call__(self, window):
        psd_band = (np.abs(np.fft.rfft(window, axis=1)) ** 2)[:, self._mask]
        total = psd_band.sum(axis=1, keepdims=True) + 1e-300
        return float(((psd_band * self._freqs[np.newaxis, :]).sum(axis=1) / total.squeeze()).mean())


def _gaussian(x, a, mu, sigma):
    return a * np.exp(-((x - mu) ** 2) / (2 * sigma**2))


class ArgmaxFreq(_BuiltinModality):
    """The peak frequency above the 1/f background, from a Gaussian fit.

    The background is fitted on the baseline once, before the session; each
    window's band, less that background, is fitted with a Gaussian whose centre
    is the value. A window with no peak above the background gives 0 Hz, with a
    warning. See :ref:`modality-argmax_freq`.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        Where the peak is sought, ``(low, high)`` in Hz.
    method : {"welch", "multitaper"}
        How the baseline's background is fitted.
    """

    name = "argmax_freq"
    needs = ("baseline",)

    def __init__(self, frange=(8, 13), method="welch"):
        self.frange = tuple(frange)
        self.method = method

    def prepare(self, ctx):
        f1, f2 = self.frange
        # 0 Hz and Nyquist are not doubled in a one-sided spectrum, and 1/f is
        # infinite at 0 Hz.
        if not 0 < f1 < f2 < ctx.sfreq / 2:
            raise ValueError(
                f"argmax_freq: frange must lie strictly between 0 and {ctx.sfreq / 2:g} Hz "
                f"(half the sampling rate), got {list(self.frange)}."
            )
        self._taper = np.hanning(ctx.n_times)
        freqs = np.fft.rfftfreq(ctx.n_times, d=1.0 / ctx.sfreq)
        self._mask = (freqs >= f1) & (freqs <= f2)
        self._freqs = freqs[self._mask]
        if self._freqs.size < 3:  # a Gaussian has three parameters
            raise ValueError(
                f"argmax_freq: frange {list(self.frange)} holds {self._freqs.size} "
                f"frequency bins at winsize={ctx.n_times / ctx.sfreq:g} s; it needs at "
                "least 3. Widen the band or lengthen the window."
            )
        # The background must cover the band it is subtracted from.
        ap_params, _ = estimate_aperiodic_component(
            raw_baseline=ctx.stream.raw_baseline,
            picks=ctx.picks,
            method=self.method,
            freq_range=(min(1.0, f1), max(20.0, f2 + 5.0)),
        )
        self._background = (10 ** ap_params[0]) / (self._freqs ** ap_params[1])
        # The background is fitted on the baseline's spectrum, in V²/Hz; this puts
        # each window's spectrum in the same units (one-sided, Hann-windowed).
        self._psd_scale = 2.0 / (ctx.sfreq * np.sum(self._taper**2))
        # A peak (not a dip) centred inside the band, no wider than the band.
        self._bounds = ([0.0, f1, 1e-3], [np.inf, f2, f2 - f1])

    def __call__(self, window):
        psd = np.square(np.abs(np.fft.rfft(window * self._taper, axis=1))) * self._psd_scale
        periodic = np.mean(psd[:, self._mask], axis=0) - self._background
        peak = periodic.max()
        if np.isfinite(peak) and peak > 0:
            sigma0 = min(1.0, self._bounds[1][2] / 2)
            p0 = [1.0, self._freqs[np.argmax(periodic)], sigma0]
            try:
                # In units of the peak: at ~1e-11 V²/Hz the solver's tolerances
                # stop it at its starting point.
                popt, _ = curve_fit(
                    _gaussian, self._freqs, periodic / peak, p0=p0, bounds=self._bounds
                )
                return float(popt[1])
            except (RuntimeError, ValueError):
                pass
        warn(
            "argmax_freq: no peak above the 1/f background; returning 0 Hz.",
            RuntimeWarning,
            stacklevel=2,
        )
        return 0.0


class PeakAlphaFreq(_BuiltinModality):
    """The strongest frequency in a band, smoothed from window to window.

    Each window's spectrum, averaged over channels, gives a peak; the value is
    an exponential moving average of the peaks, started from the baseline's
    peak when there is a baseline. See :ref:`modality-peak_alpha_freq`.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        Where the peak is sought, ``(low, high)`` in Hz.
    method : {"welch", "fft"}
        How each window's spectrum is estimated.
    smoothing : float
        The moving average's weight on the previous value: 0 follows each
        window's peak, 0.99 moves very slowly.
    """

    name = "peak_alpha_freq"

    def __init__(self, frange=(7, 13), method="welch", smoothing=0.85):
        self.frange = tuple(frange)
        self.method = method
        self.smoothing = smoothing

    def _peak(self, signal, fallback):
        if self.method == "welch":
            freqs, psd = welch(signal, fs=self._sfreq, nperseg=min(self._nperseg, signal.shape[-1]))
        else:
            psd = np.abs(np.fft.rfft(signal)) ** 2
            freqs = np.fft.rfftfreq(signal.shape[-1], d=1.0 / self._sfreq)
        mask = (freqs >= self.frange[0]) & (freqs <= self.frange[1])
        return float(freqs[mask][np.argmax(psd[mask])]) if mask.any() else float(fallback)

    def prepare(self, ctx):
        self._sfreq = float(ctx.sfreq)
        # Welch segments as long as a window: resolution sfreq / window samples,
        # the same for the baseline's estimate as for each window's.
        self._nperseg = max(ctx.n_times, 8)
        middle = (self.frange[0] + self.frange[1]) / 2.0
        if getattr(ctx.stream, "raw_baseline", None) is not None:
            self._paf = self._peak(_baseline_rows(ctx).mean(axis=0), middle)
        else:
            self._paf = float(middle)

    def __call__(self, window):
        peak = self._peak(window.mean(axis=0), self._paf)  # no bin: keep the estimate
        self._paf = (1.0 - self.smoothing) * peak + self.smoothing * self._paf
        return float(self._paf)


class Scp(_BuiltinModality):
    """Slow cortical potential: the mean of the low-passed signal.

    Positive is cortical deactivation, negative activation. With
    ``baseline="trial"``, the value is the shift since the window that ends as
    each marker arrives (or the first later one with a value, with a warning).
    See :ref:`modality-scp`.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    highpass : float
        A high-pass cut-off in Hz, for an amplifier that is not DC-coupled;
        0 leaves the signal DC-coupled.
    lowpass : float
        The low-pass cut-off in Hz.
    reference : {"mean", "median"}
        How the channels are collapsed.
    baseline : None | "trial"
        ``None`` feeds back the level, ``"trial"`` its shift since the latest
        marker.
    """

    name = "scp"

    def __init__(self, highpass=0.0, lowpass=1.0, reference="mean", baseline=None):
        self.highpass = highpass
        self.lowpass = lowpass
        self.reference = reference
        self.baseline = baseline

    def prepare(self, ctx):
        if self.baseline not in (None, "trial"):
            raise ValueError(f"scp's baseline must be None or 'trial', got {self.baseline!r}.")
        if self.reference not in ("mean", "median"):
            raise ValueError(f"scp's reference must be 'mean' or 'median', got {self.reference!r}.")
        nyq = ctx.sfreq / 2.0
        self._sos_lp = butter(4, self.lowpass / nyq, btype="low", output="sos")
        self._sos_hp = None
        if self.highpass > 0.0:
            self._sos_hp = butter(4, self.highpass / nyq, btype="high", output="sos")

    def __call__(self, window):
        sig = window
        if self._sos_hp is not None:  # slow drifts, from an amplifier that is not DC-coupled
            sig = sosfiltfilt(self._sos_hp, sig)
        sig = sosfiltfilt(self._sos_lp, sig)
        summary = np.median(sig, axis=0) if self.reference == "median" else np.mean(sig, axis=0)
        return float(summary.mean())


_ENTROPIES = ("AppEn", "SampEn", "Spectral", "SVD")


class Entropy(_BuiltinModality):
    """Entropy of the band-passed signal, averaged over channels.

    A flat channel has no entropy and is left out. See :ref:`modality-entropy`.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band-pass applied first, ``(low, high)`` in Hz.
    method : {"AppEn", "SampEn", "Spectral", "SVD"}
        Approximate, sample, spectral or SVD entropy.
    psd_method : str
        How the spectrum is estimated, with ``method="Spectral"``.
    """

    name = "entropy"

    def __init__(self, frange=(8, 13), method="Spectral", psd_method="welch"):
        self.frange = tuple(frange)
        self.method = method
        self.psd_method = psd_method

    def prepare(self, ctx):
        if self.method not in _ENTROPIES:
            raise ValueError(
                f"Unknown entropy method: {self.method!r}. Expected one of {list(_ENTROPIES)}."
            )
        self._sos = _bandpass(ctx, self.frange)
        self._sfreq = ctx.sfreq

    def __call__(self, window):
        x = sosfiltfilt(self._sos, window)
        if self.method == "AppEn":
            ents = compute_app_entropy(x)
        elif self.method == "SampEn":
            ents = compute_samp_entropy(x)
        elif self.method == "Spectral":
            with np.errstate(invalid="ignore", divide="ignore"):  # flat channels: left out below
                ents = compute_spect_entropy(sfreq=self._sfreq, data=x, psd_method=self.psd_method)
        else:
            ents = compute_svd_entropy(x)
        ents = np.asarray(ents, dtype=float)
        finite = np.isfinite(ents)
        return float(ents[finite].mean()) if finite.any() else float("nan")


class InstantaneousPhase(_BuiltinModality):
    """The analytic signal's phase at the window's last sample, in radians.

    The last sample is where the zero-phase filter and the Hilbert transform
    are least accurate (about 77° off, median, on a clean alpha sine), so this
    is not a phase to time stimulation by. See :ref:`modality-instantaneous_phase`.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band, ``(low, high)`` in Hz.
    channel_indices : list of int | None
        The rows averaged first; ``None`` averages all channels.
    """

    name = "instantaneous_phase"

    def __init__(self, frange=(8, 13), channel_indices=None):
        self.frange = tuple(frange)
        self.channel_indices = channel_indices

    def prepare(self, ctx):
        self._sfreq = ctx.sfreq

    def __call__(self, window):
        phase, _amplitude = compute_instantaneous_phase(
            window, self._sfreq, self.frange, channel_indices=self.channel_indices
        )
        return float(phase)


class Microstates(_BuiltinModality):
    """A metric of one EEG microstate, from template maps backfitted to each window.

    Backfitting and metrics follow pycrostates; see :mod:`mne_rt.tools.microstates`
    and :ref:`modality-microstates`. The templates are matched to the windows'
    channels by name; template channels missing from the session are left out,
    with a warning.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    templates : array | pycrostates.cluster.ModKMeans | None
        The maps, ``(n_states, n_channels)`` or ``(n_channels, n_states)``, or a
        fitted ``ModKMeans``.
    template_ch_names : list of str | None
        The maps' channels; not needed for a ``ModKMeans``.
    state_names : list of str | None
        The states' names; taken from a ``ModKMeans`` if given.
    target_state : int | str
        The state fed back, by index or name.
    metric : {"timecov", "meandurs", "occurrences", "gev", "mean_corr"}
        What is fed back about it.
    frange : tuple of float | None
        The band the templates were fitted on; ``None`` only removes each
        channel's offset.
    reject_edges : bool
        Whether to drop each window's first and last segment, as pycrostates
        does; a 1 s window that is one segment would then be rejected entirely.
    """

    name = "microstates"

    def __init__(
        self,
        templates=None,
        template_ch_names=None,
        state_names=None,
        target_state=0,
        metric="timecov",
        frange=(2, 20),
        reject_edges=False,
    ):
        self.templates = templates
        self.template_ch_names = template_ch_names
        self.state_names = state_names
        self.target_state = target_state
        self.metric = metric
        self.frange = None if frange is None else tuple(frange)
        self.reject_edges = reject_edges

    def prepare(self, ctx):
        data_type = getattr(ctx.stream, "data_type", "eeg")
        if data_type != "eeg":
            raise ValueError(
                "microstates backfits average-referenced scalp maps and is defined "
                f"for EEG only; this session has data_type={data_type!r}."
            )
        centers, tmpl_ch, names = microstate_tools.resolve_templates(
            self.templates, self.template_ch_names, self.state_names
        )
        # Match by name: the windows exclude bad channels and follow the
        # stream's order, which need not be the templates' order.
        acquired = list(ctx.info["ch_names"])
        shared = [ch for ch in tmpl_ch if ch in acquired]
        missing = [ch for ch in tmpl_ch if ch not in acquired]
        if len(shared) < 3:
            raise ValueError(
                f"microstates: only {len(shared)} of the {len(tmpl_ch)} template "
                "channels are in the acquired data; at least 3 are needed. Check "
                "that template_ch_names use the stream's channel names."
            )
        if missing:
            warn(
                f"microstates: {len(missing)} template channel(s) are not in the "
                f"acquired data (e.g. marked bad) and are left out of the fit: "
                f"{', '.join(missing[:8])}{' ...' if len(missing) > 8 else ''}",
                UserWarning,
                stacklevel=2,
            )
        target = self.target_state
        if isinstance(target, str):
            if target not in names:
                raise ValueError(
                    f"microstates: target_state {target!r} is not one of the states {names}."
                )
            target = names.index(target)
        elif not 0 <= int(target) < len(names):
            raise ValueError(
                f"microstates: target_state {target} is out of range for {len(names)} states."
            )
        if self.metric not in microstate_tools.METRICS:
            raise ValueError(
                f"microstates: metric must be one of {microstate_tools.METRICS}, "
                f"got {self.metric!r}."
            )
        self._picks = [acquired.index(ch) for ch in shared]
        self._templates_z = microstate_tools.zscore_templates(
            centers[:, [tmpl_ch.index(ch) for ch in shared]]
        )
        self._target = int(target)
        self._sos = _bandpass(ctx, self.frange) if self.frange else None
        self._sfreq = ctx.sfreq

    def __call__(self, window):
        x = window[self._picks]
        # Without a band-pass, at least remove each channel's offset: a constant
        # per-channel offset is itself a scalp map and would bias every fit.
        if self._sos is not None:
            x = sosfiltfilt(self._sos, x, axis=1)
        else:
            x = x - x.mean(axis=1, keepdims=True)
        labels, corr, gfp = microstate_tools.backfit(x, self._templates_z)
        if self.reject_edges:
            labels = microstate_tools.reject_edge_segments(labels)
        params = microstate_tools.microstate_parameters(
            labels, corr, gfp, self._sfreq, self._target
        )
        return params[self.metric]


# Sensor connectivity


def _pair_rows(ctx, pairs) -> list:
    """Each pair's two rows in the windows, refused if a channel is not in them."""
    names = list(ctx.info["ch_names"])  # the windows' rows: bads left out
    missing = sorted({ch for pair in pairs for ch in pair} - set(names))
    if missing:
        raise ValueError(
            f"{ctx.name}: channels {missing} not found in recording. Available: {names}"
        )
    return [(names.index(a), names.index(b)) for a, b in pairs]


class _SpectralConnectivity(_BuiltinModality):
    """What sensor_connectivity and connectivity_ratio share: the band's wavelets."""

    def _prepare_spectral(self, ctx):
        self._freqs = np.linspace(self.frange[0], self.frange[1], 6)
        self._method, self._take_imag = resolve_connectivity_method(self.method)
        self._n_cycles = resolve_n_cycles(self._freqs, self.n_cycles, ctx.n_times / ctx.sfreq)
        self._sfreq = ctx.sfreq

    def _connectivity(self, window, indices) -> np.ndarray:
        con = spectral_connectivity_time(
            data=window[np.newaxis, :],
            freqs=self._freqs,
            indices=indices,
            average=False,
            sfreq=self._sfreq,
            fmin=self.frange[0],
            fmax=self.frange[1],
            faverage=True,
            mode=self.mode,
            method=self._method,
            n_cycles=self._n_cycles,
        )
        return _connectivity_values(con, self._take_imag)


class SensorConnectivity(_SpectralConnectivity):
    """Mean spectral connectivity over channel pairs.

    The value carries each pair's own for the connectivity viewer. See
    :ref:`modality-sensor_connectivity`.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band, ``(low, high)`` in Hz.
    channels : list of (str, str)
        The channel pairs.
    method : str
        The connectivity measure: ``"corr"``, ``"coh"``, ``"imcoh"``, ``"mic"``,
        ``"mim"``, ``"plv"``, ``"ciplv"``, ``"pli"``, ``"wpli"``, ``"gc"`` or
        ``"gc_tr"``.
    mode : {"cwt_morlet", "multitaper"}
        How the spectrum is estimated.
    n_cycles : float | "auto"
        The Morlet wavelets' cycles. A wavelet spans ``n_cycles / freq`` seconds
        and must fit in the window: 5 cycles at 4 Hz need 1.25 s. ``"auto"``
        scales them with the window.
    """

    name = "sensor_connectivity"

    def __init__(
        self,
        frange=(8, 13),
        channels=(("C3", "C4"), ("F3", "F4")),
        method="coh",
        mode="cwt_morlet",
        n_cycles=5,
    ):
        self.frange = tuple(frange)
        self.channels = [tuple(pair) for pair in channels]
        self.method = method
        self.mode = mode
        self.n_cycles = n_cycles

    def prepare(self, ctx):
        rows = _pair_rows(ctx, self.channels)
        self._indices = (np.array([a for a, _ in rows]), np.array([b for _, b in rows]))
        self._prepare_spectral(ctx)

    def __call__(self, window):
        values = self._connectivity(window, self._indices)
        return EdgeValues(values.mean(), values, self.channels, self.method, space="sensor")


class ConnectivityRatio(_SpectralConnectivity):
    """The connectivity of one channel pair over another's.

    Useful for a laterality of connectivity, ipsilateral over contralateral.
    See :ref:`modality-connectivity_ratio`.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band, ``(low, high)`` in Hz.
    channels_num : (str, str)
        The numerator's pair.
    channels_den : (str, str)
        The denominator's pair.
    method : str
        The connectivity measure, as :class:`SensorConnectivity` takes it.
    mode : {"cwt_morlet", "multitaper"}
        How the spectrum is estimated.
    n_cycles : float | "auto"
        The Morlet wavelets' cycles, as :class:`SensorConnectivity` takes them.
    """

    name = "connectivity_ratio"

    def __init__(
        self,
        frange=(8, 13),
        channels_num=("C3", "C4"),
        channels_den=("F3", "F4"),
        method="coh",
        mode="cwt_morlet",
        n_cycles=5,
    ):
        self.frange = tuple(float(f) for f in frange)
        self.channels_num = tuple(channels_num)
        self.channels_den = tuple(channels_den)
        self.method = method
        self.mode = mode
        self.n_cycles = n_cycles

    def prepare(self, ctx):
        (num,), (den,) = _pair_rows(ctx, [self.channels_num]), _pair_rows(ctx, [self.channels_den])
        self._num = (np.array([num[0]]), np.array([num[1]]))
        self._den = (np.array([den[0]]), np.array([den[1]]))
        self._prepare_spectral(ctx)

    def __call__(self, window):
        conn_num = float(self._connectivity(window, self._num).mean())
        conn_den = float(self._connectivity(window, self._den).mean())
        ratio = conn_num / (conn_den + 1e-30)
        labels = [self.channels_num, self.channels_den]
        return EdgeValues(ratio, [conn_num, conn_den], labels, self.method, space="sensor")


class CfcSensor(_BuiltinModality):
    """Phase-amplitude coupling between two bands, the comodulogram's mean.

    Needs pactools. See :ref:`modality-cfc_sensor`.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange_1 : tuple of float
        The phase's band, ``(low, high)`` in Hz.
    frange_2 : tuple of float
        The amplitude's band.
    method : str
        The coupling measure, as pactools' ``Comodulogram`` takes it.
    """

    name = "cfc_sensor"

    def __init__(self, frange_1=(8, 13), frange_2=(30, 45), method="tort"):
        self.frange_1 = tuple(frange_1)
        self.frange_2 = tuple(frange_2)
        self.method = method

    def prepare(self, ctx):
        # Here, not at module level: pactools imports scipy's interp2d, which
        # SciPy 2.0 removes, and then `import mne_rt` itself would fail.
        try:
            from pactools import Comodulogram
        except ImportError as err:
            raise ImportError(
                "The cfc_sensor modality needs pactools, which failed to import "
                f"({err}). pactools uses scipy.interpolate.interp2d, removed in "
                "SciPy 2.0: install scipy<2 to use this modality."
            ) from err
        self._comod = Comodulogram(
            fs=ctx.sfreq,
            low_fq_range=np.linspace(self.frange_1[0], self.frange_1[1], 5),
            high_fq_range=np.linspace(self.frange_2[0], self.frange_2[1], 5),
            method=self.method,
            n_surrogates=0,
            progress_bar=False,  # else printed to the terminal on every window
        )

    def __call__(self, window):
        self._comod.fit(window)
        return float(self._comod.comod_.mean())


class SensorGraph(_BuiltinModality):
    """Mean learned graph weight over channel pairs.

    A graph is learned over all the windows' channels from their band-passed
    time courses; the value carries each pair's weight for the connectivity
    viewer. See :ref:`modality-sensor_graph`.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band-pass applied first, ``(low, high)`` in Hz.
    channels : list of (str, str)
        The channel pairs whose weights are fed back.
    dist_type : str
        The distance between time courses, as :func:`scipy.spatial.distance.pdist`
        takes it.
    alpha : float
        The log-degree barrier, > 0.
    beta : float
        The degree-density regularisation, >= 0.
    """

    name = "sensor_graph"

    def __init__(
        self,
        frange=(8, 13),
        channels=(("C3", "C4"), ("F3", "F4")),
        dist_type="sqeuclidean",
        alpha=1,
        beta=1,
    ):
        self.frange = tuple(frange)
        self.channels = [tuple(pair) for pair in channels]
        self.dist_type = dist_type
        self.alpha = alpha
        self.beta = beta

    def prepare(self, ctx):
        bad = [list(p) for p in self.channels if len(p) != 2]
        if bad:
            raise ValueError(
                f"sensor_graph: 'channels' is a list of [ch_A, ch_B] pairs, as for "
                f"sensor_connectivity; got {bad}. (It was once read as two lists of "
                "channels, paired up by position.)"
            )
        self._indices = tuple(_pair_rows(ctx, self.channels))
        names = list(ctx.info["ch_names"])
        if len(names) < 3:
            raise ValueError(
                f"sensor_graph learns a graph over the channels and needs at least three; "
                f"got {names}."
            )
        self._sos = _bandpass(ctx, self.frange)
        self._weights = _graph_params({"alpha": self.alpha, "beta": self.beta}, ctx.name)

    def __call__(self, window):
        graph = learn_graph(
            sosfiltfilt(self._sos, window), dist_type=self.dist_type, **self._weights
        )
        # One weight per pair: graph[array([i, j])] would take two rows.
        edges = np.array([graph[i, j] for i, j in self._indices])
        return EdgeValues(edges.mean(), edges, self.channels, "graph", space="sensor")


# Source space

_LEGACY_ROI_KEYS = ("brain_label", "brain_label_1", "brain_label_2")


class _SourceModality(_BuiltinModality):
    """What the source modalities share: the ROIs and the sensor to ROI operator.

    The head model and the operator are built by the stream and cached there, so
    several source modalities, or one in several bands, share them.
    """

    _legacy_keys = _LEGACY_ROI_KEYS

    def _take_legacy(self, legacy: dict) -> None:
        """Keep the deprecated label keys an old config file may still give, with no rois."""
        unknown = sorted(set(legacy) - set(self._legacy_keys))
        if unknown:
            raise TypeError(f"{type(self).__name__} got unexpected parameter(s) {unknown}.")
        self._legacy = {k: v for k, v in legacy.items() if k in _LEGACY_ROI_KEYS}
        if any(self._legacy.values()) and self.rois:
            # Only an old config file gives them, and then rois=None: here the
            # labels would be ignored for rois nobody chose, the defaults included.
            raise TypeError(
                f"{type(self).__name__}: {sorted(self._legacy)} are deprecated and "
                "ignored when 'rois' is set; give the ROIs as 'rois' instead."
            )

    def _resolved_params(self) -> dict:
        """The parameters prepare() worked out, for the report: the pairs, if derived."""
        return {}

    def _roi_names(self) -> list:
        """The ROIs from ``rois``, falling back to the deprecated label keys."""
        rois = self.rois
        if rois:
            return list(rois) if not isinstance(rois, (str, dict)) else [rois]
        legacy = [self._legacy[k] for k in _LEGACY_ROI_KEYS if self._legacy.get(k)]
        if not legacy:
            raise ValueError(
                "No ROIs configured. Set 'rois' for this modality, e.g. "
                "rois: ['Broca', 'Wernicke']. Use mne_rt.list_rois() to see what "
                "the chosen atlas provides."
            )
        warn(
            f"{_LEGACY_ROI_KEYS} is deprecated; use 'rois' (and 'pairs' where a modality "
            "needs specific ROI pairs) instead. Support will be removed in a future "
            "release.",
            DeprecationWarning,
            stacklevel=4,
        )
        return legacy

    def _prepare_source(self, ctx, inverse_method: str, param: str) -> None:
        if inverse_method not in _SOURCE_METHODS:
            raise ValueError(
                f"Unknown {param}: {inverse_method!r}. Expected one of {sorted(_SOURCE_METHODS)}."
            )
        stream = ctx.stream
        # `atlas: None` is the session's, so a volume source space needs no
        # atlas in each modality.
        atlas = self.atlas or getattr(stream, "source_atlas", None) or "aparc"
        self._atlas = atlas
        model = stream._get_source_model(method=inverse_method, atlas=atlas)
        rois = resolve_rois(
            self._roi_names(),
            atlas=atlas,
            subject=stream.subject_fs_id,
            subjects_dir=stream.subjects_fs_dir,
        )
        self._model, self._rois = model, rois
        if model.supports_kernel:
            self._kernel = stream._get_roi_kernel(model, rois, bool(self.mri_resolution))
            # The operator's columns: the forward model's channels, without bads
            # or channels with no digitised position.
            self._ch_picks = model.channel_picks(list(ctx.info["ch_names"]))
            self._label_operator = None
            return
        warn(
            f"{model!r} cannot use the cached-kernel path, so every window will run a "
            "full source estimate — roughly two orders of magnitude slower, and likely "
            "too slow to keep up with the acquisition loop. Use method='LCMV', or a "
            "surface source space with a minimum-norm method.",
            RuntimeWarning,
            stacklevel=4,
        )
        self._kernel = self._ch_picks = None
        self._label_operator = model.label_operator(rois, mri_resolution=bool(self.mri_resolution))

    def _circle_nodes(self, ctx) -> dict:
        """The atlas's ROIs and their hemispheres, for the connectivity viewer's circle."""
        nodes = atlas_nodes(
            self._rois,
            atlas=self._atlas,
            subject=ctx.stream.subject_fs_id,
            subjects_dir=ctx.stream.subjects_fs_dir,
        )
        return {"nodes": nodes, "sides": _roi_sides(self._rois)}

    def _time_courses(self, window) -> np.ndarray:
        """ROI time courses ``(n_roi, n_times)`` for one window."""
        return self._model.apply(
            window,
            kernel=self._kernel,
            ch_picks=self._ch_picks,
            label_operator=self._label_operator,
        )


class SourcePower(_SourceModality):
    """Band power averaged over source-space ROIs.

    Needs a head model, built from the baseline on first use. See
    :ref:`modality-source_power`.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band, ``(low, high)`` in Hz.
    rois : list of str | list of dict
        The ROIs, by alias (``"Broca"``), atlas label, or a dict of labels; see
        :func:`mne_rt.list_rois`.
    atlas : str | None
        The atlas the ROIs are read from. ``None`` uses the session's.
    method : {"dSPM", "MNE", "sLORETA", "eLORETA", "LCMV"}
        The inverse method.
    mri_resolution : bool
        For a volume atlas, whether the ROIs are taken at the MRI's resolution.
    """

    name = "source_power"

    def __init__(
        self,
        frange=(8, 13),
        rois=("pericalcarine-lh",),
        atlas=None,
        method="dSPM",
        mri_resolution=True,
        **legacy,
    ):
        self.frange = tuple(frange)
        self.rois = rois
        self.atlas = atlas
        self.method = method
        self.mri_resolution = mri_resolution
        self._take_legacy(legacy)

    def prepare(self, ctx):
        self._prepare_source(ctx, self.method, "source method")
        freqs = np.fft.rfftfreq(ctx.n_times, d=1 / ctx.sfreq)
        self._band = np.flatnonzero((self.frange[0] <= freqs) & (freqs <= self.frange[1]))
        if len(self.frange) != 2 or not self.frange[0] < self.frange[1] or not len(self._band):
            raise ValueError(
                f"{ctx.name}: frange={list(self.frange)} holds no frequency bin of "
                f"{ctx.n_times / ctx.sfreq:g} s windows, which are "
                f"{ctx.sfreq / ctx.n_times:g} Hz apart up to {ctx.sfreq / 2:g} Hz."
            )
        self._taper = np.hanning(ctx.n_times)

    def __call__(self, window):
        tcs = self._time_courses(window) * self._taper
        fft_val = np.abs(np.fft.rfft(tcs, axis=1) / tcs.shape[-1])
        return float(np.mean(np.square(fft_val[:, self._band])))


class SourceConnectivity(_SourceModality):
    """Spectral connectivity between pairs of source-space ROIs.

    The value carries each pair's own for the connectivity viewer. Needs a head
    model, built from the baseline on first use. See
    :ref:`modality-source_connectivity`.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band, ``(low, high)`` in Hz.
    rois : list of str | list of dict
        The ROIs, as :class:`SourcePower` takes them.
    pairs : list of (str, str) | None
        The ROI pairs, by name. ``None`` connects the two ROIs, when there are two.
        An old config file's entry without ``pairs`` gives ``None``.
    atlas : str | None
        The atlas the ROIs are read from. ``None`` uses the session's.
    method : str
        The connectivity measure, as :class:`SensorConnectivity` takes it. A
        phase measure is refused on an estimate that has no phase.
    inverse_method : {"dSPM", "MNE", "sLORETA", "eLORETA", "LCMV"}
        The inverse method; ``"LCMV"`` for a volume source space.
    mode : {"cwt_morlet", "multitaper"}
        How the spectrum is estimated.
    n_cycles : float | "auto"
        The Morlet wavelets' cycles, as :class:`SensorConnectivity` takes them.
    n_freqs : int
        The wavelets' frequencies across ``frange``.
    signed : bool
        Keep the sign of a signed measure, which says which ROI leads. ``False``
        feeds back its magnitude.
    mri_resolution : bool
        For a volume atlas, whether the ROIs are taken at the MRI's resolution.
    """

    name = "source_connectivity"

    def __init__(
        self,
        frange=(8, 13),
        rois=("transversetemporal-lh", "transversetemporal-rh"),
        pairs=(("transversetemporal-lh", "transversetemporal-rh"),),
        atlas=None,
        method="coh",
        inverse_method="dSPM",
        mode="cwt_morlet",
        n_cycles=5,
        n_freqs=6,
        signed=False,
        mri_resolution=True,
        **legacy,
    ):
        self.frange = tuple(frange)
        self.rois = rois
        self.pairs = None if pairs is None else [tuple(p) for p in pairs]
        self.atlas = atlas
        self.method = method
        self.inverse_method = inverse_method
        self.mode = mode
        self.n_cycles = n_cycles
        self.n_freqs = n_freqs
        self.signed = signed
        self.mri_resolution = mri_resolution
        self._take_legacy(legacy)

    def prepare(self, ctx):
        self._prepare_source(ctx, self.inverse_method, "inverse_method")
        roi_names = [roi.name for roi in self._rois]
        pairs = self.pairs
        if not pairs:
            if len(roi_names) != 2:
                raise ValueError(
                    f"source_connectivity needs 'pairs' when more than two ROIs are "
                    f"configured; got {len(roi_names)} ROIs {roi_names} and no pairs. "
                    'Example: pairs: [["Broca", "Wernicke"]]'
                )
            pairs = [roi_names]  # two ROIs, one obvious connection
        seeds, targets = [], []
        for pair in pairs:
            if len(pair) != 2:
                raise ValueError(f"Each entry of 'pairs' must name two ROIs, got {pair!r}.")
            for name, bucket in zip(pair, (seeds, targets)):
                if name not in roi_names:
                    raise ValueError(
                        f"Pair member {name!r} is not among the configured ROIs {roi_names}."
                    )
                bucket.append(roi_names.index(name))
        self._indices = (np.array(seeds), np.array(targets))
        if not model_supports_phase(self._model) and self.method in _PHASE_SENSITIVE_METRICS:
            raise ValueError(
                f"Connectivity metric {self.method!r} depends on phase, but "
                f"{self._model!r} produces a magnitude (a free-orientation "
                "estimate combines three orientations by norm). Use "
                "inverse_method='LCMV', or a surface source space."
            )
        self._freqs = np.linspace(self.frange[0], self.frange[1], int(self.n_freqs))
        self._method, self._take_imag = resolve_connectivity_method(self.method)
        self._n_cycles = resolve_n_cycles(self._freqs, self.n_cycles, ctx.n_times / ctx.sfreq)
        self._sfreq = ctx.sfreq
        self._labels = [(roi_names[a], roi_names[b]) for a, b in zip(seeds, targets)]
        self._circle = self._circle_nodes(ctx)

    def _resolved_params(self):
        return {"pairs": [list(p) for p in self._labels]}

    def __call__(self, window):
        con = spectral_connectivity_time(
            data=self._time_courses(window)[np.newaxis],
            freqs=self._freqs,
            indices=self._indices,
            average=False,
            sfreq=self._sfreq,
            fmin=self.frange[0],
            fmax=self.frange[1],
            faverage=True,
            mode=self.mode,
            method=self._method,
            n_cycles=self._n_cycles,
        )
        values = _connectivity_values(con, self._take_imag)
        if not self.signed:
            # imcoh and friends are signed: the sign encodes which region leads.
            # For a reward signal the magnitude is usually what is wanted.
            values = np.abs(values)
        return EdgeValues(
            values.mean(),
            values,
            self._labels,
            self.method,
            space="source",
            signed=bool(self.signed),
            **self._circle,
        )


class SourceGraph(_SourceModality):
    """One learned graph edge's weight between source-space ROIs.

    A graph is learned over all the ROIs from their band-passed time courses.
    Needs a head model, built from the baseline on first use. See
    :ref:`modality-source_graph`.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band-pass applied first, ``(low, high)`` in Hz.
    rois : list of str | list of dict
        The ROIs, as :class:`SourcePower` takes them; at least three.
    pair : (str, str) | None
        The edge fed back, by ROI name. ``None`` takes the first pair of an old
        config file's ``pairs``, else the first two ROIs; such an entry without
        ``pair`` gives ``None``.
    atlas : str | None
        The atlas the ROIs are read from. ``None`` uses the session's.
    inverse_method : {"dSPM", "MNE", "sLORETA", "eLORETA", "LCMV"}
        The inverse method.
    dist_type : str
        The distance between time courses, as :class:`SensorGraph` takes it.
    alpha : float
        The log-degree barrier, > 0.
    beta : float
        The degree-density regularisation, >= 0.
    mri_resolution : bool
        For a volume atlas, whether the ROIs are taken at the MRI's resolution.
    """

    name = "source_graph"
    _legacy_keys = (*_LEGACY_ROI_KEYS, "pairs")

    def __init__(
        self,
        frange=(8, 13),
        rois=(
            "transversetemporal-lh",
            "transversetemporal-rh",
            "superiortemporal-lh",
            "superiortemporal-rh",
        ),
        pair=("transversetemporal-lh", "transversetemporal-rh"),
        atlas=None,
        inverse_method="dSPM",
        dist_type="sqeuclidean",
        alpha=1,
        beta=1,
        mri_resolution=True,
        **legacy,
    ):
        self.frange = tuple(frange)
        self.rois = rois
        self.pair = None if pair is None else tuple(pair)
        self.atlas = atlas
        self.inverse_method = inverse_method
        self.dist_type = dist_type
        self.alpha = alpha
        self.beta = beta
        self.mri_resolution = mri_resolution
        # An old config's `pairs`: its first pair is the edge, when `pair` is not given.
        self._legacy_pairs = legacy.pop("pairs", None)
        if self._legacy_pairs and self.pair is not None:
            # Only an old config file gives them, and then pair=None: here they
            # would be ignored for the pair set, the default included.
            raise TypeError(
                "SourceGraph: 'pairs' is an old config file's key, ignored when 'pair' "
                "is set; give the edge as 'pair' instead."
            )
        self._take_legacy(legacy)

    def prepare(self, ctx):
        self._prepare_source(ctx, self.inverse_method, "inverse_method")
        roi_names = [roi.name for roi in self._rois]
        if len(roi_names) < 3:
            # Over two nodes a learned graph is one edge, whose weight does not
            # depend on the data: the distances are scaled by their own size.
            raise ValueError(
                f"source_graph learns a graph over ROIs and needs at least three; got "
                f"{roi_names}. With two, its one edge would weigh the same in every window."
            )
        pair = self.pair
        if pair is None:
            pair = self._legacy_pairs[0] if self._legacy_pairs else roi_names[:2]
        missing = [name for name in pair if name not in roi_names]
        if missing:
            raise ValueError(f"Edge member(s) {missing} are not among the ROIs {roi_names}.")
        self._edge = (roi_names.index(pair[0]), roi_names.index(pair[1]))
        self._sos = _bandpass(ctx, self.frange)
        self._weights = _graph_params({"alpha": self.alpha, "beta": self.beta}, ctx.name)
        self._labels = [tuple(pair)]
        self._circle = self._circle_nodes(ctx)

    def _resolved_params(self):
        # Not an old config's pairs: the report would list them, not the edge used.
        return {"pair": list(self._labels[0]), "pairs": None}

    def __call__(self, window):
        graph = learn_graph(
            sosfiltfilt(self._sos, self._time_courses(window)),
            dist_type=self.dist_type,
            **self._weights,
        )
        value = float(graph[self._edge[0], self._edge[1]])
        return EdgeValues(value, [value], self._labels, "graph", space="source", **self._circle)


for _cls in (
    SensorPower,
    BandRatio,
    ErdErs,
    Laterality,
    LateralityErdErs,
    IndividualPeakPower,
    Hjorth,
    SpectralCentroid,
    ArgmaxFreq,
    PeakAlphaFreq,
    Scp,
    Entropy,
    InstantaneousPhase,
    Microstates,
    SensorConnectivity,
    ConnectivityRatio,
    CfcSensor,
    SensorGraph,
    SourcePower,
    SourceConnectivity,
    SourceGraph,
):
    register_modality(_cls)
del _cls
