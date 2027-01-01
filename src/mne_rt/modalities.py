"""The built-in neurofeedback modalities, one :class:`~mne_rt.Modality` class each.

Each is registered by its name, which ``record_main(modality=...)`` takes, and
takes its defaults from its constructor. What they read from the stream (its
acquired channels, its baseline, and the head model the source-space ones
share) reaches them through the session's :class:`~mne_rt.SessionContext`.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import warnings
from collections.abc import Iterable, Mapping
from pathlib import Path
from warnings import warn

import numpy as np
from mne.minimum_norm import read_inverse_operator
from mne_connectivity import spectral_connectivity_time
from mne_features.univariate import (
    compute_app_entropy,
    compute_samp_entropy,
    compute_spect_entropy,
    compute_svd_entropy,
)
from scipy.optimize import curve_fit
from scipy.signal import butter, sosfiltfilt, welch

from mne_rt import _microstates as microstate_tools
from mne_rt._graph import learn_graph
from mne_rt._logging import logger
from mne_rt._modality import Modality, _outside_stacklevel, register_modality
from mne_rt._spectral import (
    band_power,
    butter_bandpass,
    check_connectivity_kw,
    compute_instantaneous_phase,
    estimate_aperiodic_component,
    mne_band_power,
    resolve_connectivity_method,
    resolve_n_cycles,
    spectrum,
)
from mne_rt.source import SourceModel, _roi_sides, atlas_nodes, resolve_rois

#: Inverse solutions the source-space modalities accept.
_SOURCE_METHODS = frozenset({"MNE", "dSPM", "sLORETA", "eLORETA", "LCMV"})
#: A band power's display scale, by the stream's data type: V²/Hz or T²/Hz.
_POWER_SCALE = {"eeg": 1e-12, "meg": 1e-24}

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


class _ModalityMixin:
    """What the stream gives the modalities: its channels and its head model.

    Mixed into :class:`~mne_rt.RTStream`, and not API. Each
    modality is a :class:`~mne_rt.Modality` class of its own, such as
    :class:`SensorPower`, and reaches the stream through the session's
    :class:`~mne_rt.SessionContext`; the source-space ones build their head
    model here, once, and share it.

    Notes
    -----
    All methods are private (single-underscore prefix). The modalities are
    listed under :ref:`modalities <modalities>`; a modality of your own is a
    :class:`~mne_rt.Modality` subclass.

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
        :class:`~mne_rt.preprocessing.RTMaxwellFilter` needs them marked in order to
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


# Modalities written as classes. Each runs as record_main(modality="<name>"),
# its defaults are its constructor's, and what can be refused is refused in
# prepare, before the session.


class _BuiltinModality(Modality):
    """A modality of MNE-RT's own: a window it raises on ends the run, as it always has."""

    _lenient = False


def _check_band(ctx, param: str, band, method: str, relative: bool = False, method_kw=None) -> None:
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
            band_power(probe, ctx.sfreq, tuple(band), method, relative, method_kw)
    except TypeError as err:  # an option the method does not take
        raise TypeError(
            f"{ctx.name}: method_kw={method_kw!r} with method={method!r}: {err}"
        ) from None
    except ValueError as err:
        if method_kw and _computes(probe, ctx.sfreq, band, method, relative):
            # The band is fine without them: the options are what fails.
            raise ValueError(f"{ctx.name}: method_kw={method_kw!r}: {err}") from None
        raise ValueError(
            f"{ctx.name}: {param}={list(band)} cannot be computed on {seconds} "
            f"with method={method!r}. {err}"
        ) from None


@contextlib.contextmanager
def _on_the_baseline(ctx, method_kw, baseline):
    """An option fitted to the windows' length (an FFT's n_fft, an array window)
    that the longer baseline cannot take: refused before the session, saying so."""
    try:
        yield
    except (TypeError, ValueError) as err:
        if not method_kw:
            raise
        raise ValueError(
            f"{ctx.name}: method_kw={method_kw!r} cannot be used on the baseline "
            f"({baseline.shape[-1]} samples) as on the windows ({ctx.n_times}): {err}"
        ) from None


def _computes(probe, sfreq, band, method, relative) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            band_power(probe, sfreq, tuple(band), method, relative)
    except ValueError:
        return False
    return True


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


def _band_power(window, sfreq, frange, method, relative=False, method_kw=None) -> float:
    return float(band_power(window, sfreq, frange, method, relative, method_kw).mean())


class SensorPower(_BuiltinModality):
    r"""Mean band power across channels.

    Run it by name, ``modality="sensor_power"``, or as an instance with parameters
    of its own.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band, ``(low, high)`` in Hz.
    method : {"welch", "fft", "periodogram", "multitaper"}
        How each window's spectrum is estimated.
    relative : bool
        Whether to divide by the window's total power.
    method_kw : dict | None
        Options for the spectrum's estimate, as MNE's ``compute_psd(method_kw=)``:
        :func:`scipy.signal.welch`'s for ``"welch"`` (``nperseg``, ``noverlap``,
        ``window``; 256-sample segments by default, or the window if shorter),
        :func:`scipy.signal.periodogram`'s for ``"periodogram"``,
        :func:`mne.time_frequency.psd_array_multitaper`'s for ``"multitaper"``
        (``bandwidth``, ``adaptive``), and ``window`` or ``n_fft`` for ``"fft"``.
        An option the method does not take is refused before the session.

        .. versionadded:: 1.4.0

    Notes
    -----
    Spectral power within a target frequency band, averaged over the channels.
    For each channel :math:`i`, the one-sided power spectral density
    :math:`S_i(f)` is estimated by ``method``. The channel's band power is the
    sum of its bins in the band :math:`[f_1, f_2]` times the frequency
    resolution :math:`\Delta f`, which is the signal's variance in the band
    (in V² for EEG), whatever the method; it is then averaged over the
    :math:`N_\mathrm{ch}` channels:

    .. math::

       P = \frac{1}{N_\mathrm{ch}} \sum_{i=1}^{N_\mathrm{ch}}
           \Delta f \sum_{f \,\in\, \mathcal{F}} S_i(f)

    where :math:`\mathcal{F}` is the set of discrete frequency bins in the band.
    With ``relative=True``, each channel's sum is divided by its sum over the
    whole spectrum instead.
    """

    name = "sensor_power"
    _nf_scale = 1e-12  # V² for EEG; set for MEG in prepare

    def __init__(self, frange=(8, 13), method="welch", relative=False, method_kw=None):
        self.frange = tuple(frange)
        self.method = method
        self.relative = relative
        self.method_kw = method_kw

    def _nf_for_session(self, ctx):
        self._nf_scale = _POWER_SCALE[getattr(ctx.stream, "data_type", "eeg")]

    def prepare(self, ctx):
        _check_band(ctx, "frange", self.frange, self.method, self.relative, self.method_kw)
        self._sfreq = ctx.sfreq
        self._kw = dict(self.method_kw or {})

    def __call__(self, window):
        return _band_power(window, self._sfreq, self.frange, self.method, self.relative, self._kw)


class BandRatio(_BuiltinModality):
    r"""Ratio of the mean power in two bands.

    Run it by name, ``modality="band_ratio"``, or as an instance with parameters
    of its own.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange_1 : tuple of float
        The numerator's band, ``(low, high)`` in Hz.
    frange_2 : tuple of float
        The denominator's band.
    method : {"welch", "fft", "periodogram", "multitaper"}
        How each window's spectrum is estimated.
    method_kw : dict | None
        Options for the spectrum's estimate, as MNE's ``compute_psd(method_kw=)``:
        :func:`scipy.signal.welch`'s for ``"welch"`` (``nperseg``, ``noverlap``,
        ``window``; 256-sample segments by default, or the window if shorter),
        :func:`scipy.signal.periodogram`'s for ``"periodogram"``,
        :func:`mne.time_frequency.psd_array_multitaper`'s for ``"multitaper"``
        (``bandwidth``, ``adaptive``), and ``window`` or ``n_fft`` for ``"fft"``.
        An option the method does not take is refused before the session.

        .. versionadded:: 1.4.0

    Notes
    -----
    Ratio of mean band power in two frequency bands.
    Let :math:`P_1` and :math:`P_2` denote the mean band powers (computed as in
    :class:`~mne_rt.modalities.SensorPower`) for bands :math:`[f_{1a}, f_{1b}]` and
    :math:`[f_{2a}, f_{2b}]`, respectively:

    .. math::

       R = \frac{P_1}{P_2}

    A common example is the theta/beta ratio used as an index of attentional
    engagement.
    """

    name = "band_ratio"
    _nf_scale = 4.0

    def __init__(self, frange_1=(8, 13), frange_2=(4, 8), method="welch", method_kw=None):
        self.frange_1 = tuple(frange_1)
        self.frange_2 = tuple(frange_2)
        self.method = method
        self.method_kw = method_kw

    def prepare(self, ctx):
        _check_band(ctx, "frange_1", self.frange_1, self.method, method_kw=self.method_kw)
        _check_band(ctx, "frange_2", self.frange_2, self.method, method_kw=self.method_kw)
        self._sfreq = ctx.sfreq
        self._kw = dict(self.method_kw or {})

    def __call__(self, window):
        bp1 = _band_power(window, self._sfreq, self.frange_1, self.method, method_kw=self._kw)
        bp2 = _band_power(window, self._sfreq, self.frange_2, self.method, method_kw=self._kw)
        return float(bp1 / (bp2 + 1e-30))


class ErdErs(_BuiltinModality):
    r"""Band power's change from the baseline's, in percent.

    Negative is desynchronisation (ERD), positive synchronisation (ERS).

    Run it by name, ``modality="erd_ers"``, or as an instance with parameters
    of its own.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band, ``(low, high)`` in Hz.
    method : {"welch", "fft", "periodogram", "multitaper"}
        How the spectrum is estimated, on the baseline and on each window.
    method_kw : dict | None
        Options for the spectrum's estimate, as MNE's ``compute_psd(method_kw=)``:
        :func:`scipy.signal.welch`'s for ``"welch"`` (``nperseg``, ``noverlap``,
        ``window``; 256-sample segments by default, or the window if shorter),
        :func:`scipy.signal.periodogram`'s for ``"periodogram"``,
        :func:`mne.time_frequency.psd_array_multitaper`'s for ``"multitaper"``
        (``bandwidth``, ``adaptive``), and ``window`` or ``n_fft`` for ``"fft"``.
        An option the method does not take is refused before the session.

        .. versionadded:: 1.4.0

    Notes
    -----
    Event-related desynchronisation (ERD) and event-related synchronisation (ERS)
    quantify power changes relative to a resting-state baseline
    :footcite:p:`pfurtscheller1999event`.
    Let :math:`B` be the mean band power computed from the baseline recording and
    :math:`P` the mean band power in the current analysis window:

    .. math::

       \mathrm{ERD/ERS} = \frac{P - B}{B} \times 100\;\%

    Negative values indicate desynchronisation (power decrease); positive values
    indicate synchronisation (power increase).

    References
    ----------
    .. footbibliography::
    """

    name = "erd_ers"
    _nf_scale = 50.0
    needs = ("baseline",)

    def __init__(self, frange=(8, 13), method="welch", method_kw=None):
        self.frange = tuple(frange)
        self.method = method
        self.method_kw = method_kw

    def prepare(self, ctx):
        _check_band(ctx, "frange", self.frange, self.method, method_kw=self.method_kw)
        self._kw = dict(self.method_kw or {})
        self._sfreq = ctx.sfreq
        baseline = ctx.stream.raw_baseline.get_data(picks=ctx.info["ch_names"])
        with _on_the_baseline(ctx, self.method_kw, baseline):
            self._baseline_power = _band_power(
                baseline, ctx.sfreq, self.frange, self.method, method_kw=self._kw
            )

    def __call__(self, window):
        now = _band_power(window, self._sfreq, self.frange, self.method, method_kw=self._kw)
        return float((now - self._baseline_power) / (self._baseline_power + 1e-300) * 100.0)


class Laterality(_BuiltinModality):
    r"""Log power of the right hemisphere's channels minus the left's.

    Positive is right dominance. Channels are sided by the 10-20 convention
    (odd numbers left, even right).

    Run it by name, ``modality="laterality"``, or as an instance with parameters
    of its own.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band, ``(low, high)`` in Hz.
    method : {"welch", "fft", "periodogram", "multitaper"}
        How each window's spectrum is estimated.
    method_kw : dict | None
        Options for the spectrum's estimate, as MNE's ``compute_psd(method_kw=)``:
        :func:`scipy.signal.welch`'s for ``"welch"`` (``nperseg``, ``noverlap``,
        ``window``; 256-sample segments by default, or the window if shorter),
        :func:`scipy.signal.periodogram`'s for ``"periodogram"``,
        :func:`mne.time_frequency.psd_array_multitaper`'s for ``"multitaper"``
        (``bandwidth``, ``adaptive``), and ``window`` or ``n_fft`` for ``"fft"``.
        An option the method does not take is refused before the session.

        .. versionadded:: 1.4.0

    Notes
    -----
    Inter-hemispheric log power asymmetry between right and left electrode sets.
    Let :math:`P_R` and :math:`P_L` be the mean band powers of the right- and
    left-hemisphere channels, respectively:

    .. math::

       \mathrm{LAT} = \log\!\left(\frac{P_R}{P_L}\right)

    Positive values reflect greater right-hemisphere power; negative values
    reflect greater left-hemisphere power.
    The logarithmic transformation renders the index symmetric around zero.
    """

    name = "laterality"
    _nf_scale = 2.0

    def __init__(self, frange=(8, 13), method="welch", method_kw=None):
        self.frange = tuple(frange)
        self.method = method
        self.method_kw = method_kw

    def prepare(self, ctx):
        _check_band(ctx, "frange", self.frange, self.method, method_kw=self.method_kw)
        self._kw = dict(self.method_kw or {})
        self._sfreq = ctx.sfreq
        self._left, self._right = _hemispheres(ctx.info["ch_names"], ctx.name)

    def __call__(self, window):
        left = _band_power(
            window[self._left], self._sfreq, self.frange, self.method, method_kw=self._kw
        )
        right = _band_power(
            window[self._right], self._sfreq, self.frange, self.method, method_kw=self._kw
        )
        return float(np.log(right + 1e-300) - np.log(left + 1e-300))


class LateralityErdErs(_BuiltinModality):
    r"""The right hemisphere's ERD/ERS minus the left's, each from its own baseline.

    Right-hand motor imagery desynchronises the left hemisphere, so the value
    falls during the task.

    Run it by name, ``modality="laterality_erd_ers"``, or as an instance with parameters
    of its own.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band, ``(low, high)`` in Hz.
    method : {"welch", "fft", "periodogram", "multitaper"}
        How the spectrum is estimated, on the baseline and on each window.
    method_kw : dict | None
        Options for the spectrum's estimate, as MNE's ``compute_psd(method_kw=)``:
        :func:`scipy.signal.welch`'s for ``"welch"`` (``nperseg``, ``noverlap``,
        ``window``; 256-sample segments by default, or the window if shorter),
        :func:`scipy.signal.periodogram`'s for ``"periodogram"``,
        :func:`mne.time_frequency.psd_array_multitaper`'s for ``"multitaper"``
        (``bandwidth``, ``adaptive``), and ``window`` or ``n_fft`` for ``"fft"``.
        An option the method does not take is refused before the session.

        .. versionadded:: 1.4.0

    Notes
    -----
    ERD/ERS-based laterality index — the difference of the ERD/ERS values
    computed separately for the right and left hemisphere electrode sets:

    .. math::

       \mathrm{LAT}_{\mathrm{ERD/ERS}} =
           \mathrm{ERD/ERS}_\mathrm{right} - \mathrm{ERD/ERS}_\mathrm{left}

    This measure combines baseline normalisation (from ERD/ERS) with hemispheric
    asymmetry (from laterality) and is particularly useful for motor-imagery
    neurofeedback and BCI applications.
    """

    name = "laterality_erd_ers"
    _nf_scale = 50.0
    needs = ("baseline",)

    def __init__(self, frange=(8, 13), method="welch", method_kw=None):
        self.frange = tuple(frange)
        self.method = method
        self.method_kw = method_kw

    def prepare(self, ctx):
        _check_band(ctx, "frange", self.frange, self.method, method_kw=self.method_kw)
        self._kw = dict(self.method_kw or {})
        self._sfreq = ctx.sfreq
        self._left, self._right = _hemispheres(ctx.info["ch_names"], ctx.name)
        baseline = ctx.stream.raw_baseline.get_data(picks=ctx.info["ch_names"])
        with _on_the_baseline(ctx, self.method_kw, baseline):
            self._base_left = _band_power(
                baseline[self._left], ctx.sfreq, self.frange, self.method, method_kw=self._kw
            )
            self._base_right = _band_power(
                baseline[self._right], ctx.sfreq, self.frange, self.method, method_kw=self._kw
            )

    def __call__(self, window):
        left = _band_power(
            window[self._left], self._sfreq, self.frange, self.method, method_kw=self._kw
        )
        right = _band_power(
            window[self._right], self._sfreq, self.frange, self.method, method_kw=self._kw
        )
        erd_left = (left - self._base_left) / (self._base_left + 1e-300) * 100.0
        erd_right = (right - self._base_right) / (self._base_right + 1e-300) * 100.0
        return float(erd_right - erd_left)


class IndividualPeakPower(_BuiltinModality):
    r"""Power within 2 Hz of the participant's own peak frequency.

    The peak is the strongest in ``frange`` above the baseline's aperiodic
    background, fitted once before the session.

    Run it by name, ``modality="individual_peak_power"``, or as an instance with parameters
    of its own.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        Where to look for the peak, ``(low, high)`` in Hz.
    method : {"welch", "multitaper"}
        How the spectrum is estimated: the baseline's, whose aperiodic
        background is fitted (specparam), as :meth:`mne.io.Raw.compute_psd`
        takes it, and each window's.
    method_kw : dict | None
        Options for both spectra, as :meth:`mne.io.Raw.compute_psd` takes them
        (``n_fft``, ``n_per_seg``, ``n_overlap``, ``window`` for Welch;
        ``bandwidth`` for multitaper). Given, each window's spectrum is MNE's
        with them, as the baseline's; without, ``method``'s as
        :class:`SensorPower` estimates it (scipy's Welch by default). An option the windows cannot take, such as an
        FFT longer than them, is refused before the session.

        .. versionadded:: 1.4.0

    Notes
    -----
    Power around the participant's own spectral peak. Once, on the baseline, the
    `FOOOF / specparam <https://fooof-tools.github.io/fooof>`_ model
    :footcite:p:`donoghue2020parameterizing` separates the spectrum into an
    aperiodic (1/f) component and Gaussian peaks:

    .. math::

       \log S(f) = L(f) + \sum_{k} G_k(f)

    The centre :math:`\mu` of the strongest peak inside the target band (the
    highest above the aperiodic fit) is the individual peak frequency; if the
    band holds none, its middle is used, with a warning. In each window, the
    feature value is then
    the band power, as in :class:`~mne_rt.modalities.SensorPower`, over
    :math:`[\mu - 2, \mu + 2]` Hz. Requires
    :meth:`~mne_rt.RTStream.record_baseline`.

    References
    ----------
    .. footbibliography::
    """

    name = "individual_peak_power"
    _nf_scale = 1e-12  # as sensor_power's
    needs = ("baseline",)
    _half_width = 2.0

    def __init__(self, frange=(8, 13), method="welch", method_kw=None):
        self.frange = tuple(frange)
        self.method = method
        self.method_kw = method_kw

    def _nf_for_session(self, ctx):
        self._nf_scale = _POWER_SCALE[getattr(ctx.stream, "data_type", "eeg")]

    def prepare(self, ctx):
        _, peaks = estimate_aperiodic_component(
            raw_baseline=ctx.stream.raw_baseline,
            picks=ctx.picks,
            method=self.method,
            method_kw=self.method_kw,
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
        self._sfreq = ctx.sfreq
        self._kw = dict(self.method_kw or {})
        if not self._kw:
            _check_band(ctx, "the peak's band", self._band, self.method)
            return
        probe = np.random.default_rng(0).standard_normal((1, ctx.n_times))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # The estimate alone: a subclass's __call__ is not run before the session.
                mne_band_power(probe, ctx.sfreq, self._band, self.method, self._kw)
        except (TypeError, ValueError) as err:
            raise type(err)(
                f"{ctx.name}: the peak's band {[round(f, 2) for f in self._band]} Hz with "
                f"method={self.method!r}, method_kw={self.method_kw!r} on "
                f"{ctx.n_times}-sample windows: {err}"
            ) from None

    def __call__(self, window):
        if not self._kw:  # method's estimate, as sensor_power's
            return _band_power(window, self._sfreq, self._band, self.method)
        # With options, MNE's estimate takes them as the baseline's did.
        return float(mne_band_power(window, self._sfreq, self._band, self.method, self._kw).mean())


# Time domain and spectral shape


def _bandpass(ctx, frange):
    """The order-5 Butterworth band-pass the time-domain modalities filter with."""
    return butter_bandpass(frange[0], frange[1], ctx.sfreq, order=5)


def _baseline_rows(ctx):
    """The baseline's data, cut to the windows' rows."""
    return ctx.stream.raw_baseline.get_data(picks=ctx.info["ch_names"])


class Hjorth(_BuiltinModality):
    r"""Hjorth mobility or complexity, averaged over channels.

    Mobility, in Hz, follows the dominant frequency; complexity is 1 for a
    pure sine and grows as the signal gets irregular.

    Run it by name, ``modality="hjorth"``, or as an instance with parameters
    of its own.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band-pass applied first, ``(low, high)`` in Hz.
    measure : {"complexity", "mobility"}
        Which parameter to feed back.

    Notes
    -----
    Hjorth parameters are pure time-domain descriptors computed from the variance
    of a signal :math:`x(t)` and its successive derivatives. :footcite:p:`hjorth1970eeg`

    Let :math:`x_i` denote channel :math:`i` after band-pass filtering in
    ``frange`` (a 5th-order Butterworth, run forward and backward, so zero-phase).
    Define sample variances:

    .. math::

       \sigma^2_x = \operatorname{Var}(x), \quad
       \sigma^2_{x'} = \operatorname{Var}\!\left(\tfrac{dx}{dt}\right), \quad
       \sigma^2_{x''} = \operatorname{Var}\!\left(\tfrac{d^2x}{dt^2}\right).

    The three Hjorth parameters are:

    .. math::

       \text{Activity}  &= \sigma^2_x \\[4pt]
       \text{Mobility}  &= \sqrt{\frac{\sigma^2_{x'}}{\sigma^2_x}} \\[4pt]
       \text{Complexity}&= \frac{\sqrt{\sigma^2_{x''}/\sigma^2_{x'}}}
                                 {\sqrt{\sigma^2_{x'}/\sigma^2_x}}

    **Mobility** approximates the dominant frequency of the signal; **Complexity**
    quantifies how closely the signal resembles a pure sine wave, a pure
    oscillation having Complexity ≈ 1.

    MNE-RT reports one of them, averaged over the selected channels: ``measure``
    is ``"complexity"`` (default) or ``"mobility"``, given in Hz
    (:math:`\text{Mobility} / 2\pi`, the derivatives being per second).

    References
    ----------
    .. footbibliography::
    """

    name = "hjorth"
    _nf_scale = 2.0  # complexity, 1 for a sine; mobility's is set in prepare

    def __init__(self, frange=(8, 13), measure="complexity"):
        self.frange = tuple(frange)
        self.measure = measure

    def _nf_for_session(self, ctx):
        if self.measure == "mobility":
            self._nf_scale = 13.0  # Hz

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
    r"""The spectrum's centre of mass within a band, in Hz, averaged over channels.

    It rises as activity shifts towards the band's upper edge.

    Run it by name, ``modality="spectral_centroid"``, or as an instance with parameters
    of its own.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band, ``(low, high)`` in Hz.
    method : {"fft", "welch", "periodogram", "multitaper"}
        How the spectrum is estimated: ``"fft"`` is the window's untapered FFT,
        one segment; the others as :class:`SensorPower` takes them.

        .. versionadded:: 1.4.0
    method_kw : dict | None
        Options for that estimate, as :class:`SensorPower` takes them; ``"fft"``
        takes none. Refused before the session when the method does not take them.

        .. versionadded:: 1.4.0

    Notes
    -----
    The spectral centroid estimates the *centre of mass* of the power spectrum
    within a frequency band, giving a single-number proxy for the dominant
    frequency of the signal at any given moment.

    Given channel data :math:`x_i(t)` and its power spectrum :math:`S_i(f)`,
    by default the squared magnitude of the window's FFT (untapered, one
    segment, so :math:`1/\text{winsize}` Hz apart), the spectral centroid for channel
    :math:`i` is:

    .. math::

       f_{\mathrm{centroid},i} =
       \frac{\displaystyle\sum_{f \,\in\, [f_1,\, f_2]} f\; S_i(f)}
            {\displaystyle\sum_{f \,\in\, [f_1,\, f_2]} S_i(f)}

    MNE-RT reports the **mean centroid across channels** in the selected electrode
    set as the feature value:

    .. math::

       SC = \frac{1}{N_{\mathrm{ch}}} \sum_{i=1}^{N_{\mathrm{ch}}}
            f_{\mathrm{centroid},i}

    :math:`SC` shifts upward when neural activity moves toward the upper edge of
    the band (e.g., during cognitive load in the alpha band) and downward when
    activity consolidates near the lower edge.
    """

    name = "spectral_centroid"
    _nf_scale = 5.0

    def __init__(self, frange=(8, 13), method="fft", method_kw=None):
        self.frange = tuple(frange)
        self.method = method
        self.method_kw = method_kw

    def prepare(self, ctx):
        self._kw = dict(self.method_kw or {})
        self._sfreq = ctx.sfreq
        if self.method == "fft":
            if self._kw:
                raise ValueError(
                    f"{ctx.name}: method='fft' is the window's untapered FFT and takes no "
                    "method_kw; use 'periodogram' for a tapered one."
                )
            freqs = np.fft.rfftfreq(ctx.n_times, d=1.0 / ctx.sfreq)
        else:
            probe = np.random.default_rng(0).standard_normal((1, ctx.n_times))
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    freqs, _ = spectrum(probe, ctx.sfreq, self.method, self._kw)
            except (TypeError, ValueError) as err:
                raise type(err)(
                    f"{ctx.name}: method={self.method!r}, method_kw={self.method_kw!r}: {err}"
                ) from None
        self._mask = (freqs >= self.frange[0]) & (freqs <= self.frange[1])
        if self._mask.sum() < 2:  # one bin's centroid is its frequency, whatever the data
            raise ValueError(
                f"{ctx.name}: frange={list(self.frange)} holds fewer than two frequency bins of "
                f"{ctx.n_times / ctx.sfreq:g} s windows with method={self.method!r} "
                f"(resolution {freqs[1] - freqs[0]:.3g} Hz): widen it, use longer windows "
                "or longer segments."
            )
        self._freqs = freqs[self._mask]

    def __call__(self, window):
        if self.method == "fft":
            psd = np.abs(np.fft.rfft(window, axis=1)) ** 2
        else:
            psd = spectrum(window, self._sfreq, self.method, self._kw)[1]
        psd_band = psd[:, self._mask]
        total = psd_band.sum(axis=1, keepdims=True) + 1e-300
        return float(((psd_band * self._freqs[np.newaxis, :]).sum(axis=1) / total.squeeze()).mean())


def _gaussian(x, a, mu, sigma):
    return a * np.exp(-((x - mu) ** 2) / (2 * sigma**2))


class ArgmaxFreq(_BuiltinModality):
    r"""The peak frequency above the 1/f background, from a Gaussian fit.

    The background is fitted on the baseline once, before the session; each
    window's band, less that background, is fitted with a Gaussian whose centre
    is the value. A window with no peak above the background gives 0 Hz, with a
    warning.

    Run it by name, ``modality="argmax_freq"``, or as an instance with parameters
    of its own.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        Where the peak is sought, ``(low, high)`` in Hz.
    method : {"welch", "multitaper"}
        How the baseline's background is fitted.
    method_kw : dict | None
        Options for the baseline's spectrum, passed with ``method`` to
        :meth:`mne.io.Raw.compute_psd` (``n_fft``, ``n_per_seg`` for Welch;
        ``bandwidth`` for multitaper).

        .. versionadded:: 1.4.0

    Notes
    -----
    The frequency of the spectral peak within the target band, above the 1/f
    background. The aperiodic component :math:`L(f) = 10^{b} / f^{\chi}` is fitted
    once on the baseline's spectrum (``method``) with FOOOF
    :footcite:p:`donoghue2020parameterizing`, over a range covering the band. In
    each window, the Hann-windowed spectrum :math:`S(f)`, in the same units and
    averaged across channels, has it removed, and a Gaussian with
    :math:`a \geq 0` and :math:`f_1 \leq \mu \leq f_2` is fitted to what is left:

    .. math::

       S(f) - L(f) \approx a \exp\!\left(-\frac{(f - \mu)^2}{2\sigma^2}\right),
       \qquad f \in [f_1, f_2]

    The feature value is the centre :math:`\mu`, so it is not limited to the
    spectrum's frequency bins. A window with nothing above the background reads
    0 Hz, with a warning. The band needs at least three frequency bins at the
    window length. Requires :meth:`~mne_rt.RTStream.record_baseline`; the
    background comes from the uncorrected baseline, so with artifact correction
    that changes the spectrum's level, the peak is found less reliably.

    This feature tracks shifts in the dominant oscillatory peak, for example the
    individual alpha frequency (IAF) during rest or task conditions.

    References
    ----------
    .. footbibliography::
    """

    name = "argmax_freq"
    _nf_scale = 8.0
    needs = ("baseline",)

    def __init__(self, frange=(8, 13), method="welch", method_kw=None):
        self.frange = tuple(frange)
        self.method = method
        self.method_kw = method_kw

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
            method_kw=self.method_kw,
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
    r"""The strongest frequency in a band, smoothed from window to window.

    Each window's spectrum, averaged over channels, gives a peak; the value is
    an exponential moving average of the peaks, started from the baseline's
    peak when there is a baseline.

    Run it by name, ``modality="peak_alpha_freq"``, or as an instance with parameters
    of its own.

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
    method_kw : dict | None
        With ``method="welch"``, options for :func:`scipy.signal.welch`
        (``nperseg``, ``noverlap``, ``window``; segments as long as the window
        by default). ``method="fft"`` takes none.

        .. versionadded:: 1.4.0

    Notes
    -----
    Real-time tracker of the individual peak alpha frequency (PAF), smoothed
    with an exponential moving average (EMA) across consecutive analysis windows.

    In each window the channels are averaged into one signal :math:`\bar{x}`,
    whose spectrum :math:`S_{\bar{x}}(f)` is estimated, by Welch's method with
    segments as long as the window for ``method="welch"`` (so
    :math:`1/\text{winsize}` Hz apart, for the baseline's starting estimate
    too) and by the squared magnitude of its FFT otherwise (the baseline's
    then over its whole length, so on a finer grid); the frequency with maximum
    power within the search band :math:`[f_1, f_2]` is identified:

    .. math::

       f^*_t = \operatorname*{argmax}_{f \in [f_1, f_2]}\; S_{\bar{x}}(f)

    The instantaneous estimate is smoothed by an EMA with coefficient
    :math:`\alpha \in [0, 1)`:

    .. math::

       \widehat{f}^\mathrm{PAF}_t =
           \alpha\,\widehat{f}^\mathrm{PAF}_{t-1}
           + (1 - \alpha)\,f^*_t

    At :math:`\alpha = 0` the output is the raw instantaneous peak; at
    :math:`\alpha = 0.99` the estimate changes very slowly, acting as a
    long-term personalised frequency anchor.

    The estimate starts at the baseline's peak, or at the band's middle without
    a baseline, and each session's copy of the modality tracks it afresh.
    """

    name = "peak_alpha_freq"
    _nf_scale = 13.0

    def __init__(self, frange=(7, 13), method="welch", smoothing=0.85, method_kw=None):
        self.frange = tuple(frange)
        self.method = method
        self.smoothing = smoothing
        self.method_kw = method_kw

    def _peak(self, signal, fallback):
        if self.method == "welch":
            kw = dict(self._kw)
            if isinstance(kw.get("window", "hann"), (str, tuple)):  # an array sets the segment
                kw.setdefault("nperseg", min(self._nperseg, signal.shape[-1]))
            freqs, psd = welch(signal, fs=self._sfreq, **kw)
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
        self._kw = dict(self.method_kw or {})
        if self._kw and self.method != "welch":
            raise ValueError(
                f"{ctx.name}: method_kw is for method='welch'; method='fft' takes none."
            )
        if self._kw.get("nperseg") is not None and self._kw["nperseg"] > ctx.n_times:
            # scipy would shorten it, warning on every window.
            raise ValueError(
                f"{ctx.name}: method_kw nperseg={self._kw['nperseg']} is longer than the "
                f"windows ({ctx.n_times} samples)."
            )
        try:  # an option Welch does not take, refused before the session
            self._peak(np.zeros(ctx.n_times), 0.0)
        except (TypeError, ValueError) as err:
            raise type(err)(f"{ctx.name}: method_kw={self.method_kw!r}: {err}") from None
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
    r"""Slow cortical potential: the mean of the low-passed signal.

    Positive is cortical deactivation, negative activation. With
    ``baseline="trial"``, the value is the shift since the window that ends as
    each marker arrives (or the first later one with a value, with a warning).

    Run it by name, ``modality="scp"``, or as an instance with parameters
    of its own.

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
        marker (or the latest marker in ``trial_markers``).
    trial_markers : iterable of str or int | None
        With ``baseline="trial"``, only these marker names or codes start a new
        trial and reset the reference; other markers are still recorded. ``None``
        starts a trial on every marker.

    Notes
    -----
    Slow cortical potentials (SCP) are ultra-low-frequency shifts in cortical
    excitability with time constants of 0.5 – 10 seconds
    :footcite:p:`birbaumer1990slow`.  The signal is extracted via low-pass
    filtering and channel averaging:

    1. Apply an optional high-pass filter at ``highpass`` Hz (set to 0 for
       DC-coupled acquisition), a 4th-order Butterworth.
    2. Apply a low-pass filter at ``lowpass`` Hz (typically 1 Hz), a
       4th-order Butterworth. Both run forward and backward over the window
       (``sosfiltfilt``), so they shift no phase.
    3. Collapse channels using the selected ``reference`` (``"mean"`` or
       ``"median"``).
    4. Return the mean amplitude of the filtered signal across the window.

    .. math::

       \mathrm{SCP} = \operatorname{mean}\!\bigl(\mathrm{LP}_{f_\mathrm{low}}\{x(t)\}\bigr)

    Positive SCP values reflect cortical deactivation (slow positive shift);
    negative SCP values reflect activation (slow negative shift).

    SCP training rewards a shift from the level at each trial's start
    :footcite:p:`birbaumer1990slow`. With ``baseline="trial"`` (it needs a marker
    stream), each value is the shift from the level just before the latest marker:
    the value of the window that ends as it arrives (or of the session's first
    window). If that window has no value or is rejected, the next one with a value
    is the reference, and the run warns. Give each condition its own protocol so that
    negativity and positivity trials reward opposite directions:

    .. code-block:: python

       nf.record_main(
           duration=300,
           modality="scp",
           modality_params={"scp": {"baseline": "trial"}},
           protocol={"scp": {
               "negativity": ThresholdProtocol(threshold=0.0, direction="down"),
               "positivity": ThresholdProtocol(threshold=0.0, direction="up"),
           }},
           signal_smoothing=1.0,
       )

    References
    ----------
    .. footbibliography::
    """

    name = "scp"
    _nf_scale = 50e-6

    @property
    def _nf_per_trial(self):
        # Each trial's shifts from the level at its marker, not the level itself.
        return self.baseline == "trial"

    @property
    def _nf_trial_markers(self):
        return self.trial_markers

    def __init__(
        self, highpass=0.0, lowpass=1.0, reference="mean", baseline=None, trial_markers=None
    ):
        self.highpass = highpass
        self.lowpass = lowpass
        self.reference = reference
        self.baseline = baseline
        self.trial_markers = trial_markers

    def prepare(self, ctx):
        if self.baseline not in (None, "trial"):
            raise ValueError(f"scp's baseline must be None or 'trial', got {self.baseline!r}.")
        if self.reference not in ("mean", "median"):
            raise ValueError(f"scp's reference must be 'mean' or 'median', got {self.reference!r}.")
        if self.trial_markers is not None:
            if self.baseline != "trial":
                raise ValueError("scp's trial_markers needs baseline='trial'.")
            if isinstance(self.trial_markers, (str, bytes, Mapping)) or not isinstance(
                self.trial_markers, Iterable
            ):
                raise ValueError(
                    "scp's trial_markers must be a non-empty iterable of marker names or codes."
                )
            self.trial_markers = list(self.trial_markers)
            if not self.trial_markers:
                raise ValueError(
                    "scp's trial_markers must be a non-empty iterable of marker names or codes."
                )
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
    r"""Entropy of the band-passed signal, averaged over channels.

    A flat channel has no entropy and is left out.

    Run it by name, ``modality="entropy"``, or as an instance with parameters
    of its own.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band-pass applied first, ``(low, high)`` in Hz.
    method : {"AppEn", "SampEn", "Spectral", "SVD"}
        Approximate, sample, spectral or SVD entropy.
    psd_method : str
        How the spectrum is estimated, with ``method="Spectral"``.
    psd_method_kw : dict | None
        Options for that estimate with ``psd_method="welch"``, as mne-features'
        ``compute_spect_entropy(psd_params=)`` takes them (``welch_n_fft``,
        ``welch_n_per_seg``, ``welch_n_overlap``); refused otherwise.

        .. versionadded:: 1.4.0

    Notes
    -----
    MNE-RT supports four entropy variants that capture different aspects of signal
    complexity, chosen by ``method``: ``"Spectral"`` (default), ``"AppEn"``,
    ``"SampEn"`` and ``"SVD"``. The value is the mean over the selected channels,
    in the method's own units. Each window is first band-passed in ``frange``
    (a 5th-order zero-phase Butterworth).

    **Spectral entropy** — Shannon entropy of the normalised power spectral
    density, in bits:

    .. math::

       H_\mathrm{spec} = -\sum_{f} \tilde{S}(f)\,\log_2\!\bigl(\tilde{S}(f)\bigr)

    where :math:`\tilde{S}(f) = S(f) / \sum_{f'} S(f')` is the normalised PSD
    (treated as a probability distribution over frequencies). Channels whose
    entropy is undefined, such as flat ones, are left out of the mean.

    **Approximate entropy** (ApEn) — regularity statistic for a time series of
    length :math:`N` with embedding dimension :math:`m` and tolerance :math:`r`
    :footcite:p:`pincus1991approximate` (here, as for sample entropy,
    mne-features' :math:`m = 2`, :math:`r = 0.2\,\sigma_x` and the Chebyshev
    distance):

    .. math::

       \operatorname{ApEn}(m, r) =
           \phi^{(m)}(r) - \phi^{(m+1)}(r)

    where :math:`\phi^{(m)}(r) = \frac{1}{N - m + 1} \sum_{i} \log C_i^{(m)}(r)`
    and :math:`C_i^{(m)}(r)` is the fraction of :math:`m`-length template vectors
    within Chebyshev distance :math:`r` of the :math:`i`-th template.

    **Sample entropy** (SampEn) — a bias-corrected alternative that excludes
    self-matches :footcite:p:`richman2000physiological`:

    .. math::

       \operatorname{SampEn}(m, r) =
           -\log\!\left(\frac{B^{(m+1)}}{A^{(m)}}\right)

    where :math:`A^{(m)}` counts matching :math:`m`-length template pairs and
    :math:`B^{(m+1)}` counts matching :math:`(m+1)`-length template pairs
    (self-matches excluded from both).

    **SVD entropy** — Shannon entropy, in bits, of the normalised singular values
    of the signal's delay-embedding matrix: low when a few patterns explain the
    signal, as for a rhythm.

    References
    ----------
    .. footbibliography::
    """

    name = "entropy"
    _nf_scale = 3.0

    def __init__(self, frange=(8, 13), method="Spectral", psd_method="welch", psd_method_kw=None):
        self.frange = tuple(frange)
        self.method = method
        self.psd_method = psd_method
        self.psd_method_kw = psd_method_kw

    def prepare(self, ctx):
        if self.method not in _ENTROPIES:
            raise ValueError(
                f"Unknown entropy method: {self.method!r}. Expected one of {list(_ENTROPIES)}."
            )
        self._sos = _bandpass(ctx, self.frange)
        self._sfreq = ctx.sfreq
        self._psd_kw = dict(self.psd_method_kw) if self.psd_method_kw else None
        if self._psd_kw is not None and (self.method, self.psd_method) != ("Spectral", "welch"):
            # mne-features takes only Welch's options, and drops them otherwise.
            raise ValueError(
                f"{ctx.name}: psd_method_kw is for method='Spectral' with psd_method='welch', "
                f"not method={self.method!r}, psd_method={self.psd_method!r}."
            )
        if self._psd_kw is not None:
            # mne-features cuts n_fft to the window, and MNE the segment to n_fft,
            # without a word: a length the windows cannot have is refused instead.
            n_fft = self._psd_kw.get("welch_n_fft")  # mne-features' 256 when not given
            if n_fft is not None and n_fft > ctx.n_times:
                raise ValueError(
                    f"{ctx.name}: psd_method_kw welch_n_fft={n_fft} is longer than the "
                    f"windows ({ctx.n_times} samples)."
                )
            per_seg = self._psd_kw.get("welch_n_per_seg")
            n_fft = min(n_fft or 256, ctx.n_times)
            if per_seg is not None and per_seg > n_fft:
                raise ValueError(
                    f"{ctx.name}: psd_method_kw welch_n_per_seg={per_seg} is longer than "
                    f"the FFT it is cut to ({n_fft} samples): set "
                    "welch_n_fft too, no longer than the windows."
                )
            probe = np.random.default_rng(0).standard_normal((1, ctx.n_times))
            try:  # an option mne-features does not take, refused before the session
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    compute_spect_entropy(
                        sfreq=self._sfreq,
                        data=probe,
                        psd_method=self.psd_method,
                        psd_params=self._psd_kw,
                    )
            except (TypeError, ValueError) as err:
                raise ValueError(
                    f"{ctx.name}: psd_method_kw={self.psd_method_kw!r}: {err}"
                ) from None

    def __call__(self, window):
        x = sosfiltfilt(self._sos, window)
        if self.method == "AppEn":
            ents = compute_app_entropy(x)
        elif self.method == "SampEn":
            ents = compute_samp_entropy(x)
        elif self.method == "Spectral":
            with np.errstate(invalid="ignore", divide="ignore"):  # flat channels: left out below
                ents = compute_spect_entropy(
                    sfreq=self._sfreq, data=x, psd_method=self.psd_method, psd_params=self._psd_kw
                )
        else:
            ents = compute_svd_entropy(x)
        ents = np.asarray(ents, dtype=float)
        finite = np.isfinite(ents)
        return float(ents[finite].mean()) if finite.any() else float("nan")


class InstantaneousPhase(_BuiltinModality):
    r"""The analytic signal's phase at the window's last sample, in radians.

    The last sample is where the zero-phase filter and the Hilbert transform
    are least accurate (about 77° off, median, on a clean alpha sine), so this
    is not a phase to time stimulation by.

    Run it by name, ``modality="instantaneous_phase"``, or as an instance with parameters
    of its own.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange : tuple of float
        The band, ``(low, high)`` in Hz.
    channel_indices : list of int | None
        The rows averaged first; ``None`` averages all channels.

    Notes
    -----
    The instantaneous phase and amplitude of the analytic signal in a target
    frequency band, estimated via the Hilbert transform
    :footcite:p:`le2001comparison`.

    The selected channels (``channel_indices``, all by default) are first
    averaged into one time series :math:`x(t)`, which is zero-phase
    bandpass-filtered
    (4th-order Butterworth, via ``sosfiltfilt``) to isolate the target band
    :math:`[f_1, f_2]`, then extended to the analytic signal
    :math:`z(t) = x(t) + i\,\hat{x}(t)`, where :math:`\hat{x}(t)` is the
    Hilbert transform of the filtered signal:

    .. math::

       \phi(t) = \angle\, z(t), \qquad A(t) = |z(t)|

    The feature value is the instantaneous phase :math:`\phi \in [-\pi, \pi]`
    at the *last sample* of the current analysis window. The amplitude
    :math:`A` is not fed back.

    .. warning::
       The last sample is where a zero-phase filter and the Hilbert transform are
       least accurate: on a clean 9-11 Hz sine in a 1 s window, the phase there is
       off by 77° (median), against 2° in the window's middle. It is therefore not
       suited to timing stimulation at a target phase, which needs a phase
       forecast (on the roadmap). Use it as a coarse, per-window phase feature.

    References
    ----------
    .. footbibliography::
    """

    name = "instantaneous_phase"
    _nf_scale = 3.2  # radians, |phase| <= pi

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
    r"""A metric of one EEG microstate, from template maps backfitted to each window.

    Backfitting and metrics follow pycrostates.
    The templates are matched to the windows'
    channels by name; template channels missing from the session are left out,
    with a warning.

    Run it by name, ``modality="microstates"``, or as an instance with parameters
    of its own.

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

    Notes
    -----
    EEG microstates are brief, quasi-stable scalp topographies, typically lasting
    60–120 ms, from which ongoing EEG can be described as a sequence
    :footcite:p:`pascualmarqui1995segmentation,michel2018eeg`. This modality feeds
    back one metric of one target state per window, from template maps you provide.

    Each window is band-passed in ``frange`` (with ``frange=None``, only each
    channel's offset is removed) and average-referenced, and every sample is
    assigned to the template map :math:`T_k` with the highest *absolute* spatial
    correlation — polarity is ignored:

    .. math::

       \ell(t) = \arg\max_k \; \bigl|\operatorname{corr}\!\bigl(x(t),\, T_k\bigr)\bigr|

    From the labels, the metric of the target state :math:`k` is one of:

    * ``timecov`` — fraction of the window's labelled time spent in :math:`k`
    * ``meandurs`` — mean duration of :math:`k`'s segments (s)
    * ``occurrences`` — number of :math:`k` segments per second
    * ``gev`` — global explained variance contributed by :math:`k`,
      :math:`\sum_{t:\,\ell(t)=k} \bigl(\mathrm{GFP}(t)\,\operatorname{corr}(t)\bigr)^2
      \,/\, \sum_t \mathrm{GFP}(t)^2`
    * ``mean_corr`` — mean absolute correlation of :math:`k`'s samples with :math:`T_k`

    The backfitting rule and these definitions are those of pycrostates
    :footcite:p:`ferat2022pycrostates`, and the test suite checks that labels and
    metrics agree with it window by window, so a value means the same online as
    offline. pycrostates is not required.

    **Template maps.** Pass them through ``modality_params``, either as an array
    with ``template_ch_names`` — in either orientation, ``(n_states, n_channels)`` or
    ``(n_channels, n_states)`` — or as a fitted pycrostates ``ModKMeans``, which
    carries its own channel and state names::

        nf.record_main(
            modality="microstates",
            modality_params={"microstates": {"templates": modk, "target_state": "C"}},
        )

    Maps are matched to the stream **by channel name**, so the stream's channel
    order does not matter; template channels missing from the acquired data — for
    example channels marked bad during the baseline — are left out of the fit with a
    warning. Band-pass the window as the templates were fitted (``frange``, default
    2–20 Hz). Several states can be trained at once as instances, e.g.
    ``microstates@A`` and ``microstates@C`` with different ``target_state`` values.
    EEG only.

    **Individual maps from the baseline.** Maps can also be fitted on the
    participant's own baseline with pycrostates, between
    :meth:`~mne_rt.RTStream.record_baseline` and
    :meth:`~mne_rt.RTStream.record_main`; :ref:`tut-microstates` shows how.

    **Edges.** pycrostates excludes each recording's first and last segment,
    which are truncated. ``reject_edges=True`` does the same per window, but over
    a 1 s window this discards a large share of the samples, and a window that is
    a single segment is rejected entirely, so it reads as zero coverage at exactly
    the moment the target state dominates. It is therefore off by default:
    ``timecov``, ``gev`` and ``mean_corr`` are unaffected by truncation, while
    ``meandurs`` and ``occurrences`` count truncated edge segments.

    References
    ----------
    .. footbibliography::
    """

    name = "microstates"
    _nf_scale = 1.0  # timecov / gev / mean_corr lie in [0, 1]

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


def _connectivity_at(modality, data, indices, kw) -> np.ndarray:
    """spectral_connectivity_time on one window's ``(n_nodes, n_times)`` data."""
    return spectral_connectivity_time(
        data=data[np.newaxis],
        freqs=modality._freqs,
        indices=indices,
        average=False,
        sfreq=modality._sfreq,
        fmin=modality.frange[0],
        fmax=modality.frange[1],
        faverage=True,
        mode=modality.mode,
        method=modality._method,
        n_cycles=modality._n_cycles,
        **kw,
    )


def _checked_connectivity_kw(modality, ctx, indices) -> dict:
    """The connectivity options, refused before the session when the function
    does not take them: tried once on noise of a window's length, through the
    function alone, so the modality's own state is untouched."""
    kw = check_connectivity_kw(ctx.name, modality.method_kw, modality.mode, modality._method)
    if kw:
        n_nodes = int(max(np.max(indices[0]), np.max(indices[1]))) + 1
        probe = np.random.default_rng(0).standard_normal((n_nodes, ctx.n_times))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _connectivity_at(modality, probe, indices, kw)
        except (TypeError, ValueError) as err:
            raise type(err)(f"{ctx.name}: method_kw={modality.method_kw!r}: {err}") from None
    return kw


class _SpectralConnectivity(_BuiltinModality):
    """What sensor_connectivity and connectivity_ratio share: the band's wavelets."""

    def _prepare_spectral(self, ctx):
        self._freqs = np.linspace(self.frange[0], self.frange[1], 6)
        self._method, self._take_imag = resolve_connectivity_method(self.method)
        self._n_cycles = resolve_n_cycles(self._freqs, self.n_cycles, ctx.n_times / ctx.sfreq)
        self._sfreq = ctx.sfreq
        indices = self._indices if hasattr(self, "_indices") else self._num
        self._kw = _checked_connectivity_kw(self, ctx, indices)

    def _connectivity(self, window, indices) -> np.ndarray:
        con = _connectivity_at(self, window, indices, self._kw)
        return _connectivity_values(con, self._take_imag)


class SensorConnectivity(_SpectralConnectivity):
    """Mean spectral connectivity over channel pairs.

    The value carries each pair's own for the connectivity viewer.

    Run it by name, ``modality="sensor_connectivity"``, or as an instance with parameters
    of its own.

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
    method_kw : dict | None
        More options for :func:`mne_connectivity.spectral_connectivity_time`,
        such as ``mt_bandwidth`` with ``mode="multitaper"``, ``padding`` or
        ``gc_n_lags``. The band, measure, mode and cycles are this modality's
        own parameters, not options; they, and an option the function does not
        take, are refused before the session.

        .. versionadded:: 1.4.0

    Notes
    -----
    Pairwise functional connectivity between sensor channels, computed by
    :func:`mne_connectivity.spectral_connectivity_time`, whose page lists the
    measures ``method`` takes. The value is the connectivity of one channel pair,
    or the mean over several.
    """

    name = "sensor_connectivity"
    _nf_scale = 1.0
    _nf_edge_values = True

    def __init__(
        self,
        frange=(8, 13),
        channels=(("C3", "C4"), ("F3", "F4")),
        method="coh",
        mode="cwt_morlet",
        n_cycles=5,
        method_kw=None,
    ):
        self.frange = tuple(frange)
        self.channels = [tuple(pair) for pair in channels]
        self.method = method
        self.mode = mode
        self.n_cycles = n_cycles
        self.method_kw = method_kw

    def prepare(self, ctx):
        rows = _pair_rows(ctx, self.channels)
        self._indices = (np.array([a for a, _ in rows]), np.array([b for _, b in rows]))
        self._prepare_spectral(ctx)

    def __call__(self, window):
        values = self._connectivity(window, self._indices)
        return EdgeValues(values.mean(), values, self.channels, self.method, space="sensor")


class ConnectivityRatio(_SpectralConnectivity):
    r"""The connectivity of one channel pair over another's.

    Useful for a laterality of connectivity, ipsilateral over contralateral.

    Run it by name, ``modality="connectivity_ratio"``, or as an instance with parameters
    of its own.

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
    method_kw : dict | None
        More options for :func:`mne_connectivity.spectral_connectivity_time`,
        such as ``mt_bandwidth`` with ``mode="multitaper"``, ``padding`` or
        ``gc_n_lags``. The band, measure, mode and cycles are this modality's
        own parameters, not options; they, and an option the function does not
        take, are refused before the session.

        .. versionadded:: 1.4.0

    Notes
    -----
    Ratio of functional connectivity between two channel pairs:

    .. math::

       R = \frac{\mathrm{conn}(A_1, B_1)}{\mathrm{conn}(A_2, B_2)}

    where each connectivity value is computed using the same spectral measure
    as :class:`~mne_rt.modalities.SensorConnectivity` (e.g. coherence, PLV, imaginary
    coherence).  A common use is laterality of interhemispheric connectivity
    (e.g. :math:`\mathrm{coh}(C3, C4) / \mathrm{coh}(F3, F4)`).
    """

    name = "connectivity_ratio"
    _nf_scale = 4.0
    _nf_edge_values = True

    def __init__(
        self,
        frange=(8, 13),
        channels_num=("C3", "C4"),
        channels_den=("F3", "F4"),
        method="coh",
        mode="cwt_morlet",
        n_cycles=5,
        method_kw=None,
    ):
        self.frange = tuple(float(f) for f in frange)
        self.channels_num = tuple(channels_num)
        self.channels_den = tuple(channels_den)
        self.method = method
        self.mode = mode
        self.n_cycles = n_cycles
        self.method_kw = method_kw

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
    r"""Phase-amplitude coupling between two bands, the comodulogram's mean.

    Needs pactools.

    Run it by name, ``modality="cfc_sensor"``, or as an instance with parameters
    of its own.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    frange_1 : tuple of float
        The phase's band, ``(low, high)`` in Hz.
    frange_2 : tuple of float
        The amplitude's band.
    method : str
        The coupling measure, as pactools' ``Comodulogram`` takes it.

    Notes
    -----
    Cross-frequency coupling (CFC) quantifies interactions between the phase of a
    slow oscillation and the amplitude of a faster oscillation.
    The value is phase-amplitude coupling (PAC) computed by pactools'
    ``Comodulogram``, with ``method`` (``"tort"`` by default), on a 5 × 5 grid of
    phase frequencies across ``frange_1`` and amplitude frequencies across
    ``frange_2``, and averaged over the grid's 25 pairs. Tort's **Modulation
    Index** (MI) measures the Kullback–Leibler divergence between the observed amplitude
    distribution :math:`p(\theta)` (mean amplitude as a function of phase bin
    :math:`\theta`) and a uniform distribution :footcite:p:`tort2010measuring`:

    .. math::

       \mathrm{MI} =
           \frac{D_\mathrm{KL}\bigl(p(\theta) \,\|\, \mathcal{U}\bigr)}{\log N}

    where :math:`N` is the number of phase bins and :math:`\mathcal{U}` is the
    uniform distribution.
    A value of :math:`\mathrm{MI} = 0` indicates no coupling; larger values
    indicate stronger modulation of high-frequency amplitude by low-frequency
    phase.

    The other methods pactools offers measure the coupling on scales of their
    own.

    References
    ----------
    .. footbibliography::
    """

    name = "cfc_sensor"
    _nf_scale = 1.0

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
    r"""Mean learned graph weight over channel pairs.

    A graph is learned over all the windows' channels from their band-passed
    time courses; the value carries each pair's weight for the connectivity
    viewer.

    Run it by name, ``modality="sensor_graph"``, or as an instance with parameters
    of its own.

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

    Notes
    -----
    Graph-Laplacian learning from sensor-space signals estimates a sparse
    functional connectivity graph :math:`\mathcal{G} = (\mathcal{V}, \mathbf{W})`
    :footcite:p:`kalofolias2016learn` :footcite:p:`shabestari2026shared`.

    Given a signal matrix :math:`\mathbf{X} \in \mathbb{R}^{p \times n}`
    (:math:`p` sensor channels, :math:`n` samples), MNE-RT learns a weighted
    adjacency matrix :math:`\mathbf{W}` by solving the **log-degree barrier**
    problem:

    .. math::

       \min_{\mathbf{W} \geq 0,\,\mathbf{W} = \mathbf{W}^\top,\,\operatorname{diag}\mathbf{W} = 0}
       \;\|\mathbf{W} \circ \mathbf{Z}\|_{1,1}
       \;-\; \alpha\, \mathbf{1}^\top \log(\mathbf{W}\mathbf{1})
       \;+\; \beta\, \|\mathbf{W}\|_F^2

    where :math:`Z_{ij}` is the distance between the signals of nodes :math:`i`
    and :math:`j` (squared Euclidean by default, ``dist_type``), scaled by the mean
    distance, so the first term is the smoothness of :math:`\mathbf{X}` on the
    graph, :math:`2\operatorname{tr}(\mathbf{X}^\top \mathbf{L} \mathbf{X})` with
    :math:`\mathbf{L} = \operatorname{Diag}(\mathbf{W}\mathbf{1}) - \mathbf{W}`.

    * :math:`\alpha` (``alpha``, > 0) — the log-degree barrier: larger → higher
      node degrees, a more connected graph; every node keeps at least one edge.
    * :math:`\beta` (``beta``, ≥ 0) — the penalty on the weights' size: larger →
      a denser graph with more even weights; 0 → the sparsest one.

    The graph is learned over all channels, scaled so that its strongest edge is 1,
    and the feature value is the mean weight of the configured pairs. It needs at
    least three channels: over two, the one edge weighs the same in every window.
    The problem is solved by :func:`mne_connectivity.learn_graph` from
    mne-connectivity 0.10, and before it by MNE-RT's own solver, built on
    `pyunlocbox <https://pyunlocbox.readthedocs.io/en/stable/>`_, which gives the
    same graph to within solver tolerance.

    References
    ----------
    .. footbibliography::
    """

    name = "sensor_graph"
    _nf_scale = 1.0  # edge weights, normalised to [0, 1]
    _nf_edge_values = True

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

    def _nf_for_session(self, ctx):
        if ctx.picks is not None:
            # The head model's operator takes every channel it was built from.
            raise ValueError("'picks' must be None for source-space modalities.")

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


def _one_of(old: str, new: str):
    """Refuse a renamed parameter given under both names: which was meant is
    unknown, the new one's default included. The signature stays the method's,
    whose defaults are the modality's."""

    def decorate(init):
        position = list(inspect.signature(init).parameters).index(new)

        @functools.wraps(init)
        def wrapper(self, *args, **kwargs):
            if old in kwargs and (new in kwargs or len(args) >= position):
                raise ValueError(
                    f"{type(self).__name__}: {old!r} and {new!r} are the same parameter; "
                    f"give {new!r}."
                )
            init(self, *args, **kwargs)

        return wrapper

    return decorate


def _warn_method_renamed():
    warn(
        "source_power's `method` is now `inverse_method`, as in source_connectivity and "
        "source_graph; `method` will be removed in 1.6.",
        FutureWarning,
        stacklevel=_outside_stacklevel(),
    )


class SourcePower(_SourceModality):
    r"""Band power averaged over source-space ROIs.

    Needs a head model, built from the baseline on first use.

    Run it by name, ``modality="source_power"``, or as an instance with parameters
    of its own.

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
    inverse_method : {"dSPM", "MNE", "sLORETA", "eLORETA", "LCMV"}
        The inverse method, as :class:`SourceConnectivity` and
        :class:`SourceGraph` name it.

        .. versionchanged:: 1.4.0
           Was ``method``, which still works, with a FutureWarning, until 1.6.
    mri_resolution : bool
        For a volume atlas, whether the ROIs are taken at the MRI's resolution.

    Notes
    -----
    Band power in source space, through an inverse operator (MNE minimum-norm
    or beamformer) the session builds from the baseline.
    The inverse operator :math:`\mathbf{M}` projects sensor data
    :math:`\mathbf{X} \in \mathbb{R}^{p \times n}` to source estimates
    :math:`\hat{\mathbf{J}} = \mathbf{M}\mathbf{X} \in \mathbb{R}^{q \times n}`,
    and each ROI's vertices are averaged into one time course :math:`r(t)`
    (sign-aligned first on a surface source space, as MNE's ``"mean_flip"``).
    Each time course is tapered by a Hann window :math:`w(t)`, and its power
    spectrum is averaged over the band's bins and over the :math:`N_\mathrm{roi}`
    ROIs:

    .. math::

       P_\mathrm{source} = \frac{1}{N_\mathrm{roi}}
           \sum_{r=1}^{N_\mathrm{roi}}
           \frac{1}{|\mathcal{F}|} \sum_{f \,\in\, \mathcal{F}}
           \Bigl|\tfrac{1}{n}\,\mathrm{FFT}\{w\,r\}(f)\Bigr|^2

    where :math:`\mathcal{F}` is the set of FFT bins in :math:`[f_1, f_2]` and
    :math:`n` the window's samples.
    The inverse operator is computed from the baseline, so
    :meth:`~mne_rt.RTStream.record_baseline` (or ``mne-rt baseline``) must run
    first; :ref:`tut-source-space` shows a session.
    """

    name = "source_power"
    _nf_scale = 3e-2

    @_one_of("method", "inverse_method")
    def __init__(
        self,
        frange=(8, 13),
        rois=("pericalcarine-lh",),
        atlas=None,
        inverse_method="dSPM",
        mri_resolution=True,
        **legacy,
    ):
        if "method" in legacy:
            inverse_method = legacy.pop("method")
            _warn_method_renamed()
        self.frange = tuple(frange)
        self.rois = rois
        self.atlas = atlas
        self.inverse_method = inverse_method
        self.mri_resolution = mri_resolution
        self._take_legacy(legacy)

    @property
    def method(self):
        """Deprecated: :attr:`inverse_method`."""
        _warn_method_renamed()
        return self.inverse_method

    @method.setter
    def method(self, value):
        _warn_method_renamed()
        self.inverse_method = value

    def prepare(self, ctx):
        self._prepare_source(ctx, self.inverse_method, "inverse_method")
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
    model, built from the baseline on first use.

    Run it by name, ``modality="source_connectivity"``, or as an instance with parameters
    of its own.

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
    method_kw : dict | None
        More options for :func:`mne_connectivity.spectral_connectivity_time`,
        as :class:`SensorConnectivity` takes them.

        .. versionadded:: 1.4.0

    Notes
    -----
    Functional connectivity computed on source-space time series rather than
    sensor signals, reducing the influence of field spread and volume conduction.
    After projecting sensor data to source estimates with the inverse operator,
    the same measures as :class:`~mne_rt.modalities.SensorConnectivity` are applied.

    Source connectivity is more anatomically interpretable than sensor
    connectivity and is recommended when an MRI and FreeSurfer reconstruction are
    available.

    Connectivity is computed between **arbitrary ROI pairs** — within or across
    hemispheres, cortical or subcortical.  ROIs are named groups of atlas labels
    (see :func:`~mne_rt.resolve_rois`), so a region spanning several parcels
    behaves as one:

    .. code-block:: python

       SourceConnectivity(
           frange=(8, 13),
           rois=["Broca", "Wernicke", "Hippocampus-lh"],
           pairs=[
               ("Broca", "Wernicke"),  # both left hemisphere
               ("Broca", "Hippocampus-lh"),  # cortical and subcortical
           ],
           atlas="aparc+aseg",
           method="imcoh",
           inverse_method="LCMV",
       )

    With exactly two ROIs, ``pairs=None`` connects them.  The reported
    value is the mean over pairs; ``signed=True`` keeps the sign (which region
    leads) instead of the magnitude.

    .. note::

       Subcortical ROIs require a **volume** source space —
       ``RTStream(source_space="volume")`` with the volumetric ``aparc+aseg``
       atlas.  There, only ``inverse_method="LCMV"`` yields a signed time course;
       a minimum-norm estimate on a volume source space returns a magnitude, which
       has no phase, so phase-based metrics (``imcoh``, ``plv``, ``wpli``, …) are
       refused rather than silently computed on it.
    """

    name = "source_connectivity"
    _nf_scale = 1.0
    _nf_edge_values = True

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
        method_kw=None,
        **legacy,
    ):
        self.method_kw = method_kw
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
        self._kw = _checked_connectivity_kw(self, ctx, self._indices)

    def _resolved_params(self):
        return {"pairs": [list(p) for p in self._labels]}

    def __call__(self, window):
        con = _connectivity_at(self, self._time_courses(window), self._indices, self._kw)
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
    r"""One learned graph edge's weight between source-space ROIs.

    A graph is learned over all the ROIs from their band-passed time courses.
    Needs a head model, built from the baseline on first use.

    Run it by name, ``modality="source_graph"``, or as an instance with parameters
    of its own.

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

    Notes
    -----
    Graph-Laplacian learning applied to source-space signals.
    After projecting sensor data to source estimates with the inverse operator,
    the same optimisation as :class:`~mne_rt.modalities.SensorGraph` is solved on the
    source time-series matrix :math:`\hat{\mathbf{J}} \in \mathbb{R}^{q \times n}`
    :footcite:p:`kalofolias2016learn` :footcite:p:`shabestari2026shared`,
    with :math:`Z_{ij}` the distance between the time courses of ROIs :math:`i`
    and :math:`j`. The feature value is the learned edge weight :math:`W_{ij}`
    between the two ROIs named in ``pair``, in a graph learned over all the
    configured ROIs and scaled so that its strongest edge is 1. It needs at least
    three ROIs.
    Anatomical accuracy is improved relative to sensor-space graph learning
    because volume conduction is partially mitigated by the inverse solution.

    References
    ----------
    .. footbibliography::
    """

    name = "source_graph"
    _nf_scale = 1.0  # edge weights, scaled to [0, 1]
    _nf_edge_values = True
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


# Decoding


class Decode(_BuiltinModality):
    """The probability a fitted decoder gives one class, for each window.

    The decoder is the stream's, attached with
    :meth:`~mne_rt.RTStream.set_decoder`.

    Run it by name, ``modality="decode"``, or as an instance with parameters
    of its own.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    class_index : int
        The class fed back, as its index in the decoder's ``classes_``.

    Notes
    -----
    Probability of ``decoder.classes_[class_index]`` from a fitted
    :class:`~mne_rt.RTDecode` classifier, attached via
    :meth:`~mne_rt.RTStream.set_decoder`. Unlike the other modalities, it is
    not a function of the window alone: it queries a classifier fitted offline.
    See :doc:`/decoding` for the full guide (fitting, attaching, validation and
    caveats).
    """

    name = "decode"
    _nf_scale = 1.0

    def __init__(self, class_index=1):
        self.class_index = class_index

    def prepare(self, ctx):
        decoder = getattr(ctx.stream, "decoder", None)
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
        n_classes = len(decoder.classes_)
        if not (0 <= self.class_index < n_classes):
            raise ValueError(
                f"`class_index={self.class_index}` is out of range for the fitted "
                f"decoder, which has {n_classes} classes "
                f"(decoder.classes_={list(decoder.classes_)!r})."
            )
        n_expected = len(ctx.info["ch_names"])  # the window's channels: bads out
        if decoder.n_channels_ != n_expected:
            raise ValueError(
                f"The fitted decoder expects {decoder.n_channels_} channels but "
                f"the current session provides {n_expected} (picks={ctx.picks!r}). "
                "Re-fit RTDecode on calibration data matching this session's "
                "channel selection before record_main()."
            )
        fitted_on = getattr(decoder, "n_times_", None)
        # One sample apart is the same length: mne.Epochs' tmax is inclusive.
        if fitted_on is not None and ctx.n_times and abs(fitted_on - ctx.n_times) > 1:
            warn(
                f"The decoder was fitted on {fitted_on / ctx.sfreq:.3g} s epochs but the "
                f"session's windows are {ctx.n_times / ctx.sfreq:.3g} s; fit it on epochs "
                "of the session's winsize."
            )
        self._decoder = decoder

    def __call__(self, window):
        return float(self._decoder.predict_proba(window)[self.class_index])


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
    Decode,
):
    register_modality(_cls)
del _cls


def __getattr__(name: str):
    if name == "ModalityMixin":
        warnings.warn(
            "mne_rt.modalities.ModalityMixin is deprecated and will be removed in 1.6: it "
            "holds only RTStream's private helpers. A modality reads the stream through "
            "mne_rt.SessionContext; one of your own subclasses mne_rt.Modality.",
            FutureWarning,
            stacklevel=2,
        )
        return _ModalityMixin
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
