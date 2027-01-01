"""Spectral helpers the modalities share: band power, phase, FFT bins, filters."""

import numpy as np
from mne.time_frequency import psd_array_multitaper
from scipy.signal import butter, get_window, periodogram, welch


def get_canonical_freqs(frange_name):
    """
    Map a canonical frequency band name to its frequency range.

    Parameters
    ----------
    frange_name : str
            Name of the frequency band. Supported values include:
            'delta', 'theta', 'alpha', 'lower_alpha', 'upper_alpha',
            'smr', 'beta', 'lower_beta', 'upper_beta',
            'gamma', 'lower_gamma', 'upper_gamma'.

    Returns
    -------
    List[float]
            Two-element list containing [low_freq, high_freq] in Hz.

    Raises
    ------
    ValueError
            If the provided frequency band name is not defined.
    """

    freq_bands = {
        "delta": [0.5, 4],
        "theta": [4, 8],
        "alpha": [8, 13],
        "lower_alpha": [8, 10],
        "upper_alpha": [10, 13],
        "smr": [12, 15],
        "beta": [15, 30],
        "lower_beta": [15, 20],
        "upper_beta": [20, 30],
        "gamma": [30, 80],
        "lower_gamma": [30, 50],
        "upper_gamma": [50, 80],
    }
    try:
        return freq_bands[frange_name]
    except KeyError:
        raise ValueError(
            f"Frequency range '{frange_name}' is not defined. "
            f"Available options: {list(freq_bands.keys())}"
        )


_TIME_CON_ALIASES = {"imcoh": ("cohy", True)}


def resolve_connectivity_method(method):
    """Map an NF connectivity metric onto a ``spectral_connectivity_time`` method.

    :func:`mne_connectivity.spectral_connectivity_time` has no ``"imcoh"`` in its
    bivariate dispatch table and raises ``KeyError`` if asked for one.  Since the
    imaginary part of coherency *is* the imaginary coherence by definition, we
    request ``"cohy"`` and take the imaginary part ourselves — an exact identity,
    not an approximation.

    Parameters
    ----------
    method : str
            Connectivity metric as named in the config file.

    Returns
    -------
    method : str
            Metric to pass to :func:`~mne_connectivity.spectral_connectivity_time`.
    take_imag : bool
            Whether the returned (complex) values must be reduced to their
            imaginary part.
    """
    return _TIME_CON_ALIASES.get(method, (method, False))


def resolve_n_cycles(freqs, n_cycles, winsize):
    """Resolve the Morlet ``n_cycles`` for an analysis window of ``winsize`` seconds.

    A Morlet wavelet of ``n`` cycles at ``f`` Hz spans ``n / f`` seconds and must
    fit inside the analysis window.  With the fixed ``n_cycles=5`` used previously,
    a theta band (4 Hz) needs 1.25 s and therefore cannot be estimated at the
    default 1 s window at all.

    Parameters
    ----------
    freqs : array-like
            Frequencies the wavelets are centred on, in Hz.
    n_cycles : float | array-like | "auto"
            Number of cycles per wavelet.  ``"auto"`` scales with the window as
            ``max(2, freqs * winsize / 3)``, which keeps roughly three wavelets
            inside the window while never dropping below two cycles.
    winsize : float
            Analysis window length in seconds.

    Returns
    -------
    n_cycles : ndarray
            One value per entry in ``freqs``.

    Raises
    ------
    ValueError
            If any wavelet would be longer than the analysis window.
    """
    freqs = np.asarray(freqs, dtype=float)
    if isinstance(n_cycles, str):
        if n_cycles != "auto":
            raise ValueError(f"n_cycles must be a number, an array, or 'auto'; got {n_cycles!r}.")
        n_cycles = np.maximum(2.0, freqs * float(winsize) / 3.0)
    n_cycles = np.broadcast_to(np.asarray(n_cycles, dtype=float), freqs.shape).copy()

    # mne-connectivity rejects freqs < n_cycles / winsize; raise our own message
    # first so the user is told which knob to turn.
    lengths = n_cycles / freqs
    too_long = lengths > float(winsize)
    if np.any(too_long):
        i = int(np.argmax(too_long))
        raise ValueError(
            f"n_cycles={n_cycles[i]:g} at {freqs[i]:g} Hz needs {lengths[i]:.3g} s of data "
            f"but winsize is {winsize:g} s. Increase winsize (>= {lengths[i]:.3g} s), raise "
            "the lower edge of 'frange', or lower n_cycles. Note n_cycles='auto' scales "
            "with winsize."
        )
    return n_cycles


def compute_bandpower(
    data, sfreq, band, method="fft", relative=True, window="hann", n_fft=None, **kwargs
):
    """
    Compute the bandpower of EEG/MEG channels using various PSD estimation methods.

    1.3's helper, kept as it was for ``mne_rt.tools.compute_bandpower`` until
    1.6: ``window`` and ``n_fft`` are for ``"fft"`` and ignored otherwise,
    ``kwargs`` for the other methods and ignored with ``"fft"``. The
    modalities use :func:`band_power`, which refuses what a method does not take.

    Parameters
    ----------
    data : ndarray, shape (n_channels, n_samples)
            Input time series data.
    sfreq : float
            Sampling frequency in Hz.
    band : tuple of float
            Frequency band of interest (low, high) in Hz.
    method : {'fft', 'periodogram', 'welch', 'multitaper'}, default='fft'
            PSD estimation method.
    relative : bool, default=True
            Normalize by total power if True.
    window : str, default='hann'
            Window type (used only for 'fft').
    n_fft : int | None
            Number of FFT points (used only for 'fft').
    **kwargs : additional keyword arguments
            Passed to the respective PSD functions.

    Returns
    -------
    bandpower : ndarray, shape (n_channels,)
            Bandpower of each channel in the requested frequency band: the sum
            of the PSD's bins in it times the frequency resolution, or with
            ``relative=True`` that sum over the sum of all bins. Every method
            gives the same scale: over the whole spectrum, the signal's
            variance.

    Raises
    ------
    ValueError
        If the band holds no frequency bin of the spectrum.
    """
    assert data.ndim == 2, "Input must be 2D: (n_channels, n_samples)"
    assert len(band) == 2 and band[0] <= band[1], "Band must be (low, high)"
    fft = {"window": window, "n_fft": n_fft} if method == "fft" else None
    freqs, psd = _psd(data, sfreq, method, fft, {} if method == "fft" else kwargs)
    return _in_band(freqs, psd, band, relative)


_SCIPY_FIXED = {"fs", "axis", "scaling", "return_onesided"}
_FIXED = {
    "welch": _SCIPY_FIXED,
    "periodogram": _SCIPY_FIXED,
    "multitaper": {"sfreq", "fmin", "fmax", "normalization", "output"},
}


def band_power(data, sfreq, band, method="welch", relative=False, method_kw=None):
    """:func:`compute_bandpower`, with ``method_kw`` the estimate's own options.

    See :func:`spectrum`, which it sums over the band.
    """
    return _in_band(*spectrum(data, sfreq, method, method_kw), band, relative)


def spectrum(data, sfreq, method="welch", method_kw=None):
    """The one-sided power spectral density ``method`` estimates, and its frequencies.

    ``"fft"`` takes ``window`` and ``n_fft`` (no shorter than the data, which
    it would crop); ``"welch"`` and ``"periodogram"`` scipy's options, a
    ``window`` included; ``"multitaper"`` MNE's. One the method does not take
    raises a TypeError, rather than being dropped.
    """
    kw = dict(method_kw or {})
    n_samples = data.shape[1]
    if method == "fft":
        extra = sorted(set(kw) - {"window", "n_fft"})
        if extra:
            raise TypeError(f"method='fft' takes window and n_fft, not {extra}.")
        if kw.get("n_fft") is not None and kw["n_fft"] < n_samples:
            raise ValueError(
                f"n_fft={kw['n_fft']} is shorter than the data ({n_samples} samples), "
                "which it would crop."
            )
        fft, kw = {"window": kw.get("window", "hann"), "n_fft": kw.get("n_fft")}, {}
    else:
        if "n_fft" in kw:
            raise TypeError(f"n_fft is for method='fft'; method={method!r} takes scipy's nfft.")
        if method == "welch" and kw.get("nperseg") is not None and kw["nperseg"] > n_samples:
            # scipy would shorten it, warning on every window.
            raise ValueError(
                f"nperseg={kw['nperseg']} is longer than the data ({n_samples} samples)."
            )
        if method == "periodogram" and kw.get("nfft") is not None and kw["nfft"] < n_samples:
            raise ValueError(
                f"nfft={kw['nfft']} is shorter than the data ({n_samples} samples), "
                "which it would crop."
            )
        fixed = sorted(set(kw) & _FIXED.get(method, set()))
        if fixed:
            # Band power is a one-sided density over the whole spectrum: these
            # would change its scale or grid, and so the value, without an error.
            raise TypeError(f"method={method!r}: {fixed} are set by MNE-RT, not method_kw.")
        if method == "multitaper" and "window" in kw:
            raise TypeError("method='multitaper' takes no window: its tapers are DPSS.")
        fft = None
    return _psd(data, sfreq, method, fft, kw)


def _psd(data, sfreq, method, fft, kwargs):
    """The spectrum ``method`` estimates: ``fft`` holds its window and n_fft."""
    n_channels, n_samples = data.shape
    kwargs = dict(kwargs)
    if method == "fft":
        n_fft = fft["n_fft"] or int(2 ** np.ceil(np.log2(n_samples)))
        win = get_window(fft["window"] or "hann", n_samples, fftbins=True)
        data_win = data * win
        freqs = np.fft.rfftfreq(n_fft, d=1 / sfreq)
        psd = (np.abs(np.fft.rfft(data_win, n=n_fft)) ** 2) / (sfreq * np.sum(win**2))
        psd[:, 1 : None if n_fft % 2 else -1] *= 2

    elif method == "periodogram":
        freqs, psd = periodogram(data, sfreq, axis=1, **kwargs)

    elif method == "welch":
        # scipy's default segment, 256 samples, or the window if shorter: what
        # scipy falls back to, without its warning on every short window. A
        # window given as an array sets the segment itself.
        if isinstance(kwargs.get("window", "hann"), (str, tuple)):
            kwargs.setdefault("nperseg", min(256, n_samples))
        freqs, psd = welch(data, sfreq, axis=1, **kwargs)

    elif method == "multitaper":
        kwargs.setdefault("normalization", "full")
        psd, freqs = psd_array_multitaper(data, sfreq, verbose="ERROR", **kwargs)

    else:
        raise ValueError(f"Unsupported method '{method}'.")
    return freqs, psd


def _in_band(freqs, psd, band, relative):
    mask = (freqs >= band[0]) & (freqs <= band[1])
    freq_res = freqs[1] - freqs[0] if len(freqs) > 1 else 1.0
    if not mask.any():
        raise ValueError(
            f"The band {tuple(band)} Hz holds no frequency bin of the spectrum "
            f"(resolution {freq_res:.3g} Hz): widen it or use longer windows."
        )
    bp = np.sum(psd, axis=1, where=mask)
    if relative:
        bp /= np.sum(psd, axis=1)
    else:
        bp *= freq_res

    return bp


def compute_instantaneous_phase(data, sfreq, frange, channel_indices=None):
    """Estimate instantaneous phase via the analytic signal (Hilbert transform).

    Bandpass-filters the data in ``frange``, then computes the analytic signal
    using :func:`scipy.signal.hilbert`.  Returns the instantaneous phase (rad)
    at the *last sample* of the window, which is the current-time phase
    estimate.  Using ``sosfiltfilt`` (zero-phase filtering) removes edge
    distortion at the cost of requiring the full window to be available.

    Parameters
    ----------
    data : ndarray, shape (n_channels, n_samples)
            Input time series.
    sfreq : float
            Sampling frequency in Hz.
    frange : tuple of float
            (low, high) frequency band in Hz for the bandpass filter.
    channel_indices : array_like of int | None, default None
            Channels to average before phase estimation. ``None`` → all channels.

    Returns
    -------
    phase : float
            Instantaneous phase in radians at the last sample (in ``[-π, π]``).
    amplitude : float
            Instantaneous amplitude (envelope) at the last sample.

    Notes
    -----
    For NF protocols, use the returned ``phase`` to trigger phase-specific
    stimulation or to reward phase alignment across channels.  The ``amplitude``
    can serve as a gating signal (only respond to phase when amplitude is high).

    References
    ----------
    Pikovsky, A., Rosenblum, M., & Kurths, J. (2001). Synchronization: a
    universal concept in nonlinear sciences. Cambridge University Press.

    Canolty, R. T., & Knight, R. T. (2010). The functional role of
    cross-frequency coupling. Trends in Cognitive Sciences, 14(11), 506–515.
    """
    from scipy.signal import butter, hilbert, sosfiltfilt

    lo, hi = frange
    sos = butter(4, [lo / (sfreq / 2), hi / (sfreq / 2)], btype="bandpass", output="sos")

    if channel_indices is not None:
        x = data[np.array(channel_indices)].mean(axis=0)
    else:
        x = data.mean(axis=0)

    filtered = sosfiltfilt(sos, x)
    analytic = hilbert(filtered)
    phase = float(np.angle(analytic[-1]))
    amplitude = float(np.abs(analytic[-1]))
    return phase, amplitude


def compute_fft(sfreq, winsize, freq_range, freq_res=1):
    """Compute FFT-related quantities for spectral analysis.

    Parameters
    ----------
    sfreq : float
            Sampling frequency in Hz.
    winsize : float
            Window size in seconds.
    freq_range : tuple of float
            Frequency range of interest (low, high) in Hz.
    freq_res : int, optional
            Frequency resolution factor. Default is 1.

    Returns
    -------
    fft_window : ndarray, shape (n_times,)
            Hanning window of length ``winsize * sfreq`` in samples.
    freq_band : ndarray, shape (n_freqs,)
            Array of frequencies within the specified range.
    freq_band_idxs : ndarray, shape (n_freqs,)
            Indices of ``frequencies`` corresponding to ``freq_band``.
    frequencies : ndarray, shape (n_freqs_total,)
            Array of frequencies from the FFT across the full spectrum.
    """
    winsize_in_samples = sfreq * winsize
    frequencies = np.fft.rfftfreq(n=int(winsize_in_samples) * freq_res, d=1 / sfreq)
    freq_band_idxs = np.where(
        np.logical_and(freq_range[0] <= frequencies, frequencies <= freq_range[1])
    )[0]
    freq_band = frequencies[freq_band_idxs]
    fft_window = np.hanning(winsize_in_samples)

    return fft_window, freq_band, freq_band_idxs, frequencies


def butter_bandpass(l_freq, h_freq, sfreq, order):
    """Design a Butterworth band-pass filter.

    Parameters
    ----------
    l_freq : float
            Low cut-off frequency in Hz.
    h_freq : float
            High cut-off frequency in Hz.
    sfreq : float
            Sampling frequency in Hz.
    order : int
            Order of the Butterworth filter.

    Returns
    -------
    sos : ndarray
            Second-order sections representation of the band-pass filter,
            suitable for use with :func:`scipy.signal.sosfiltfilt`.
    """
    nyq = 0.5 * sfreq
    (low, high) = (l_freq / nyq, h_freq / nyq)
    sos = butter(order, [low, high], analog=False, btype="band", output="sos")
    return sos


def _spectral_model():
    """specparam's SpectralModel, or fooof's FOOOF before it.

    Imported here, when a fit is made, not with mne_rt: importing fooof warns
    that specparam replaces it, which every ``import mne_rt`` and CLI call
    printed. That notice is for mne-rt to act on (it moves to specparam once
    specparam 2.0 is released), so it is not passed on.
    """
    try:
        from specparam import SpectralModel

        return SpectralModel
    except ImportError:
        import warnings

        # Recorded and dropped: fooof sets an "always" filter just before it
        # warns, which would put its notice ahead of any "ignore" filter.
        with warnings.catch_warnings(record=True):
            from fooof import FOOOF

        return FOOOF


_PSD_OWN = {
    "method",
    "fmin",
    "fmax",
    "tmin",
    "tmax",
    "picks",
    "exclude",
    "proj",
    "remove_dc",
    "reject_by_annotation",
    "n_jobs",
    "verbose",
    "output",
    "normalization",
}


# spectral_connectivity_time's arguments the connectivity modalities set
# themselves: the data, band and measure, and the one value per window.
_CONNECTIVITY_OWN = frozenset(
    {
        "data",
        "freqs",
        "method",
        "average",
        "indices",
        "sfreq",
        "fmin",
        "fmax",
        "faverage",
        "mode",
        "n_cycles",
        "n_jobs",
        "verbose",
    }
)


def check_connectivity_kw(name, method_kw, mode, method):
    """Refuse the options a connectivity modality sets itself, and those its
    mode or measure would ignore, before the session."""
    kw = dict(method_kw or {})
    own = sorted(set(kw) & _CONNECTIVITY_OWN)
    if own:
        raise TypeError(
            f"{name}: method_kw {own} are set by MNE-RT (the band, measure, mode and "
            "cycles are the modality's own parameters), not method_kw."
        )
    # spectral_connectivity_time drops these silently where they do not apply.
    applies = {
        "mt_bandwidth": mode == "multitaper",
        "gc_n_lags": method in ("gc", "gc_tr"),
        "rank": method in ("cacoh", "mic", "mim", "gc", "gc_tr"),
        "n_components": method in ("cacoh", "mic"),
    }
    unused = sorted(k for k, ok in applies.items() if k in kw and not ok)
    if unused:
        raise TypeError(
            f"{name}: method_kw {unused} do not apply to mode={mode!r} with "
            f"method={method!r}, which would ignore them."
        )
    return kw


def mne_band_power(data, sfreq, band, method, method_kw):
    """Band power from MNE's own estimate with :meth:`mne.io.Raw.compute_psd`'s
    options, so a window's spectrum is estimated as the baseline's was."""
    from mne.time_frequency import psd_array_multitaper, psd_array_welch

    if method == "welch":
        n_per_seg = method_kw.get("n_per_seg")
        if n_per_seg is not None and n_per_seg > data.shape[-1]:
            # MNE would shorten it to the data without a word.
            raise ValueError(
                f"n_per_seg={n_per_seg} is longer than the data ({data.shape[-1]} samples)."
            )
        psd, freqs = psd_array_welch(data, sfreq, verbose="error", **method_kw)
    elif method == "multitaper":
        # The one-sided density of band_power's multitaper, as sensor_power's.
        psd, freqs = psd_array_multitaper(
            data, sfreq, normalization="full", verbose="error", **method_kw
        )
    else:
        raise ValueError(f"method={method!r}: one of 'welch' and 'multitaper'.")
    return _in_band(freqs, psd, band, False)


def estimate_aperiodic_component(
    raw_baseline, picks, method, freq_range=(1, 20), verbose=None, method_kw=None
):
    """
    Estimate the aperiodic (1/f) component of a PSD using FOOOF.

    Parameters
    ----------
    raw_baseline : mne.io.BaseRaw
            MNE Raw object containing baseline data.
    picks : str | list
            Channels to include in PSD computation.
    psd_params : dict
            Parameters passed to `raw_baseline.compute_psd()`.

    freq_range : tuple of float, optional (default=(1, 20))
            Frequency range in Hz for fitting the model.
    verbose : bool, optional
            Whether to print FOOOF fitting progress.

    Returns
    -------
    aperiodic_params : ndarray
            Parameters of the aperiodic component (offset, slope, knee if used).
    peak_params : ndarray
            Parameters of oscillatory peaks identified in the spectrum.
    """
    kw = dict(method_kw or {})
    own = sorted(set(kw) & _PSD_OWN)
    if own:
        # compute_psd's own arguments (which part of the baseline, which
        # frequencies) and options that change the spectrum's scale or shape.
        raise TypeError(f"{own} are set by MNE-RT, not method_kw: it takes {method!r}'s options.")
    if method == "welch" and (kw.get("n_per_seg") or 0) > (kw.get("n_fft") or 256):
        # MNE would cut the segment to n_fft without a word.
        raise ValueError(
            f"n_per_seg={kw['n_per_seg']} is longer than n_fft={kw.get('n_fft') or 256}: "
            "set n_fft too."
        )
    if "average" in kw and kw["average"] is None:
        raise TypeError("average=None gives one spectrum per segment; the fit needs one.")
    spectrum = raw_baseline.compute_psd(
        picks=picks, method=method, fmax=max(80, freq_range[1]), **kw
    )
    fm = _spectral_model()(verbose=verbose)

    fm.fit(spectrum.freqs, spectrum.get_data().mean(axis=0), freq_range=freq_range)
    return fm.aperiodic_params_, fm.peak_params_
