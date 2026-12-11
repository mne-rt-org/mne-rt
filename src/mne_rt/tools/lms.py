"""Adaptive LMS filter class for real-time artifact removal.

Classes
-------
AdaptiveLMSFilter
    Normalised Widrow-Hoff LMS adaptive filter with persistent weight state.
"""

from __future__ import annotations

from typing import Optional
from warnings import warn

import numpy as np

from mne_rt._logging import verbose


class AdaptiveLMSFilter:
    """Adaptive LMS filter for real-time EOG / ECG artifact removal.

    Implements the Widrow–Hoff Least Mean Squares algorithm
    :footcite:p:`widrow1988adaptive` to regress out a reference artifact channel
    (e.g. a frontal EOG electrode or an ECG lead) from all other M/EEG
    channels.  Filter weights are updated online — no calibration baseline
    is required.

    The step is normalised by the reference's power, its running average plus
    its current value, so ``mu`` does not depend on the data's units and the
    filter stays stable when an artifact is much larger than usual. The running
    average keeps steps small between artifacts, where the reference holds only
    noise, so the weights learned on one blink are kept for the next.

    Parameters
    ----------
    ref_ch_idx : int, default 0
        Index of the reference (artifact) channel in the data array.
    n_taps : int, default 5
        Number of tapped-delay filter coefficients (filter order).
        Larger values capture longer temporal autocorrelation in the
        artifact but increase computation.
    mu : float, default 0.05
        Normalised step size, in ``(0, 1]``. Larger values adapt faster and add
        more noise between artifacts.
    power_window : float, default 5.0
        Time constant of the reference's running power, in seconds (in samples
        when ``sfreq`` is unknown).
    sfreq : float | None, default None
        Sampling frequency, to convert ``power_window`` to samples. Set by
        :meth:`fit` from ``raw_info`` too.

    Attributes
    ----------
    weights_ : ndarray, shape (n_channels, n_taps) or None
        Current filter weights.  ``None`` until the first call to
        :meth:`transform`.  Weights persist across successive chunk
        calls to enable online adaptation.

    Raises
    ------
    ValueError
        If ``mu`` is not in ``(0, 1]``, ``n_taps < 1`` or ``power_window <= 0``.

    Notes
    -----
    No :meth:`fit` call is required — the filter adapts from the first
    sample.  Use ``artifact_correction="lms"`` in :class:`~mne_rt.RTStream`
    to enable during recording, or call :meth:`transform` directly.

    See :ref:`denoising-lms` for the full mathematical background.

    References
    ----------
    .. footbibliography::

    Examples
    --------
    Maintain weight state across consecutive real-time chunks:

    >>> filt = AdaptiveLMSFilter(ref_ch_idx=0, sfreq=256.0)
    >>> for chunk in stream:
    ...     clean_chunk = filt.transform(chunk)

    For overlapping windows, adapt only on the samples not seen before:

    >>> clean = filt.transform(window, n_new=hop)
    """

    def __init__(
        self,
        ref_ch_idx: int = 0,
        n_taps: int = 5,
        mu: float = 0.05,
        power_window: float = 5.0,
        sfreq: Optional[float] = None,
    ) -> None:
        if not 0 < mu <= 1:
            raise ValueError(f"mu is a normalised step and must be in (0, 1], got {mu}")
        if n_taps < 1:
            raise ValueError(f"n_taps must be >= 1, got {n_taps}")
        if power_window <= 0:
            raise ValueError(f"power_window must be positive, got {power_window}")
        if sfreq is not None and power_window * sfreq < 1:
            raise ValueError(
                f"power_window ({power_window} s) must span at least one sample at {sfreq} Hz."
            )
        self.ref_ch_idx = int(ref_ch_idx)
        self.n_taps = int(n_taps)
        self.mu = float(mu)
        self.power_window = float(power_window)
        self.sfreq = None if sfreq is None else float(sfreq)
        self.weights_: Optional[np.ndarray] = None
        self._power = 0.0
        self._tail: Optional[np.ndarray] = None
        self._warned_sfreq = False

    @verbose
    def fit(self, raw_info=None, verbose=None, **kwargs) -> "AdaptiveLMSFilter":
        """Take the sampling frequency from ``raw_info``; no calibration is needed.

        Parameters
        ----------
        raw_info : mne.Info | None
            Info of the stream to be filtered, for its sampling frequency.
        verbose : bool | str | None
            Log level for the call; see :func:`mne_rt.set_log_level`.
        **kwargs
            Ignored, for an interface shared with the other correctors.

        Returns
        -------
        self : AdaptiveLMSFilter
        """
        if raw_info is not None:
            self.sfreq = float(raw_info["sfreq"])
        return self

    def _alpha(self) -> float:
        """The running power's update weight per sample, at most 1."""
        if self.sfreq is None and not self._warned_sfreq:
            self._warned_sfreq = True
            warn(
                "AdaptiveLMSFilter has no sfreq, so power_window is read in samples "
                f"({self.power_window:g}), not seconds. Pass sfreq, or call fit(raw_info).",
                RuntimeWarning,
                stacklevel=3,
            )
        return min(1.0, 1.0 / (self.power_window * (self.sfreq or 1.0)))

    def transform(self, data: np.ndarray, n_new: Optional[int] = None) -> np.ndarray:
        """Apply the adaptive LMS filter to a data chunk.

        The reference channel (``ref_ch_idx``) drives artifact cancellation
        for all other channels.  Filter weights are updated in-place so that
        successive calls continue adapting rather than restarting from zero.

        Parameters
        ----------
        data : ndarray, shape (n_channels, n_times)
            Raw M/EEG data chunk.
        n_new : int | None, default None
            Number of samples at the end of ``data`` not passed before. The
            others, already seen in an overlapping window, are filtered with
            the current weights without adapting to them again. ``None``: all
            are new, and the chunk continues the previous one.

        Returns
        -------
        cleaned : ndarray, shape (n_channels, n_times)
            Artifact-attenuated data (reference channel is passed through
            unchanged).
        """
        n_channels, n_times = data.shape
        if self.weights_ is None:
            self.weights_ = np.zeros((n_channels, self.n_taps))
        continuous = n_new is None or n_new >= n_times
        n_new = n_times if n_new is None else int(np.clip(n_new, 0, n_times))
        ref = data[self.ref_ch_idx]
        # Tapped-delay matrix: column k = ref delayed by k samples, continued
        # from the previous chunk's last samples when the chunks follow on.
        lead = self._tail if continuous and self._tail is not None else np.zeros(self.n_taps - 1)
        padded = np.concatenate([lead, ref])
        X = np.stack([padded[self.n_taps - 1 - k : len(padded) - k] for k in range(self.n_taps)], 1)
        alpha = self._alpha()

        cleaned = data.copy()
        W = self.weights_
        start = n_times - n_new
        cleaned[:, :start] = data[:, :start] - W @ X[:start].T
        for t in range(start, n_times):
            x = X[t]
            e = data[:, t] - W @ x
            cleaned[:, t] = e
            # A non-finite sample would stay in the weights for good: learn nothing from it.
            if not (np.all(np.isfinite(x)) and np.all(np.isfinite(e))):
                continue
            power = x @ x
            self._power += alpha * (power - self._power)
            W += (self.mu / (self._power + power + 1e-300)) * np.outer(e, x)
        if self.n_taps > 1:
            self._tail = padded[-(self.n_taps - 1) :].copy()
        # Reference channel passes through unchanged
        cleaned[self.ref_ch_idx] = data[self.ref_ch_idx]
        self.weights_ = W
        return cleaned

    def reset(self) -> None:
        """Reset filter weights to zero (restart adaptation)."""
        self.weights_ = None
        self._power = 0.0
        self._tail = None

    def __repr__(self) -> str:
        adapted = self.weights_ is not None
        return (
            f"AdaptiveLMSFilter(ref_ch_idx={self.ref_ch_idx}, "
            f"n_taps={self.n_taps}, mu={self.mu}, power_window={self.power_window}, "
            f"sfreq={self.sfreq}, adapted={adapted})"
        )
