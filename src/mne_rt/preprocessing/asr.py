"""Artifact Subspace Reconstruction (ASR) for real-time EEG denoising.

Classes
-------
ASRDenoiser
    Calibrate-once, apply-online artifact suppressor for streaming EEG.

References
----------
Mullen, T. R., et al. (2015). Real-time neuroimaging and cognitive monitoring
using wearable dry EEG. *IEEE Trans. Biomed. Eng.*, 62(11), 2553–2567.
https://doi.org/10.1109/TBME.2015.2481482
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import linalg

from mne_rt._logging import logger, verbose


class ASRDenoiser:
    """Artifact Subspace Reconstruction (ASR) for streaming EEG.

    ASR :footcite:p:`mullen2015real` learns the statistics of a clean
    calibration recording, then, in each new window, finds the directions in
    which the data are far stronger than they ever were in it, and replaces
    the activity in those directions by what the clean directions predict.

    **Calibration** (:meth:`fit`)
        The calibration is cut into overlapping windows of ``window_len``
        seconds; the fraction ``max_dropout_fraction`` with the most power is
        dropped, and the others' mean covariance is :math:`\\mathbf{C}_0`,
        with mixing matrix :math:`\\mathbf{M} = \\mathbf{C}_0^{1/2}` and
        eigenvectors :math:`\\mathbf{V}_0`. In each window, the RMS of each
        component :math:`\\mathbf{V}_0^\\top \\mathbf{x}` is measured; its
        median :math:`\\mu_k` and robust spread :math:`\\sigma_k` set the
        threshold matrix

        .. math::

            \\mathbf{T} = \\mathrm{diag}(\\mu_k + c\\,\\sigma_k)\\,\\mathbf{V}_0^\\top,

        where :math:`c` is ``cutoff``.

    **Cleaning** (:meth:`transform`)
        For a window with covariance :math:`\\mathbf{C} = \\mathbf{V}
        \\mathbf{D} \\mathbf{V}^\\top`, component :math:`j` is an artifact when
        its variance :math:`D_j` exceeds :math:`\\lVert \\mathbf{T}
        \\mathbf{v}_j \\rVert^2`, the threshold in its direction; at most
        ``max_dims`` of the channels are. The window is then reconstructed as

        .. math::

            \\hat{\\mathbf{X}} = \\mathbf{M}\\,
            \\bigl(\\mathbf{K}\\mathbf{V}^\\top\\mathbf{M}\\bigr)^{+}
            \\mathbf{V}^\\top \\mathbf{X},

        with :math:`\\mathbf{K}` the diagonal of kept components: the artifact
        directions are filled in from the clean ones, as the calibration
        relates them. A window without artifact components is returned
        unchanged.

    The data should be high-pass filtered, as :meth:`~mne_rt.RTStream.record_main`
    does with ``bandpass_freq``, and the calibration filtered the same way. The spectral weighting of the original method
    is not applied, so eye blinks, strong in the low frequencies, count as
    much as other activity.

    Parameters
    ----------
    cutoff : float, default 20.0
        Threshold in robust standard deviations of the calibration's window
        RMS. Lower values remove more, but below about 10 clean windows are
        changed too: a short window's strongest direction always looks
        stronger than the calibration's.
    max_dropout_fraction : float, default 0.1
        Fraction of calibration windows with the highest total power to
        discard before estimating clean statistics.
    window_overlap : float, default 0.5
        Fractional overlap between consecutive calibration windows (0–1).
    max_dims : float, default 0.66
        Largest fraction of the channels that can be reconstructed in one
        window.

    Attributes
    ----------
    cutoff : float
    max_dropout_fraction : float
    window_overlap : float
    max_dims : float
    window_len_ : float
        Length in seconds of the calibration windows, once fitted. Windows
        given to :meth:`transform` should be about as long: a shorter one's
        RMS varies more, and clean ones are then changed.

    Raises
    ------
    ValueError
        If constructor arguments are out of valid range.
    RuntimeError
        If :meth:`transform` is called before :meth:`fit`.

    See Also
    --------
    mne_rt.preprocessing.GEDAIDenoiser : GED-based spatial filter (requires forward model).
    mne_rt.preprocessing.ORICA : Online recursive ICA for adaptive unmixing.
    mne_rt.RTStream.fit_asr : Fit from a live session baseline.

    Notes
    -----
    .. versionchanged:: 1.4.0
       The artifact directions are the window's own, not the calibration's,
       and they are reconstructed rather than zeroed; ``max_dims`` was added,
       and ``cutoff`` defaults to 20. ``eigenvectors`` and ``thresholds`` are
       still ordered from the strongest calibration component.

    References
    ----------
    .. footbibliography::

    Examples
    --------
    >>> asr = ASRDenoiser(cutoff=20.0)
    >>> asr.fit(baseline_data, sfreq=250.0)
    >>> clean = asr.transform(noisy_window)

    .. versionadded:: 1.0.0
    """

    def __init__(
        self,
        cutoff: float = 20.0,
        max_dropout_fraction: float = 0.1,
        window_overlap: float = 0.5,
        max_dims: float = 0.66,
    ) -> None:
        if cutoff <= 0:
            raise ValueError("`cutoff` must be a positive float.")
        if not 0.0 <= max_dropout_fraction < 1.0:
            raise ValueError("`max_dropout_fraction` must be in [0, 1).")
        if not 0.0 <= window_overlap < 1.0:
            raise ValueError("`window_overlap` must be in [0, 1).")
        if not 0.0 < max_dims <= 1.0:
            raise ValueError("`max_dims` must be in (0, 1].")

        self.cutoff = cutoff
        self.max_dropout_fraction = max_dropout_fraction
        self.window_overlap = window_overlap
        self.max_dims = max_dims

        self._M: Optional[np.ndarray] = None  # mixing matrix, C0 ** 0.5
        self._mean0: Optional[np.ndarray] = None  # calibration's channel means
        self._warned_nonfinite = False
        self._U: Optional[np.ndarray] = None  # calibration eigenvectors
        self._T: Optional[np.ndarray] = None  # per-component RMS thresholds
        self._fitted: bool = False

    @verbose
    def fit(
        self,
        data: np.ndarray,
        sfreq: float,
        window_len: float = 1.0,
        verbose=None,
    ) -> "ASRDenoiser":
        """Calibrate from a clean resting-state baseline.

        Parameters
        ----------
        data : ndarray, shape (n_channels, n_samples)
            Baseline M/EEG recording, as clean as possible.
        sfreq : float
            Sampling frequency in Hz.
        window_len : float, default 1.0
            Calibration window length in seconds; about the length of the
            windows :meth:`transform` will be given.
        verbose : bool | str | None
            Log level for the call; see :func:`mne_rt.set_log_level`.

        Returns
        -------
        self : ASRDenoiser

        Raises
        ------
        ValueError
            If fewer samples are available than one window.
        """
        n_ch, n_samp = data.shape
        win_samp = int(window_len * sfreq)
        if win_samp < 2:
            raise ValueError(
                f"window_len={window_len} s at {sfreq} Hz → {win_samp} samples: "
                "too short for covariance estimation."
            )
        if n_samp < win_samp:
            raise ValueError(f"Data has {n_samp} samples but window_len needs {win_samp}.")

        hop = max(int(win_samp * (1.0 - self.window_overlap)), 1)
        starts = range(0, n_samp - win_samp + 1, hop)
        windows = [data[:, s : s + win_samp] for s in starts]
        windows = [w - w.mean(axis=1, keepdims=True) for w in windows]
        covs = np.stack([w @ w.T / win_samp for w in windows])

        # Discard windows with highest total power (likely artifact)
        keep = np.ones(len(covs), bool)
        if self.max_dropout_fraction > 0.0 and len(covs) > 1:
            power = np.trace(covs, axis1=1, axis2=2)
            keep = power <= np.quantile(power, 1.0 - self.max_dropout_fraction)
            if not keep.any():
                keep[:] = True

        C0 = covs[keep].mean(axis=0)
        C0 += np.eye(n_ch) * (1e-8 * np.trace(C0) / n_ch)
        d, U = linalg.eigh(C0)
        d, U = np.maximum(d[::-1], 0.0), U[:, ::-1]  # strongest component first
        self._M = (U * np.sqrt(d)) @ U.T
        self._mean0 = data.mean(axis=1, keepdims=True)

        # Each component's RMS in each kept window: its median and robust spread.
        rms = np.sqrt(
            np.stack([np.mean((U.T @ w) ** 2, axis=1) for w, k in zip(windows, keep) if k])
        )
        mu = np.median(rms, axis=0)
        sigma = 1.4826 * np.median(np.abs(rms - mu), axis=0)
        # With few windows the spread is unknown: not below the RMS's own
        # sampling error on a window of Gaussian data.
        sigma = np.maximum(sigma, mu / np.sqrt(2 * win_samp))
        self._U = U
        self._T = mu + self.cutoff * sigma
        self.window_len_ = win_samp / sfreq
        self._fitted = True
        logger.info(
            "ASR calibrated on %d of %d windows of %.2f s.",
            int(keep.sum()),
            len(keep),
            self.window_len_,
        )
        return self

    def transform(self, data: np.ndarray) -> np.ndarray:
        """Reconstruct the artifact directions of a data window.

        Parameters
        ----------
        data : ndarray, shape (n_channels, n_samples)
            One window of high-pass filtered data.

        Returns
        -------
        ndarray, shape (n_channels, n_samples)
            The window with its artifact directions reconstructed, or the
            window itself when it has none.
        """
        self._check_fitted()
        data = np.asarray(data, dtype=float)
        if data.shape[0] != self._M.shape[0]:
            raise ValueError(f"Expected {self._M.shape[0]} channels, got {data.shape[0]}.")
        if data.shape[1] < 2:
            return data
        if not np.all(np.isfinite(data)):
            if not self._warned_nonfinite:
                logger.warning("ASR: a window with NaN or inf samples is passed uncleaned.")
                self._warned_nonfinite = True
            return data
        X = data - data.mean(axis=1, keepdims=True)
        D, V = linalg.eigh(X @ X.T / X.shape[1])  # ascending variance
        threshold = np.sum((self._T[:, None] * (self._U.T @ V)) ** 2, axis=0)
        keep = D < threshold
        n_ch = len(D)
        keep[: max(1, n_ch - int(np.floor(self.max_dims * n_ch)))] = True  # weakest kept
        if keep.all():
            return data
        R = self._M @ np.linalg.pinv(keep[:, None] * (V.T @ self._M)) @ V.T
        # Offsets as in the calibration pass through: only departures from it
        # are reconstructed, so channels' DC offsets are not mixed.
        return R @ (data - self._mean0) + self._mean0

    # Properties & helpers

    @property
    def thresholds(self) -> np.ndarray:
        """Per-component RMS thresholds, shape (n_channels,)."""
        self._check_fitted()
        return self._T

    @property
    def eigenvectors(self) -> np.ndarray:
        """Calibration eigenvectors :math:`\\mathbf{U}`, shape (n_ch, n_ch)."""
        self._check_fitted()
        return self._U

    def _check_fitted(self) -> None:
        if not self._fitted:
            raise RuntimeError("Call fit() before using this method.")

    def __repr__(self) -> str:
        state = "fitted" if self._fitted else "not fitted"
        return (
            f"ASRDenoiser(cutoff={self.cutoff}, "
            f"max_dropout_fraction={self.max_dropout_fraction}, "
            f"state={state!r})"
        )
