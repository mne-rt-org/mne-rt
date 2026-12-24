"""Real-time carbon-wire-loop reference denoising for EEG-fMRI.

This module provides a fitted ridge-regression reference subtractor.  It
does not claim to remove MRI gradient or pulse artifacts; it regresses only
explicitly supplied carbon-wire-loop (CWL) / motion-reference channels.
"""

from __future__ import annotations

import numpy as np


class CWLReferenceDenoiser:
    """Remove reference-channel contamination with ridge regression.

    Parameters
    ----------
    window_duration : float, default 4.0
        Analysis window length in seconds.
    overlap : float, default 0.5
        Fractional overlap between adjacent analysis windows, in [0, 1).
    ridge : float, default 1e-6
        Relative ridge added to the reference covariance diagonal.
    delay_seconds : float, default 0.0
        Delay applied to the reference channels before regression. Positive
        values place the reference later in time.

    Notes
    -----
    The class operates on plain arrays ``(channels, samples)``.  One call to
    :meth:`transform` fits no state; :meth:`fit` supplies the regression
    coefficients once, while streaming updates can be refitted independently.
    """

    def __init__(
        self,
        window_duration: float = 4.0,
        overlap: float = 0.5,
        ridge: float = 1e-6,
        delay_seconds: float = 0.0,
    ) -> None:
        if window_duration <= 0:
            raise ValueError(f"window_duration must be > 0, got {window_duration}")
        if not 0 <= float(overlap) < 1:
            raise ValueError(f"overlap must be in [0, 1), got {overlap}")
        if ridge < 0:
            raise ValueError(f"ridge must be >= 0, got {ridge}")
        if delay_seconds < 0:
            raise ValueError(f"delay_seconds must be >= 0, got {delay_seconds}")
        self.window_duration = float(window_duration)
        self.overlap = float(overlap)
        self.ridge = float(ridge)
        self.delay_seconds = float(delay_seconds)
        self.reference_picks = None
        self._fitted = False
        self._coefficients = None
        self._sfreq = None

    def reset(self) -> None:
        """Clear fitted coefficients and return to the unfitted state."""
        self._coefficients = None
        self._sfreq = None
        self._fitted = False

    def _validate(self, eeg: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        eeg = np.asarray(eeg, dtype=float)
        reference = np.asarray(reference, dtype=float)
        if eeg.ndim != 2:
            raise ValueError(f"eeg must have shape (channels, samples), got {eeg.shape}")
        if reference.ndim != 2:
            raise ValueError(
                f"reference must have shape (channels, samples), got {reference.shape}"
            )
        if eeg.shape[1] != reference.shape[1]:
            raise ValueError(
                f"eeg and reference need the same number of channels? and samples; "
                f"got {eeg.shape} and {reference.shape}"
            )
        if eeg.shape[1] == 0:
            raise ValueError("eeg/reference must contain at least one sample")
        if reference.shape[0] == 0:
            raise ValueError("reference must contain at least one channel")
        if not np.all(np.isfinite(eeg)) or not np.all(np.isfinite(reference)):
            raise ValueError("eeg and reference must contain only finite values")
        return eeg, reference

    def _apply_delay(self, reference: np.ndarray, sfreq: float) -> np.ndarray:
        """Shift references later by the configured number of samples."""
        shift = int(round(self.delay_seconds * sfreq))
        if shift == 0:
            return reference
        if shift >= reference.shape[1]:
            raise ValueError("delay_seconds leaves no reference samples to regress")
        out = np.zeros_like(reference)
        out[:, shift:] = reference[:, :-shift]
        return out

    def fit(
        self,
        eeg: np.ndarray,
        reference: np.ndarray,
        sfreq: float,
    ) -> "CWLReferenceDenoiser":
        """Fit one ridge-regression coefficient per EEG/reference relationship."""
        if not np.isfinite(sfreq) or sfreq <= 0:
            raise ValueError(f"sfreq must be > 0, got {sfreq}")
        eeg, reference = self._validate(eeg, reference)
        reference = self._apply_delay(reference, float(sfreq))

        window = max(1, int(round(self.window_duration * sfreq)))
        step = max(1, int(round(window * (1.0 - self.overlap))))
        starts = list(range(0, eeg.shape[1] - 1, step))
        if eeg.shape[1] - starts[-1] if starts else 0:
            pass
        if not starts:
            starts = [0]

        fitted = 0
        coefficients = np.zeros((eeg.shape[0], reference.shape[0]))
        for start in starts:
            stop = min(start + window, eeg.shape[1])
            x = reference[:, start:stop].T
            y = eeg[:, start:stop].T
            if x.shape[0] == 0:
                continue
            gram = x.T @ x
            reference_scale = max(1.0, float(np.trace(gram) / max(1, gram.shape[0])))
            if np.linalg.matrix_rank(gram) < gram.shape[0]:
                raise RuntimeError(
                    "CWL reference matrix is degenerate or rank-deficient; "
                    "use independent, non-constant CWL channels."
                )
            gram += self.ridge * reference_scale * np.eye(gram.shape[0])
            coef = np.linalg.lstsq(gram, x.T @ y, rcond=None)[0]
            coefficients += coef.T
            fitted += 1
        if fitted == 0:
            raise RuntimeError("No valid reference window could be fitted")
        coefficients /= fitted

        if not np.all(np.isfinite(coefficients)):
            raise RuntimeError("CWL fit produced non-finite coefficients")
        self._coefficients = coefficients
        self._sfreq = float(sfreq)
        self._fitted = True
        return self

    def transform(self, eeg: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """Subtract fitted reference contamination from an EEG window."""
        if not self._fitted:
            raise RuntimeError("CWLReferenceDenoiser must be fit before transform")
        eeg, reference = self._validate(eeg, reference)
        reference = self._apply_delay(reference, float(self._sfreq))
        contamination = self._coefficients @ reference
        cleaned = eeg - contamination
        return cleaned

    def update_and_denoise(
        self,
        eeg: np.ndarray,
        reference: np.ndarray,
        *,
        refit: bool = False,
    ) -> np.ndarray:
        """Transform a streaming chunk; optionally refit on that chunk first."""
        if refit:
            if not self._fitted:
                raise RuntimeError("CWLReferenceDenoiser must be fit before refitting")
            if self._sfreq is None:
                raise RuntimeError("CWLReferenceDenoiser has no sampling frequency")
            self.fit(eeg, reference, sfreq=float(self._sfreq))
        return self.transform(eeg, reference)
