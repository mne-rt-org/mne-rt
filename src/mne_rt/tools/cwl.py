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
        values = {
            "window_duration": window_duration,
            "overlap": overlap,
            "ridge": ridge,
            "delay_seconds": delay_seconds,
        }
        for name, value in values.items():
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value}")
        if window_duration <= 0:
            raise ValueError(f"window_duration must be > 0, got {window_duration}")
        if window_duration > 86400:
            raise ValueError(
                f"window_duration is too large (maximum 86400 s), got {window_duration}"
            )
        if not 0 <= float(overlap) < 1:
            raise ValueError(f"overlap must be in [0, 1), got {overlap}")
        if ridge < 0:
            raise ValueError(f"ridge must be >= 0, got {ridge}")
        if ridge > 1e6:
            raise ValueError(f"ridge is too large (maximum 1e6), got {ridge}")
        if delay_seconds < 0:
            raise ValueError(f"delay_seconds must be >= 0, got {delay_seconds}")
        if delay_seconds > 86400:
            raise ValueError(f"delay_seconds is too large (maximum 86400 s), got {delay_seconds}")
        self.window_duration = float(window_duration)
        self.overlap = float(overlap)
        self.ridge = float(ridge)
        self.delay_seconds = float(delay_seconds)
        self.reference_picks = None
        self._fitted = False
        self._reference_history = np.empty((0, 0), dtype=float)
        self._coefficients = None
        self._sfreq = None

    @property
    def coefficients(self) -> np.ndarray:
        """Copy of fitted EEG-by-reference coefficients, or an empty array before fit."""
        if self._coefficients is None:
            return np.empty((0, 0), dtype=float)
        return self._coefficients.copy()

    def reset(self) -> None:
        """Clear fitted coefficients and return to the unfitted state."""
        self._coefficients = None
        self._sfreq = None
        self._fitted = False
        self._reference_history = np.empty((0, 0), dtype=float)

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
        if window > eeg.shape[1]:
            window = eeg.shape[1]
        step = max(1, int(round(window * (1.0 - self.overlap))))
        if eeg.shape[1] < 2:
            raise RuntimeError("No valid reference window could be fitted; need at least 2 samples")
        starts = list(range(0, eeg.shape[1], step))
        if starts[-1] + window < eeg.shape[1]:
            starts.append(eeg.shape[1] - window)
        starts = sorted(set(max(0, int(start)) for start in starts))

        fitted = 0
        coefficients = np.zeros((eeg.shape[0], reference.shape[0]))
        for start in starts:
            stop = min(start + window, eeg.shape[1])
            x = reference[:, start:stop].T
            y = eeg[:, start:stop].T
            if x.shape[0] == 0:
                continue
            if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
                raise RuntimeError("CWL fit window contains non-finite values")
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                gram = x.T @ x
            if not np.all(np.isfinite(gram)):
                raise RuntimeError("CWL reference matrix overflowed; use finite, scaled inputs")
            reference_scale = max(1.0, float(np.trace(gram) / max(1, gram.shape[0])))
            if not np.isfinite(reference_scale) or np.linalg.matrix_rank(gram) < gram.shape[0]:
                raise RuntimeError(
                    "CWL reference matrix is degenerate or rank-deficient; "
                    "use independent, non-constant CWL channels."
                )
            gram += self.ridge * reference_scale * np.eye(gram.shape[0])
            try:
                coef = np.linalg.lstsq(gram, x.T @ y, rcond=None)[0]
            except np.linalg.LinAlgError as exc:
                raise RuntimeError("CWL fit is numerically unstable") from exc
            coefficients += coef.T
            fitted += 1
        if fitted == 0:
            raise RuntimeError("No valid reference window could be fitted")
        coefficients /= fitted

        if not np.all(np.isfinite(coefficients)):
            raise RuntimeError("CWL fit produced non-finite coefficients")
        coefficient_scale = float(np.max(np.abs(coefficients)))
        if coefficient_scale > 1e12:
            raise RuntimeError("CWL fit produced implausibly large coefficients")
        self._coefficients = coefficients
        self._sfreq = float(sfreq)
        self._fitted = True
        return self

    def transform(self, eeg: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """Subtract fitted reference contamination from an EEG window."""
        if not self._fitted:
            raise RuntimeError("CWLReferenceDenoiser must be fit before transform")
        eeg, reference = self._validate(eeg, reference)
        coefficient_scale = float(np.max(np.abs(self._coefficients)))
        if not np.isfinite(coefficient_scale) or coefficient_scale > 1e12:
            raise RuntimeError("CWL fit has implausibly large or non-finite coefficients")
        reference = self._apply_delay(reference, float(self._sfreq))
        with np.errstate(over="ignore", invalid="ignore"):
            contamination = self._coefficients @ reference
            cleaned = eeg - contamination
        if not np.all(np.isfinite(contamination)) or not np.all(np.isfinite(cleaned)):
            raise RuntimeError("CWL transform produced non-finite output")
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
            minimum_refit_samples = max(
                reference.shape[0] + 1,
                int(round(self.window_duration * float(self._sfreq))),
            )
            if eeg.shape[1] < minimum_refit_samples:
                raise RuntimeError(
                    f"CWL refit needs at least {minimum_refit_samples} samples, got {eeg.shape[1]}"
                )
            if self._sfreq is None:
                raise RuntimeError("CWLReferenceDenoiser has no sampling frequency")
            old_coefficients = self._coefficients.copy() if self._coefficients is not None else None
            try:
                # Propose fit first; only replace the live state after a complete
                # validation and numerical fit succeeds.
                proposal = CWLReferenceDenoiser(
                    window_duration=self.window_duration,
                    overlap=self.overlap,
                    ridge=self.ridge,
                    delay_seconds=self.delay_seconds,
                )
                proposal.reference_picks = self.reference_picks
                proposal.fit(eeg, reference, sfreq=float(self._sfreq))
            except Exception:
                if old_coefficients is not None:
                    self._coefficients = old_coefficients
                raise
            coefficient_scale = float(np.max(np.abs(proposal._coefficients)))
            if not np.isfinite(coefficient_scale) or coefficient_scale > 1e12:
                raise RuntimeError("CWL refit produced implausibly large coefficients")
            self._coefficients = proposal._coefficients
            self._sfreq = proposal._sfreq
        eeg, reference = self._validate(eeg, reference)
        shift = int(round(self.delay_seconds * float(self._sfreq)))
        if shift:
            if self._reference_history.shape[1] < shift:
                # Seed with zeros only until at least shift samples have arrived.
                history = np.zeros((reference.shape[0], shift), dtype=float)
                if self._reference_history.size:
                    history[:, -self._reference_history.shape[1] :] = self._reference_history
            else:
                history = self._reference_history[:, -shift:].copy()
            combined_reference = np.concatenate([history, reference], axis=1)
            shifted = self._apply_delay(combined_reference, float(self._sfreq))
            reference_for_chunk = shifted[:, -reference.shape[1] :]
            if self._reference_history.shape[0] != reference.shape[0]:
                self._reference_history = reference.copy()
            else:
                self._reference_history = np.concatenate(
                    [self._reference_history, reference], axis=1
                )
                if self._reference_history.shape[1] > shift:
                    self._reference_history = self._reference_history[:, -shift:].copy()
        else:
            reference_for_chunk = reference
            self._reference_history = np.empty((0, 0), dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            contamination = self._coefficients @ reference_for_chunk
            cleaned = eeg - contamination
        if not np.all(np.isfinite(contamination)) or not np.all(np.isfinite(cleaned)):
            raise RuntimeError("CWL transform produced non-finite output")
        return cleaned
