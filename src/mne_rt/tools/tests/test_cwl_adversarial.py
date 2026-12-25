"""Adversarial and numerical-security tests for CWL reference correction."""

import numpy as np
import pytest

from mne_rt.tools.cwl import CWLReferenceDenoiser


@pytest.mark.parametrize(
    "kwargs",
    [
        {"window_duration": float("nan")},
        {"window_duration": float("inf")},
        {"overlap": float("nan")},
        {"overlap": float("inf")},
        {"ridge": float("nan")},
        {"ridge": float("inf")},
        {"delay_seconds": float("nan")},
        {"delay_seconds": float("inf")},
        {"window_duration": "4"},
    ],
)
def test_cwl_rejects_nonfinite_or_nonnumeric_parameters(kwargs):
    with pytest.raises((ValueError, TypeError), match="finite|numeric|window_duration"):
        CWLReferenceDenoiser(**kwargs)


def test_cwl_rejects_huge_delay_window_and_ridge():
    with pytest.raises(ValueError, match="too large"):
        CWLReferenceDenoiser(window_duration=1e300)
    with pytest.raises(ValueError, match="too large"):
        CWLReferenceDenoiser(delay_seconds=1e300)
    with pytest.raises(ValueError, match="too large"):
        CWLReferenceDenoiser(ridge=1e300)


def test_cwl_transform_rejects_nonfinite_output():
    denoiser = CWLReferenceDenoiser(window_duration=1.0)
    eeg = np.ones((1, 10), dtype=float)
    reference = np.ones((1, 10), dtype=float)
    denoiser._coefficients = np.array([[1e300]])
    denoiser._sfreq = 100.0
    denoiser._fitted = True
    with pytest.raises(RuntimeError, match="non-finite"):
        denoiser.transform(eeg, reference)


def test_cwl_direct_fit_rejects_implausible_coefficients():
    denoiser = CWLReferenceDenoiser(window_duration=1.0, ridge=0.0)
    eeg = np.array([[1e300, -1e300, 1e300, -1e300]])
    reference = np.array([[1.0, -1.0, 1.0, -1.0]])
    with pytest.raises((RuntimeError, ValueError), match="overflow|large|finite|unstable"):
        denoiser.fit(eeg, reference, sfreq=100.0)


def test_cwl_minimum_window_at_fit():
    denoiser = CWLReferenceDenoiser(window_duration=1e-300)
    eeg = np.ones((1, 10))
    reference = np.arange(10.0)[None, :]
    with pytest.raises((RuntimeError, ValueError), match="samples|degenerate|rank"):
        denoiser.fit(eeg, reference, sfreq=250.0)
