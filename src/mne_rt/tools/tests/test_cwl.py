"""Tests for real-time carbon-wire-loop reference denoising."""

import numpy as np
import pytest

from mne_rt.tools.cwl import CWLReferenceDenoiser


def test_cwl_removes_known_reference_contamination():
    """A clean EEG target can be reconstructed while removing a reference-routed signal."""
    rng = np.random.default_rng(0)
    sfreq = 250.0
    n_times = 2500
    t = np.arange(n_times) / sfreq
    eeg = rng.normal(0.0, 1e-6, (3, n_times))
    cwl = np.vstack(
        [
            np.sin(2 * np.pi * 1.7 * t),
            np.cos(2 * np.pi * 1.7 * t),
        ]
    )
    contaminated = eeg + np.array([[2.0, -1.0, 0.5]])[:, 0:1] @ cwl[:1]
    contaminated += np.array([[0.3, 1.2, -0.8]])[:, 0:1] @ cwl[1:2]

    denoiser = CWLReferenceDenoiser(window_duration=2.0, overlap=0.5, ridge=1e-6)
    denoiser.fit(contaminated, cwl, sfreq=sfreq)
    cleaned = denoiser.transform(contaminated, cwl)

    assert cleaned.shape == contaminated.shape
    assert np.sqrt(np.mean(cleaned**2)) < np.sqrt(np.mean(contaminated**2))
    # The exact synthetic signal is known: residual MSE must collapse toward
    # the clean EEG rather than merely changing the RMS of one window.
    assert np.mean((cleaned - eeg) ** 2) < 1e-10
    assert np.mean((contaminated - eeg) ** 2) > 1.0


def test_cwl_rejects_bad_shapes_and_parameters():
    """Invalid shapes and ranges fail before any streaming state is created."""
    with pytest.raises(ValueError, match="ridge"):
        CWLReferenceDenoiser(ridge=-1.0)
    with pytest.raises(ValueError, match="overlap"):
        CWLReferenceDenoiser(overlap=1.0)

    denoiser = CWLReferenceDenoiser()
    with pytest.raises(ValueError, match="channels"):
        denoiser.fit(np.zeros((3, 100)), np.zeros((1, 99)), sfreq=250.0)
    with pytest.raises(RuntimeError, match="fit"):
        denoiser.transform(np.zeros((3, 100)), np.zeros((1, 100)))


def test_cwl_reset_and_delay():
    """Reset clears coefficients; delay shifts the reference without changing shape."""
    sfreq = 100.0
    t = np.arange(300) / sfreq
    eeg = np.vstack([np.sin(2 * np.pi * 2 * t), np.zeros_like(t)])
    reference = np.vstack([np.sin(2 * np.pi * 2 * (t - 0.02))])

    denoiser = CWLReferenceDenoiser(window_duration=1.0, delay_seconds=0.02)
    denoiser.fit(eeg, reference, sfreq=sfreq)
    cleaned = denoiser.transform(eeg, reference)
    assert cleaned.shape == eeg.shape

    denoiser.reset()
    with pytest.raises(RuntimeError, match="fit"):
        denoiser.transform(eeg, reference)


def test_cwl_rejects_degenerate_reference():
    """Constant or linearly dependent references produce no reliable coefficients."""
    sfreq = 100.0
    eeg = np.ones((2, 500))
    reference = np.ones((2, 500))
    denoiser = CWLReferenceDenoiser(window_duration=1.0)
    with pytest.raises(RuntimeError, match="degenerate|rank"):
        denoiser.fit(eeg, reference, sfreq=sfreq)
