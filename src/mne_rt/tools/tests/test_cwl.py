"""Hardened tests for real-time carbon-wire-loop reference denoising."""

import numpy as np
import pytest

from mne_rt.tools.cwl import CWLReferenceDenoiser


def test_cwl_removes_known_contamination_across_chunk_partitions():
    rng = np.random.default_rng(42)
    sfreq = 250.0
    n_times = 10 * int(sfreq)
    t = np.arange(n_times) / sfreq
    eeg = rng.normal(0.0, 2e-6, (4, n_times))
    cwl = np.vstack(
        [
            np.sin(2 * np.pi * 1.7 * t),
            np.cos(2 * np.pi * 1.7 * t),
            np.sin(2 * np.pi * 7.3 * t),
        ]
    )
    coefficients = rng.normal(0.0, 1.2, (4, 3))
    contaminated = eeg + coefficients @ cwl

    denoiser = CWLReferenceDenoiser(window_duration=2.0, overlap=0.5, ridge=1e-8)
    denoiser.fit(contaminated, cwl, sfreq=sfreq)

    whole = denoiser.transform(contaminated, cwl)
    streamed = np.concatenate(
        [
            denoiser.update_and_denoise(chunk, cwl[:, start:stop])
            for start, stop in [(0, 125), (125, 375), (375, n_times)]
            for chunk in [contaminated[:, start:stop]]
        ],
        axis=1,
    )

    assert whole.shape == contaminated.shape
    assert streamed.shape == contaminated.shape
    assert np.max(np.abs(streamed - whole)) < 1e-8
    assert np.mean((whole - eeg) ** 2) < 1e-10


def test_cwl_unknown_or_degenerate_reference_rejected():
    sfreq = 250.0
    eeg = np.random.default_rng(1).normal(size=(3, 1000))
    constant = np.ones((2, 1000))
    denoiser = CWLReferenceDenoiser(window_duration=1.0)
    with pytest.raises(RuntimeError, match="degenerate|rank"):
        denoiser.fit(eeg, constant, sfreq=sfreq)
    with pytest.raises(ValueError, match="finite"):
        denoiser.fit(eeg, np.vstack([np.ones(1000), np.full(1000, np.nan)]), sfreq=sfreq)


def test_cwl_reset_requires_refit_and_refit_is_atomic():
    rng = np.random.default_rng(2)
    sfreq = 100.0
    eeg = rng.normal(size=(2, 500))
    reference = rng.normal(size=(2, 500))
    denoiser = CWLReferenceDenoiser(window_duration=1.0)
    denoiser.fit(eeg, reference, sfreq=sfreq)
    old_coefficients = denoiser.coefficients.copy()
    denoiser.reset()
    with pytest.raises(RuntimeError, match="fit"):
        denoiser.transform(eeg, reference)
    denoiser.fit(eeg, reference, sfreq=sfreq)
    with pytest.raises(ValueError, match="same number"):
        denoiser.update_and_denoise(eeg, reference[:, :-1], refit=True)
    assert np.array_equal(denoiser.coefficients, old_coefficients)


def test_cwl_refit_degenerate_chunk_keeps_last_good_coefficients():
    rng = np.random.default_rng(4)
    sfreq = 100.0
    eeg = rng.normal(size=(2, 500))
    reference = rng.normal(size=(2, 500))
    denoiser = CWLReferenceDenoiser(window_duration=1.0)
    denoiser.fit(eeg, reference, sfreq=sfreq)
    old_coefficients = denoiser.coefficients.copy()

    constant_reference = np.ones((2, 40))
    with pytest.raises(RuntimeError, match="at least 100 samples"):
        denoiser.update_and_denoise(eeg[:, :40], constant_reference, refit=True)
    assert np.array_equal(denoiser.coefficients, old_coefficients)


def test_cwl_positive_delay_has_no_wrap_and_preserves_tail():
    sfreq = 100.0
    reference = np.arange(200.0)[None, :] / 100.0
    denoiser = CWLReferenceDenoiser(window_duration=1.0, delay_seconds=0.02)
    shifted = denoiser._apply_delay(reference, sfreq)
    assert shifted.shape == reference.shape
    assert np.all(shifted[:, :2] == 0.0)
    assert shifted[0, 2] == pytest.approx(reference[0, 0])
    assert shifted[0, -1] == pytest.approx(reference[0, -3])


def test_cwl_streamed_delay_chunk_matches_whole_signal():
    rng = np.random.default_rng(3)
    sfreq = 100.0
    n_times = 1000
    reference = rng.normal(size=(2, n_times))
    eeg = (1.5 * reference[0] - 0.4 * reference[1] + rng.normal(scale=0.01, size=n_times))[None, :]
    denoiser = CWLReferenceDenoiser(window_duration=2.0, delay_seconds=0.03)
    denoiser.fit(eeg, reference, sfreq=sfreq)
    whole = denoiser.transform(eeg, reference)
    chunks = [
        denoiser.update_and_denoise(eeg[:, start:stop], reference[:, start:stop])
        for start, stop in [(0, 17), (17, 233), (233, 1000)]
    ]
    streamed = np.concatenate(chunks, axis=1)
    assert streamed.shape == whole.shape
    assert np.allclose(streamed, whole, rtol=1e-8, atol=1e-8)
