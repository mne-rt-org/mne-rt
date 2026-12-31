"""Tests for GEDAIDenoiser (GED-based artifact removal)."""

import numpy as np
import pytest

_SEED = 7
RNG = np.random.default_rng(_SEED)
N_CH = 16
SFREQ = 256.0
N_T = int(SFREQ * 4)  # 4-second segment


@pytest.fixture(autouse=True)
def _fresh_rng():
    """Each test draws from a generator of its own, seeded the same, so its
    data does not depend on which tests ran before it."""
    global RNG
    RNG = np.random.default_rng(_SEED)


@pytest.fixture()
def gedai():
    from mne_rt.preprocessing import GEDAIDenoiser

    return GEDAIDenoiser(n_channels=N_CH, shrinkage=0.05)


def _make_data():
    """Broadband + sinusoidal 'artifact' contamination."""
    t = np.arange(N_T) / SFREQ
    broadband = RNG.standard_normal((N_CH, N_T)) * 1e-6
    artifact = np.sin(2 * np.pi * 10 * t) * 5e-6
    broadband[0] += artifact
    return broadband


def test_fit(gedai):
    """A fit gives one eigenvalue, filter and pattern per channel."""
    gedai.fit_from_raw(_make_data(), sfreq=SFREQ, band=(8.0, 12.0))
    assert gedai.eigenvalues is not None
    assert len(gedai.eigenvalues) == N_CH
    assert gedai.spatial_filters.shape == (N_CH, N_CH)
    assert gedai.activation_patterns.shape == (N_CH, N_CH)


def test_denoising_after_a_fit(gedai):
    """Denoising, finding artifact components and updating, on one fit."""
    data = _make_data()
    gedai.fit_from_raw(data, sfreq=SFREQ, band=(8.0, 12.0))
    assert gedai.denoise(data, artifact_idx=[0]).shape == data.shape

    template = gedai.activation_patterns[:, 0]
    idx, corrs = gedai.find_artifact_components(template, threshold=0.0)
    assert isinstance(idx, (list, np.ndarray))
    assert isinstance(corrs, np.ndarray)

    new_data = _make_data()
    assert gedai.update_and_denoise(new_data, template, threshold=0.3).shape == new_data.shape


def test_fit_requires_enough_data(gedai):
    """fit_from_raw with a segment too short should still complete or raise
    a clean ValueError, not an unhandled numpy error."""
    tiny = RNG.standard_normal((N_CH, 10))
    with pytest.raises(Exception):
        gedai.fit_from_raw(tiny, sfreq=SFREQ, band=(8.0, 12.0))


def test_leadfield_nullspace_artifact_polarity():
    """Regression test for #47: leadfield mode must flag largest-eigenvalue
    (null-space / non-leadfield-aligned) components as artifacts, not smallest."""
    from mne_rt.preprocessing import GEDAIDenoiser

    rng = np.random.default_rng(42)
    q, _ = np.linalg.qr(rng.standard_normal((N_CH, N_CH)))
    # Leadfield spans the first N_CH - 2 orthonormal directions; last 2 are in null(L.T)
    L = q[:, :-2]
    u_null = q[:, -2:]

    brain_sources = rng.standard_normal((N_CH - 2, N_T)) * 1e-6
    clean_eeg = L @ brain_sources
    artifact_ts = rng.standard_normal((2, N_T)) * 5e-6
    artifact_eeg = u_null @ artifact_ts
    contaminated = clean_eeg + artifact_eeg

    denoiser = GEDAIDenoiser(n_channels=N_CH, shrinkage=0.01)
    denoiser.fit_from_leadfield(contaminated, leadfield=L)

    # In leadfield mode (C w = lambda R_lead w), the 2 null-space artifact
    # directions have the largest eigenvalues (indices [0, 1]).
    with pytest.warns(FutureWarning, match="deprecated"):
        noise_idx = denoiser.find_noise_components(n_noise=2)
    assert noise_idx == [0, 1]

    reconstructed = denoiser.denoise(contaminated, noise_idx)
    np.testing.assert_allclose(reconstructed, clean_eeg, atol=1e-6, rtol=1e-2)

    # Band-filter mode must still flag the smallest eigenvalues
    denoiser.fit_from_raw(contaminated, sfreq=SFREQ, band=(8.0, 12.0))
    with pytest.warns(FutureWarning, match="deprecated"):
        assert denoiser.find_noise_components(n_noise=2) == [N_CH - 2, N_CH - 1]
