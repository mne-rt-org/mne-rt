"""Tests for ASRDenoiser (Artifact Subspace Reconstruction)."""

import numpy as np
import pytest

_SEED = 42
RNG = np.random.default_rng(_SEED)
N_CH = 16
SFREQ = 256.0
N_T = int(SFREQ * 4)


@pytest.fixture(autouse=True)
def _fresh_rng():
    """Each test draws from a generator of its own, seeded the same, so its
    data does not depend on which tests ran before it."""
    global RNG
    RNG = np.random.default_rng(_SEED)


@pytest.fixture()
def asr():
    from mne_rt.tools import ASRDenoiser

    a = ASRDenoiser(cutoff=3.0)
    data = RNG.standard_normal((N_CH, N_T)) * 1e-6
    a.fit(data, SFREQ)
    return a


# Constructor validation


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"cutoff": -1}, id="cutoff"),
        pytest.param({"max_dropout_fraction": 1.1}, id="dropout_fraction"),
        pytest.param({"window_overlap": 1.0}, id="window_overlap"),
    ],
)
def test_invalid_arguments_raise(kwargs):
    from mne_rt.tools import ASRDenoiser

    with pytest.raises(ValueError):
        ASRDenoiser(**kwargs)


# Fit


def test_fit():
    """fit returns the denoiser, with a positive threshold per channel and
    the eigenvectors of the calibration covariance."""
    from mne_rt.tools import ASRDenoiser

    a = ASRDenoiser(cutoff=3.0)
    data = RNG.standard_normal((N_CH, N_T)) * 1e-6
    assert a.fit(data, SFREQ) is a
    assert a.thresholds.shape == (N_CH,)
    assert np.all(a.thresholds > 0)
    assert a.eigenvectors.shape == (N_CH, N_CH)
    r = repr(a)
    assert "ASRDenoiser" in r
    assert "not fitted" not in r  # "fitted" alone also matches "not fitted"


# Pre-fit guards


def test_thresholds_before_fit():
    from mne_rt.tools import ASRDenoiser

    a = ASRDenoiser()
    with pytest.raises(RuntimeError):
        _ = a.thresholds


def test_transform_before_fit():
    from mne_rt.tools import ASRDenoiser

    a = ASRDenoiser()
    data = RNG.standard_normal((N_CH, N_T)) * 1e-6
    with pytest.raises(RuntimeError):
        a.transform(data)


# Transform


def test_transform_clean_data_noop(asr):
    """Transform of low-amplitude clean data returns same shape, close to input."""
    clean = RNG.standard_normal((N_CH, N_T)) * 1e-7
    out = asr.transform(clean)
    assert out.shape == clean.shape
    np.testing.assert_allclose(out, clean, rtol=1e-5, atol=1e-15)


def test_transform_removes_artifact(asr):
    """A large Gaussian spike injected into a window is attenuated after transform."""
    rng_local = np.random.default_rng(123)
    amplitude = 1e-6

    # Build test window: clean background + large burst in the first half
    data = rng_local.standard_normal((N_CH, N_T)) * amplitude
    half = N_T // 2
    spike = rng_local.standard_normal((N_CH, half)) * (amplitude * 50)
    data[:, :half] += spike

    out = asr.transform(data)
    assert out.max() < data.max()
