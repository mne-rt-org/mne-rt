"""Tests for RiemannianPotatoDetector."""

import importlib
import sys
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

pyriemann_available = importlib.util.find_spec("pyriemann") is not None
requires_pyriemann = pytest.mark.skipif(
    not pyriemann_available,
    reason="pyriemann not installed (install with: pip install 'mne-rt[riemann]')",
)

# Helpers / fixtures

_SEED = 42
RNG = np.random.default_rng(_SEED)
N_CH = 8
N_SAMP = 200  # samples per window
N_WIN = 30  # calibration windows


@pytest.fixture(autouse=True)
def _fresh_rng():
    """Each test draws from a generator of its own, seeded the same, so its
    data does not depend on which tests ran before it."""
    global RNG
    RNG = np.random.default_rng(_SEED)


def _clean_windows(n_win=N_WIN, n_ch=N_CH, n_samp=N_SAMP, rng=None):
    """Return low-amplitude, well-conditioned random windows."""
    rng = rng or RNG
    return rng.standard_normal((n_win, n_ch, n_samp)).astype(np.float64)


def _artifact_windows(n_win=5, n_ch=N_CH, n_samp=N_SAMP, scale=100.0):
    """Return windows with extremely high amplitude (obvious artifacts)."""
    return _clean_windows(n_win, n_ch, n_samp) * scale


@pytest.fixture
def detector():
    if not pyriemann_available:
        pytest.skip("pyriemann not installed (install with: pip install 'mne-rt[riemann]')")
    from mne_rt.preprocessing import RiemannianPotatoDetector

    return RiemannianPotatoDetector(threshold=3.0)


@pytest.fixture
def fitted_detector():
    if not pyriemann_available:
        pytest.skip("pyriemann not installed (install with: pip install 'mne-rt[riemann]')")
    from mne_rt.preprocessing import RiemannianPotatoDetector

    det = RiemannianPotatoDetector(threshold=3.0)
    det.fit(_clean_windows())
    return det


@requires_pyriemann
@pytest.mark.parametrize("threshold", [0.0, -1.0])
def test_invalid_threshold(threshold):
    from mne_rt.preprocessing import RiemannianPotatoDetector

    with pytest.raises(ValueError, match="threshold must be > 0"):
        RiemannianPotatoDetector(threshold=threshold)


def test_importerror_when_pyriemann_missing():
    """Constructor must raise ImportError if pyriemann is not available."""
    with patch.dict(sys.modules, {"pyriemann": None}):
        from mne_rt.preprocessing import riemannian_potato as mod

        with pytest.raises(ImportError, match="pyriemann"):
            mod.RiemannianPotatoDetector._check_pyriemann()


def test_fit_sets_attributes(detector):
    """Unfitted at first; fit returns the detector, fitted on its windows (two
    are enough); a refit replaces them. repr says which."""
    assert detector.is_fitted_ is False
    assert detector.n_channels_ == 0
    assert detector.n_calibration_windows_ == 0
    assert "not fitted" in repr(detector)

    assert detector.fit(_clean_windows(n_win=2)) is detector
    assert detector.is_fitted_ is True
    assert detector.n_channels_ == N_CH
    assert detector.n_calibration_windows_ == 2

    detector.fit(_clean_windows(n_win=40))
    assert detector.n_calibration_windows_ == 40
    assert "fitted on 40" in repr(detector)
    assert str(N_CH) in repr(detector)


@pytest.mark.parametrize(
    "windows, match",
    [
        pytest.param(np.zeros((N_WIN, N_CH)), "3-D", id="2d"),
        pytest.param(np.zeros((1, N_CH, N_SAMP)), "At least 2", id="one_window"),
    ],
)
def test_fit_checks_its_input(detector, windows, match):
    with pytest.raises(ValueError, match=match):
        detector.fit(windows)


@pytest.mark.parametrize(
    "fit, window, error, match",
    [
        pytest.param(False, np.zeros((N_CH, N_SAMP)), RuntimeError, r"fit\(\)", id="unfitted"),
        pytest.param(True, np.zeros((N_CH + 2, N_SAMP)), ValueError, "Expected", id="channels"),
        pytest.param(True, np.zeros((N_CH, N_SAMP, 1)), ValueError, "Expected", id="3d"),
    ],
)
def test_detect_checks_its_input(detector, fit, window, error, match):
    if fit:
        detector.fit(_clean_windows())
    with pytest.raises(error, match=match):
        detector.detect(window)


def test_detect_clean_data_is_clean(fitted_detector):
    """Windows from the same distribution as calibration should be accepted."""
    accepted = 0
    for _ in range(20):
        window = _clean_windows(n_win=1)[0]
        result = fitted_detector.detect(window)
        assert len(result) == 2
        is_clean, z_score = result
        assert isinstance(is_clean, bool)
        assert isinstance(z_score, float)
        # A standardised distance, (d - mean) / std: negative for a window
        # nearer the centre than most (`>= 0`, checked once, passed by chance).
        assert np.isfinite(z_score)
        if is_clean:
            accepted += 1
    # At least half of clean windows should be accepted
    assert accepted >= 10, f"Only {accepted}/20 clean windows accepted"


def test_detect_artifact_high_zscore(fitted_detector):
    """High-amplitude artifacts should produce elevated z-scores."""
    z_scores = []
    for _ in range(10):
        window = _artifact_windows(n_win=1)[0]
        _, z_score = fitted_detector.detect(window)
        z_scores.append(z_score)
    assert np.mean(z_scores) > fitted_detector.threshold
