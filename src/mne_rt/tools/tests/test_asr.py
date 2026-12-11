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


def _eeg(n_ch=16, dur=60.0, seed=0):
    """Mixed sources, so the channels correlate as real EEG's do."""
    rng = np.random.default_rng(seed)
    n = int(dur * SFREQ)
    return 10e-6 * rng.standard_normal((n_ch, n_ch)) @ rng.standard_normal((n_ch, n)) / 4


@pytest.mark.parametrize(("kind", "most_left"), [("movement", 0.3), ("muscle", 0.5)])
def test_reconstructs_bursts_and_leaves_clean_windows_alone(kind, most_left):
    """Regression: each window was projected on the calibration's fixed
    components and those above threshold zeroed, so an artifact with a new map
    spread over many components, each under it, and stayed (96 % of a movement
    artifact). The window's own artifact directions are now reconstructed."""
    from scipy.signal import butter, sosfiltfilt

    from mne_rt.tools import ASRDenoiser

    rng = np.random.default_rng(1)
    asr = ASRDenoiser().fit(_eeg(), SFREQ, window_len=0.5)
    clean = _eeg(dur=30.0, seed=2)
    win = int(SFREQ / 2)
    changed = []
    for i in range(0, clean.shape[1], win):
        window = clean[:, i : i + win]
        changed.append(not np.allclose(asr.transform(window), window))
    # Gaussian data have the least spread there is: a few windows still cross.
    assert sum(changed) <= 0.05 * len(changed), sum(changed)

    window = clean[:, :win]
    if kind == "movement":
        artifact = np.outer(rng.uniform(-1, 1, 16), 300e-6 * np.hanning(win))
    else:
        burst = rng.standard_normal((16, win))
        burst = sosfiltfilt(butter(4, [20, 100], "bandpass", fs=SFREQ, output="sos"), burst)
        artifact = 60e-6 * (np.arange(16) < 5)[:, None] * burst / burst.std()
    out = asr.transform(window + artifact)
    left = np.linalg.norm(out - window) / np.linalg.norm(artifact)
    assert left < most_left, left


def test_max_dims_caps_what_is_reconstructed():
    from mne_rt.tools import ASRDenoiser

    rng = np.random.default_rng(3)
    asr = ASRDenoiser(max_dims=0.25).fit(_eeg(), SFREQ)
    noise = 1e-3 * rng.standard_normal((16, 256))  # everything is an artifact
    out = asr.transform(noise)
    # At most 4 of 16 directions replaced: the 12 weakest pass unchanged.
    _, V = np.linalg.eigh(np.cov(noise, bias=True))
    weakest = V[:, :12].T
    np.testing.assert_allclose(weakest @ out, weakest @ noise, rtol=1e-6, atol=1e-12)


def test_every_direction_an_artifact_still_keeps_one():
    from mne_rt.tools import ASRDenoiser

    asr = ASRDenoiser(max_dims=1.0).fit(_eeg(), SFREQ)
    out = asr.transform(1e-3 * np.random.default_rng(4).standard_normal((16, 256)))
    assert np.abs(out).max() > 0


def test_transform_checks_its_input():
    from mne_rt.tools import ASRDenoiser

    asr = ASRDenoiser().fit(_eeg(), SFREQ)
    with pytest.raises(ValueError, match="channels"):
        asr.transform(np.zeros((15, 256)))
    window = _eeg(dur=1.0)
    window[0, 3] = np.nan
    assert asr.transform(window) is window
    with pytest.raises(ValueError, match="max_dims"):
        ASRDenoiser(max_dims=0)


def test_channel_offsets_are_not_mixed():
    """Offsets as in the calibration pass through a window that is cleaned."""
    from mne_rt.tools import ASRDenoiser

    offsets = np.linspace(-5e-3, 5e-3, 16)[:, None]
    asr = ASRDenoiser().fit(_eeg() + offsets, SFREQ)
    window = _eeg(dur=0.5, seed=5)
    artifact = np.outer(np.random.default_rng(6).uniform(-1, 1, 16), 300e-6 * np.hanning(128))
    out = asr.transform(window + artifact + offsets)
    left = np.linalg.norm(out - offsets - window) / np.linalg.norm(artifact)
    assert left < 0.3, left


def test_fit_takes_verbose(caplog):
    """The tools' fit methods take verbose= and log what they did at INFO."""
    import logging

    from mne_rt.tools import ORICA, AdaptiveLMSFilter, ASRDenoiser

    rng = np.random.default_rng(0)
    X = rng.standard_normal((4, 2000))
    # mne_rt's logger does not propagate, so caplog listens on it directly.
    log = logging.getLogger("mne_rt")
    log.addHandler(caplog.handler)
    try:
        ASRDenoiser().fit(X, sfreq=256.0, verbose="INFO")
        ORICA(n_channels=4, random_state=0).fit(X, n_epochs=2, verbose="INFO")
    finally:
        log.removeHandler(caplog.handler)
    assert "ASR calibrated" in caplog.text and "ORICA fitted" in caplog.text
    assert AdaptiveLMSFilter(ref_ch_idx=0).fit(verbose=False).sfreq is None
