"""Tests for AdaptiveLMSFilter (real-time LMS artifact removal)."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from mne_rt.tools.lms import AdaptiveLMSFilter

_SEED = 0
RNG = np.random.default_rng(_SEED)
N_CH = 6
N_T = 500


@pytest.fixture(autouse=True)
def _fresh_rng():
    """Each test draws from a generator of its own, seeded the same, so its
    data does not depend on which tests ran before it."""
    global RNG
    RNG = np.random.default_rng(_SEED)


# Constructor validation


@pytest.mark.parametrize(
    "kwargs, match",
    [
        pytest.param({"mu": 0.0}, "mu", id="mu"),
        pytest.param({"mu": -0.01}, "mu", id="negative_mu"),
        pytest.param({"mu": 1.5}, "mu", id="mu_above_one"),
        pytest.param({"n_taps": 0}, "n_taps", id="n_taps"),
        pytest.param({"power_window": 0}, "power_window", id="power_window"),
    ],
)
def test_invalid_arguments_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        AdaptiveLMSFilter(**kwargs)


def test_default_params():
    filt = AdaptiveLMSFilter()
    assert filt.ref_ch_idx == 0
    assert filt.n_taps == 5
    assert filt.mu == pytest.approx(0.05)
    assert filt.weights_ is None


# fit (no-op)


def test_fit_returns_self_and_takes_sfreq():
    filt = AdaptiveLMSFilter()
    assert filt.fit() is filt
    assert filt.sfreq is None
    assert filt.fit(raw_info={"sfreq": 256.0}, extra=1) is filt
    assert filt.sfreq == 256.0


# transform


def test_transform_sets_weights_after_first_call():
    filt = AdaptiveLMSFilter(n_taps=5, sfreq=256.0)
    assert filt.weights_ is None
    data = RNG.standard_normal((N_CH, N_T))
    filt.transform(data)
    assert filt.weights_ is not None
    assert filt.weights_.shape == (N_CH, 5)


def test_reference_channel_passes_through_unchanged():
    filt = AdaptiveLMSFilter(ref_ch_idx=2, sfreq=256.0)
    data = RNG.standard_normal((N_CH, N_T))
    out = filt.transform(data)
    assert out.shape == data.shape
    np.testing.assert_array_equal(out[2], data[2])


def test_weights_persist_across_calls():
    """Successive transform() calls continue adapting rather than resetting."""
    filt = AdaptiveLMSFilter(n_taps=3, sfreq=256.0)
    data1 = RNG.standard_normal((N_CH, N_T))
    filt.transform(data1)
    weights_after_first = filt.weights_.copy()

    data2 = RNG.standard_normal((N_CH, N_T))
    filt.transform(data2)
    # Weights should have kept adapting, not reset to zero
    assert not np.allclose(filt.weights_, weights_after_first)
    assert not np.allclose(filt.weights_, np.zeros_like(filt.weights_))


def test_attenuates_correlated_artifact():
    """A channel that is a scaled copy of the reference should be attenuated
    after LMS adaptation converges."""
    rng = np.random.default_rng(1)
    n_times = 2000
    ref = rng.standard_normal(n_times)
    data = np.zeros((2, n_times))
    data[0] = ref
    data[1] = 0.8 * ref + 0.01 * rng.standard_normal(n_times)

    filt = AdaptiveLMSFilter(ref_ch_idx=0, n_taps=1, mu=0.05, sfreq=256.0)
    cleaned = filt.transform(data)

    tail = slice(n_times // 2, None)
    assert np.std(cleaned[1, tail]) < np.std(data[1, tail]) * 0.5


# reset


def test_reset_then_transform_restarts_adaptation():
    filt = AdaptiveLMSFilter(n_taps=3, sfreq=256.0)
    data = RNG.standard_normal((N_CH, N_T))
    filt.transform(data)
    assert filt.weights_ is not None
    filt.reset()
    assert filt.weights_ is None
    filt.transform(data)
    # Should behave the same as a freshly constructed filter given the same input
    fresh = AdaptiveLMSFilter(n_taps=3, sfreq=256.0)
    fresh.transform(data)
    np.testing.assert_allclose(filt.weights_, fresh.weights_)


# repr


def test_repr_unfitted():
    filt = AdaptiveLMSFilter()
    r = repr(filt)
    assert "AdaptiveLMSFilter" in r
    assert "adapted=False" in r


def test_repr_after_transform():
    filt = AdaptiveLMSFilter(sfreq=256.0)
    data = RNG.standard_normal((N_CH, N_T))
    filt.transform(data)
    r = repr(filt)
    assert "adapted=True" in r


def _blinks(scale, seed=0):
    """60 s at 256 Hz: an EOG channel of blinks, and four EEG channels that
    each carry a share of them on top of their own activity."""
    rng = np.random.default_rng(seed)
    sfreq, n = 256.0, 60 * 256
    t = np.arange(n) / sfreq
    eog = np.zeros(n)
    for onset in np.arange(2, 60, 3.0) + rng.uniform(-0.5, 0.5, 20):
        eog += 150e-6 * np.exp(-0.5 * ((t - onset) / 0.08) ** 2)
    eeg = 10e-6 * rng.standard_normal((4, n))
    share = np.array([0.6, 0.4, 0.2, 0.1])[:, None]
    data = np.vstack([eog + 2e-6 * rng.standard_normal(n), eeg + share * eog])
    return data * scale, eeg * scale, share * eog * scale, sfreq


@pytest.mark.parametrize("scale", [1.0, 1e6], ids=["volts", "microvolts"])
def test_removes_blinks_whatever_the_units(scale):
    """Regression: the step was not normalised, so on data in volts the weights
    moved by about 1e-10 a sample and a 90 µV blink was left at 90 µV."""
    data, eeg, blink, sfreq = _blinks(scale)
    filt = AdaptiveLMSFilter(sfreq=sfreq)
    hop = int(sfreq / 2)
    clean = np.hstack([filt.transform(data[:, k : k + hop]) for k in range(0, data.shape[1], hop)])
    late = slice(int(20 * sfreq), None)  # once it has seen a few blinks
    left = np.abs(clean[1:, late] - eeg[:, late]).max(axis=1)
    assert np.all(left < 0.3 * np.abs(blink).max()), left / scale


def test_overlapping_windows_match_continuous_chunks():
    """With ``n_new``, a window overlapping the previous one by half adapts on
    its new half only, as record_main passes them, and ends with the weights of
    the same samples passed once each."""
    data, _, _, sfreq = _blinks(1.0)
    win, hop = 256, 128
    chunked = AdaptiveLMSFilter(sfreq=sfreq)
    chunked.transform(data[:, :win])
    for start in range(hop, data.shape[1] - win + 1, hop):
        chunked.transform(data[:, start + hop : start + win])
    overlapping = AdaptiveLMSFilter(sfreq=sfreq)
    overlapping.transform(data[:, :win])
    for start in range(hop, data.shape[1] - win + 1, hop):
        out = overlapping.transform(data[:, start : start + win], n_new=hop)
    np.testing.assert_allclose(overlapping.weights_, chunked.weights_, rtol=1e-6, atol=1e-12)
    assert out.shape == (data.shape[0], win)


def test_non_finite_samples_do_not_spoil_the_weights():
    data, _, _, sfreq = _blinks(1.0)
    filt = AdaptiveLMSFilter(sfreq=sfreq)
    filt.transform(data[:, :2560])
    data = data.copy()
    data[2, 2600] = np.nan
    data[0, 2700] = np.inf
    filt.transform(data[:, 2560:5120])
    assert np.all(np.isfinite(filt.weights_))
    assert np.all(np.isfinite(filt.transform(data[:, 5120:7680])))


def test_power_window_shorter_than_a_sample_is_refused():
    with pytest.raises(ValueError, match="at least one sample"):
        AdaptiveLMSFilter(power_window=0.001, sfreq=256.0)


def test_without_sfreq_warns_once():
    filt = AdaptiveLMSFilter()
    with pytest.warns(RuntimeWarning, match="no sfreq"):
        filt.transform(np.ones((2, 10)))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        filt.transform(np.ones((2, 10)))
