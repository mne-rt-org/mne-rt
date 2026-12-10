"""Tests for ShamProtocol."""

import numpy as np
import pytest

from mne_rt.protocols import ThresholdProtocol, ZScoreProtocol
from mne_rt.protocols.sham import ShamProtocol

# Constructor validation


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"sham_rate": -0.1}, id="sham_rate_negative"),
        pytest.param({"sham_rate": 1.1}, id="sham_rate_above_one"),
        pytest.param({"buffer_len": 0}, id="buffer_len_zero"),
        pytest.param({"buffer_len": -5}, id="buffer_len_negative"),
    ],
)
def test_invalid_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        ShamProtocol(ThresholdProtocol(), **kwargs)


# Defaults


def test_defaults():
    inner = ThresholdProtocol()
    proto = ShamProtocol(inner)
    assert proto.sham_rate == 0.5
    assert proto.buffer_len == 60
    assert proto.n_real == 0
    assert proto.n_sham == 0
    assert proto.sham_log == []
    assert proto.sham_fraction == 0.0


# sham_rate extremes


def test_sham_rate_zero_never_shams():
    inner = ThresholdProtocol(threshold=0.0, direction="up")
    proto = ShamProtocol(inner, sham_rate=0.0, rng_seed=0)
    for i in range(50):
        proto.evaluate(float(i))
    assert proto.n_sham == 0
    assert proto.n_real == 50
    assert all(not s for s in proto.sham_log)


def test_sham_rate_one_always_shams():
    inner = ThresholdProtocol(threshold=0.0, direction="up")
    proto = ShamProtocol(inner, sham_rate=1.0, rng_seed=0)
    for i in range(50):
        proto.evaluate(float(i))
    assert proto.n_sham == 50
    assert proto.n_real == 0
    assert all(s for s in proto.sham_log)


# Approximate sham rate behaviour


def test_sham_rate_approximate():
    """With rng_seed, sham fraction should be close to sham_rate."""
    inner = ThresholdProtocol(threshold=0.0, direction="up")
    proto = ShamProtocol(inner, sham_rate=0.4, rng_seed=42)
    n = 500
    for i in range(n):
        proto.evaluate(float(i))
    assert abs(proto.sham_fraction - 0.4) < 0.1
    # The bookkeeping: one log entry per window, every window real or sham.
    assert len(proto.sham_log) == n
    assert proto.n_real + proto.n_sham == n
    assert proto.sham_fraction == pytest.approx(proto.n_sham / n, abs=1e-12)


# Inner protocol state always advances


def test_inner_state_advances_on_sham():
    """Inner ZScoreProtocol should accumulate evaluations even on sham windows."""
    inner = ZScoreProtocol(warmup_windows=5)
    proto = ShamProtocol(inner, sham_rate=1.0, rng_seed=0)
    for i in range(20):
        proto.evaluate(float(i))
    # All 20 should have reached inner (even though all output was sham)
    assert inner.n_evaluated == 20


# current_threshold


def test_current_threshold_passes_through_inner():
    inner = ThresholdProtocol(threshold=3.0, direction="up")
    proto = ShamProtocol(inner, sham_rate=1.0, rng_seed=0)
    # Displayed threshold reflects the real inner protocol even on sham windows.
    assert proto.current_threshold == 3.0
    proto.evaluate(1.0)
    assert proto.current_threshold == 3.0


def test_current_threshold_none_when_inner_lacks_it():
    class _NoThreshold:
        def evaluate(self, value):
            return False, 0.0

    proto = ShamProtocol(_NoThreshold(), rng_seed=0)
    assert proto.current_threshold is None


# Reproducibility with rng_seed


def test_rng_seed_reproducibility():
    def run(seed):
        inner = ThresholdProtocol(threshold=0.5)
        proto = ShamProtocol(inner, sham_rate=0.5, rng_seed=seed)
        results = []
        for i in range(30):
            results.append(proto.evaluate(float(i)))
        return results, proto.sham_log[:]

    r1, log1 = run(42)
    r2, log2 = run(42)
    assert log1 == log2
    assert r1 == r2


# reset


def test_reset_clears_state():
    """Its own counts and log, and the inner protocol's state."""
    inner = ZScoreProtocol(warmup_windows=5)
    proto = ShamProtocol(inner, sham_rate=0.5, rng_seed=0)
    for i in range(20):
        proto.evaluate(float(i))
    proto.reset()
    assert proto.n_real == 0
    assert proto.n_sham == 0
    assert proto.sham_log == []
    assert inner.n_evaluated == 0


def test_reset_preserves_params():
    inner = ThresholdProtocol()
    proto = ShamProtocol(inner, sham_rate=0.3, buffer_len=20)
    proto.reset()
    assert proto.sham_rate == 0.3
    assert proto.buffer_len == 20


# repr


def test_repr():
    inner = ThresholdProtocol()
    proto = ShamProtocol(inner, sham_rate=0.5)
    r = repr(proto)
    assert "ShamProtocol" in r
    assert "sham_rate" in r


def test_a_sham_is_drawn_from_past_windows_only():
    """Regression: the window's real result was added to the pool before the
    draw, so with one slot a sham returned the real result itself."""
    sham = ShamProtocol(ThresholdProtocol(threshold=0.5), sham_rate=1.0, buffer_len=1, rng_seed=0)
    assert sham.evaluate(1.0) == (False, 0.0)  # crosses, but nothing past to draw
    assert sham.evaluate(0.0)[0]  # its sham is window 1's real result
    assert not sham.evaluate(1.0)[0]  # and this one window 2's


def test_sham_windows_are_rewarded_as_often_as_real_ones():
    """Regression: the pool started with buffer_len unrewarded entries, so
    sham windows were rewarded less often until it filled."""
    rng = np.random.default_rng(1)
    sham = ShamProtocol(ThresholdProtocol(threshold=0.0), sham_rate=0.5, buffer_len=60, rng_seed=1)
    rewarded = np.array([sham.evaluate(v)[0] for v in rng.standard_normal(120)])
    log = np.array(sham.sham_log)
    assert abs(rewarded[log].mean() - rewarded[~log].mean()) < 0.15


def test_time_is_passed_to_an_inner_protocol_that_takes_it():
    from mne_rt.protocols import OperantProtocol

    inner = OperantProtocol(ThresholdProtocol(threshold=0.0), schedule="FI", interval=10.0)
    sham = ShamProtocol(inner, sham_rate=0.0)
    rewarded = [sham.evaluate(1.0, t=t)[0] for t in (0.0, 5.0, 10.0, 12.0, 20.0)]
    assert rewarded == [False, False, True, False, True]
