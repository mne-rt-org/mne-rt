"""ShamProtocol."""

import numpy as np
import pytest

from mne_rt.protocols import OperantProtocol, ThresholdProtocol, ZScoreProtocol
from mne_rt.protocols.sham import ShamProtocol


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


@pytest.mark.parametrize("sham_rate", [0.0, 0.4, 1.0])
def test_sham_rate_is_the_share_of_sham_windows(sham_rate):
    proto = ShamProtocol(ThresholdProtocol(), sham_rate=sham_rate, rng_seed=42)
    n = 500
    for i in range(n):
        proto.evaluate(float(i))
    assert len(proto.sham_log) == n
    assert proto.n_real + proto.n_sham == n == len(proto.sham_log)
    assert proto.sham_fraction == pytest.approx(proto.n_sham / n)
    assert abs(proto.sham_fraction - sham_rate) < 0.1
    if sham_rate in (0.0, 1.0):
        assert proto.sham_fraction == sham_rate


def test_the_inner_protocol_learns_from_sham_windows_too():
    inner = ZScoreProtocol(warmup_windows=5)
    proto = ShamProtocol(inner, sham_rate=1.0, rng_seed=0)
    for i in range(20):
        proto.evaluate(float(i))
    assert inner.n_evaluated == 20


def test_the_line_drawn_is_the_inner_protocols():
    proto = ShamProtocol(ThresholdProtocol(threshold=3.0), sham_rate=1.0, rng_seed=0)
    proto.evaluate(1.0)
    assert proto.current_threshold == 3.0

    class _NoThreshold:
        def evaluate(self, value):
            return False, 0.0

    assert ShamProtocol(_NoThreshold(), rng_seed=0).current_threshold is None


def test_rng_seed_repeats_the_same_shams():
    def run():
        proto = ShamProtocol(ThresholdProtocol(threshold=0.5), sham_rate=0.5, rng_seed=42)
        return [proto.evaluate(float(i)) for i in range(30)], proto.sham_log

    assert run() == run()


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
    inner = OperantProtocol(ThresholdProtocol(threshold=0.0), schedule="FI", interval=10.0)
    sham = ShamProtocol(inner, sham_rate=0.0)
    rewarded = [sham.evaluate(1.0, t=t)[0] for t in (0.0, 5.0, 10.0, 12.0, 20.0)]
    assert rewarded == [False, False, True, False, True]
