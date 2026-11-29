"""Tests for ThresholdProtocol."""

import numpy as np
import pytest

from mne_rt.protocols import ThresholdProtocol

# Constructor validation


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"direction": "sideways"}, id="direction"),
        pytest.param({"adapt_rate": 0.0}, id="adapt_rate"),
        pytest.param({"target_hit_rate": 1.5}, id="target_hit_rate"),
        pytest.param({"smoothing": 1.0}, id="smoothing"),
        pytest.param({"history_len": 4}, id="history_len"),
    ],
)
def test_invalid_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        ThresholdProtocol(**kwargs)


# Defaults


def test_defaults():
    proto = ThresholdProtocol()
    assert proto.threshold == 0.0
    assert proto.direction == "up"
    assert proto.adaptive is False
    assert proto.n_evaluated == 0
    assert proto.hit_rate == 0.0


# Basic crossing behaviour. The magnitude is a distance in sigma, so the
# history needs some spread before one can be reported; a single observation
# has none.


@pytest.mark.parametrize(
    "direction, history, value, crossed",
    [
        pytest.param("up", [0.5, 1.5], 2.0, True, id="up_crossing"),
        pytest.param("up", [], 0.5, False, id="up_no_crossing"),
        pytest.param("down", [1.5, 0.8], 0.5, True, id="down_crossing"),
        pytest.param("down", [], 2.0, False, id="down_no_crossing"),
    ],
)
def test_crossing(direction, history, value, crossed):
    proto = ThresholdProtocol(threshold=1.0, direction=direction)
    for v in history:
        proto.evaluate(v)
    got_crossed, mag = proto.evaluate(value)
    assert got_crossed == crossed
    if crossed:
        assert mag > 0.0
    else:
        assert mag == 0.0


# Threshold get/set


def test_threshold_setter():
    proto = ThresholdProtocol(threshold=1.0)
    proto.threshold = 5.0
    assert proto.threshold == 5.0
    assert proto.current_threshold == 5.0


# current_threshold


def test_current_threshold_tracks_adaptive_updates():
    proto = ThresholdProtocol(
        threshold=0.0, direction="up", adaptive=True, target_hit_rate=0.5, history_len=10
    )
    assert proto.current_threshold == proto.threshold == 0.0
    # The adaptive step is scaled by the running spread, so the values must
    # vary: a constant signal correctly moves the threshold not at all.
    for i in range(20):
        proto.evaluate(100.0 + i)  # always crosses -> hit_rate > target -> rises
    assert proto.current_threshold == proto.threshold
    assert proto.current_threshold > 0.0


# Adaptive mode


def test_non_adaptive_threshold_stays_fixed():
    proto = ThresholdProtocol(threshold=1.0, direction="up", adaptive=False)
    for _ in range(20):
        proto.evaluate(100.0)
    assert proto.threshold == 1.0


# hit_rate


def test_hit_rate_all_hits():
    proto = ThresholdProtocol(threshold=0.0, direction="up")
    for _ in range(5):
        proto.evaluate(1.0)
    assert proto.hit_rate == pytest.approx(1.0)


def test_hit_rate_no_hits():
    proto = ThresholdProtocol(threshold=10.0, direction="up")
    for _ in range(5):
        proto.evaluate(1.0)
    assert proto.hit_rate == pytest.approx(0.0)


# reset


def test_reset_clears_history_preserves_threshold():
    proto = ThresholdProtocol(threshold=1.0, direction="up", adaptive=True)
    for _ in range(15):
        proto.evaluate(100.0)
    threshold_before_reset = proto.threshold
    proto.reset()
    assert proto.n_evaluated == 0
    assert proto.hit_rate == 0.0
    assert proto.threshold == threshold_before_reset


# repr


def test_repr():
    proto = ThresholdProtocol(threshold=1.0)
    r = repr(proto)
    assert "ThresholdProtocol" in r
    assert "threshold" in r


@pytest.mark.parametrize("k", [1e-24, 1e-14, 1.0, 1e6])
def test_magnitude_is_scale_invariant(k):
    """Reward magnitude is a distance in sigma, so it must not depend on units."""
    values = [1.0, 2.0, 1.5, 3.0, 2.5, 4.0, 3.5, 5.0]

    def run(scale):
        p = ThresholdProtocol(threshold=2.0 * scale, direction="up")
        return [p.evaluate(v * scale) for v in values]

    base, scaled = run(1.0), run(k)
    assert [c for c, _ in scaled] == [c for c, _ in base]
    np.testing.assert_allclose([m for _, m in scaled], [m for _, m in base], rtol=1e-9)
