"""ThresholdProtocol."""

import pytest

from mne_rt.protocols import ThresholdProtocol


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


# The magnitude is a distance in sigma, so the history needs some spread before
# one can be reported; a single observation has none.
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
    assert (mag > 0.0) == crossed


@pytest.mark.parametrize("value, rate", [(1.0, 1.0), (-1.0, 0.0)])
def test_hit_rate_counts_the_crossings(value, rate):
    proto = ThresholdProtocol(threshold=0.0)
    for _ in range(5):
        proto.evaluate(value)
    assert proto.hit_rate == pytest.approx(rate)


def test_setting_the_threshold_moves_the_line_drawn():
    proto = ThresholdProtocol(threshold=1.0)
    proto.threshold = 5.0
    assert proto.current_threshold == 5.0


@pytest.mark.parametrize("adaptive", [False, True])
def test_only_an_adaptive_threshold_moves(adaptive):
    proto = ThresholdProtocol(threshold=0.0, adaptive=adaptive, target_hit_rate=0.5, history_len=10)
    # The step is scaled by the running spread, so the values must vary: a
    # constant signal correctly moves the threshold not at all.
    for i in range(20):
        proto.evaluate(100.0 + i)  # always crosses: over the target rate
    if adaptive:
        assert proto.current_threshold > 0.0
    else:
        assert proto.current_threshold == 0.0


def test_reset_keeps_the_adapted_threshold():
    proto = ThresholdProtocol(threshold=1.0, adaptive=True)
    for i in range(15):
        proto.evaluate(100.0 + i)
    adapted = proto.threshold
    proto.reset()
    assert proto.n_evaluated == 0
    assert proto.hit_rate == 0.0
    assert proto.threshold == adapted != 1.0
