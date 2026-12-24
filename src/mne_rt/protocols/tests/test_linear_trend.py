"""LinearTrendProtocol."""

import numpy as np
import pytest

from mne_rt.protocols import LinearTrendProtocol


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"direction": "sideways"}, id="direction"),
        pytest.param({"window": 2}, id="window_too_small"),
        pytest.param({"slope_threshold": -0.1}, id="slope_threshold_negative"),
        pytest.param({"min_r2": 1.5}, id="min_r2_out_of_range"),
        pytest.param({"smoothing": 1.0}, id="smoothing_out_of_range"),
        pytest.param({"window": 10, "warmup_windows": 5}, id="warmup_less_than_window"),
    ],
)
def test_invalid_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        LinearTrendProtocol(**kwargs)


def test_warmup_rewards_nothing():
    proto = LinearTrendProtocol(window=5, warmup_windows=5)
    for i in range(4):
        assert proto.evaluate(float(i)) == (False, 0.0)


@pytest.mark.parametrize(
    "direction, start, stop, crossed",
    [
        pytest.param("up", 0.0, 1.0, True, id="up_rising"),
        pytest.param("up", 1.0, 0.0, False, id="up_falling"),
        pytest.param("down", 1.0, 0.0, True, id="down_falling"),
        pytest.param("down", 0.0, 1.0, False, id="down_rising"),
    ],
)
def test_rewards_a_trend_in_its_direction(direction, start, stop, crossed):
    proto = LinearTrendProtocol(direction=direction, window=10, warmup_windows=10)
    for v in np.linspace(start, stop, 20):
        got_crossed, _ = proto.evaluate(v)
    assert got_crossed == crossed
    assert np.sign(proto.slope) == np.sign(stop - start)


@pytest.mark.parametrize("slope_threshold, crossed", [(999.0, False), (0.001, True)])
def test_slope_threshold_sets_how_steep_a_trend_must_be(slope_threshold, crossed):
    proto = LinearTrendProtocol(window=5, warmup_windows=5, slope_threshold=slope_threshold)
    for i in range(10):
        got_crossed, _ = proto.evaluate(float(i) * 10)
    assert got_crossed == crossed


def test_min_r2_ignores_a_noisy_trend():
    rng = np.random.default_rng(42)
    proto = LinearTrendProtocol(window=10, warmup_windows=10, min_r2=0.99)
    crossed = [proto.evaluate(float(i) + rng.normal(0, 50))[0] for i in range(20)]
    assert proto.r2 < 0.99
    assert not any(crossed)


def test_draws_no_threshold_line():
    """It rewards a trend, not a level."""
    proto = LinearTrendProtocol(window=5, warmup_windows=5)
    for i in range(10):
        proto.evaluate(float(i))
        assert proto.current_threshold is None
