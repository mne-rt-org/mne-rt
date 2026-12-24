"""PercentileProtocol."""

import numpy as np
import pytest

from mne_rt.protocols import PercentileProtocol


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"percentile": 0.0}, id="percentile_zero"),
        pytest.param({"percentile": 100.0}, id="percentile_hundred"),
        pytest.param({"direction": "sideways"}, id="direction"),
        pytest.param({"history_len": 1}, id="history_len"),
        pytest.param({"smoothing": 1.0}, id="smoothing"),
    ],
)
def test_invalid_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        PercentileProtocol(**kwargs)


def test_one_value_is_no_history_to_judge_by():
    proto = PercentileProtocol()
    assert np.isnan(proto.current_threshold)
    assert proto.evaluate(1.0) == (False, 0.0)
    assert np.isnan(proto.current_threshold)


@pytest.mark.parametrize(
    "direction, value, crossed",
    [
        pytest.param("up", 100.0, True, id="up_crossing"),
        pytest.param("up", 0.001, False, id="up_no_crossing"),
        pytest.param("down", 0.001, True, id="down_crossing"),
        pytest.param("down", 100.0, False, id="down_no_crossing"),
    ],
)
def test_crossing(direction, value, crossed):
    proto = PercentileProtocol(percentile=50.0, direction=direction)
    for v in np.linspace(1, 10, 10):
        proto.evaluate(v)
    got_crossed, mag = proto.evaluate(value)
    assert got_crossed == crossed
    assert (mag > 0.0) == crossed


def test_threshold_is_the_percentile_of_the_last_history_len_values():
    proto = PercentileProtocol(percentile=50.0, history_len=5)
    for i in range(20):
        proto.evaluate(float(i))
    assert proto.current_threshold == pytest.approx(np.percentile(np.arange(15, 20), 50))


def test_rewards_about_the_share_above_the_percentile():
    proto = PercentileProtocol(percentile=50.0, direction="up", history_len=200)
    rng = np.random.default_rng(0)
    for _ in range(300):
        proto.evaluate(rng.uniform(0, 1))
    assert 0.2 < proto.hit_rate < 0.8
