"""ZScoreProtocol."""

import numpy as np
import pytest

from mne_rt.protocols import ZScoreProtocol


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"direction": "flat"}, id="direction"),
        pytest.param({"warmup_windows": 0}, id="warmup_zero"),
        pytest.param({"smoothing": 1.0}, id="smoothing"),
        pytest.param({"min_std": 0.0}, id="min_std"),
        pytest.param({"zscore_threshold": -0.5}, id="zscore_threshold"),
    ],
)
def test_invalid_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        ZScoreProtocol(**kwargs)


def test_warmup_rewards_nothing_and_draws_no_line():
    proto = ZScoreProtocol(warmup_windows=10)
    for i in range(10):
        assert proto.current_threshold is None
        assert proto.evaluate(float(i * 100)) == (False, 0.0)


@pytest.mark.parametrize(
    "direction, spike, crossed",
    [
        pytest.param("up", 1000.0, True, id="up_crossing"),
        pytest.param("up", -1000.0, False, id="up_no_crossing"),
        pytest.param("down", -1000.0, True, id="down_crossing"),
        pytest.param("down", 1000.0, False, id="down_no_crossing"),
    ],
)
def test_crossing_after_warmup(direction, spike, crossed):
    proto = ZScoreProtocol(direction=direction, warmup_windows=10, zscore_threshold=0.5)
    for i in range(10):
        proto.evaluate(1.0 + 0.01 * i)
    got_crossed, mag = proto.evaluate(spike)
    assert got_crossed == crossed
    if crossed:  # the magnitude is the z-score itself
        assert mag == pytest.approx(abs(proto.zscore))


@pytest.mark.parametrize("direction, sign", [("up", 1), ("down", -1)])
def test_line_drawn_is_mean_plus_or_minus_the_z_threshold(direction, sign):
    proto = ZScoreProtocol(direction=direction, warmup_windows=5, zscore_threshold=1.0)
    for i in range(5):
        proto.evaluate(float(i))
    assert proto.current_threshold == pytest.approx(proto.mean_ + sign * proto.std_)


def test_running_mean_and_std_match_numpy():
    proto = ZScoreProtocol(warmup_windows=1)
    values = np.arange(1.0, 101.0)
    for v in values:
        proto.evaluate(v)
    assert proto.mean_ == pytest.approx(values.mean(), abs=1e-9)
    assert proto.std_ == pytest.approx(np.std(values, ddof=1), abs=0.01)


# (mean, std) at the native magnitude of real modalities. See the display-scale
# table in rt_stream.py.
@pytest.mark.parametrize(
    "loc, scale",
    [
        pytest.param(3.2e-13, 7.9e-15, id="sensor_power-eeg"),
        pytest.param(4.1e-25, 9.0e-27, id="sensor_power-meg"),
        pytest.param(2.0e-17, 5.0e-19, id="source_graph"),
        pytest.param(1.0, 0.25, id="o1-control"),
    ],
)
def test_zscore_has_unit_variance_at_native_scale(loc, scale):
    """Regression: an absolute 1e-6 floor on the SD replaced band power's real
    spread (~1e-13), so every z came out ~1e-8."""
    rng = np.random.default_rng(0)
    warmup = 200
    proto = ZScoreProtocol(warmup_windows=warmup, zscore_threshold=0.0)
    z = []
    for v in rng.normal(loc, scale, 2000):
        proto.evaluate(float(v))
        z.append(proto.zscore)
    z = np.asarray(z[warmup:])
    assert np.std(z, ddof=1) == pytest.approx(1.0, rel=0.1)
    assert abs(np.mean(z)) < 0.1


def test_constant_signal_yields_no_zscore_and_no_reward():
    """No spread means no z-score: 0.0 rather than a fabricated crossing."""
    proto = ZScoreProtocol(warmup_windows=3, zscore_threshold=0.5)
    for _ in range(10):
        crossed, magnitude = proto.evaluate(4.2)
    assert (proto.zscore, proto.std_) == (0.0, 0.0)
    assert (crossed, magnitude) == (False, 0.0)
