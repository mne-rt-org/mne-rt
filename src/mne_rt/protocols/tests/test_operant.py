"""OperantProtocol."""

from __future__ import annotations

import time

import numpy as np
import pytest

from mne_rt.protocols import (
    LinearTrendProtocol,
    OperantProtocol,
    PercentileProtocol,
    ThresholdProtocol,
)
from mne_rt.protocols._utils import evaluate_protocol


def _always():
    """Rewards every positive value."""
    return ThresholdProtocol(threshold=0.0)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        pytest.param({"schedule": "XX"}, "schedule", id="schedule"),
        pytest.param({"schedule": "FR", "ratio": 0}, "ratio", id="ratio"),
        pytest.param({"schedule": "FI", "interval": -1}, "interval", id="interval"),
    ],
)
def test_invalid_arguments_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        OperantProtocol(_always(), **kwargs)


@pytest.mark.parametrize("ratio", [2, 3])
def test_fixed_ratio_rewards_every_nth_hit(ratio):
    p = OperantProtocol(_always(), schedule="FR", ratio=ratio)
    rewards = [p.evaluate(1.0)[0] for _ in range(4 * ratio)]
    assert rewards == ([False] * (ratio - 1) + [True]) * 4
    assert p.reward_rate == pytest.approx(1 / ratio)


def test_variable_ratio_rewards_one_hit_in_ratio_on_average():
    p = OperantProtocol(_always(), schedule="VR", ratio=5, rng_seed=42)
    n_rewards = sum(p.evaluate(1.0)[0] for _ in range(500))
    assert abs(n_rewards - 100) < 40


@pytest.mark.parametrize("schedule", ["FI", "VI"])
def test_interval_schedules_follow_the_time_given(schedule):
    """Regression: intervals were timed with time.monotonic(), so a replay or a
    fast clock got wrong intervals. Given t, no wall-clock time is involved."""
    p = OperantProtocol(_always(), schedule=schedule, interval=10.0, rng_seed=0)
    times = np.arange(0.0, 1000.0, 1.0)  # a hit every second, evaluated at once
    rewards = [t for t in times if p.evaluate(1.0, t=t)[0]]
    gaps = np.diff(rewards)
    assert np.all(gaps >= 1.0)
    if schedule == "FI":
        assert np.all(gaps == 10.0)
    else:
        assert 7.0 < gaps.mean() < 14.0  # exponential with mean 10, at 1 s resolution


@pytest.mark.parametrize("schedule", ["FI", "VI"])
def test_interval_schedules_use_the_wall_clock_without_a_time(schedule):
    p = OperantProtocol(_always(), schedule=schedule, interval=0.02, rng_seed=0)
    if schedule == "FI":
        assert not p.evaluate(1.0)[0]  # before the interval
    else:
        p.evaluate(1.0)  # starts the clock and draws the interval
    time.sleep(0.15)
    assert p.evaluate(1.0)[0]


@pytest.mark.parametrize(
    "base, expected",
    [
        pytest.param(ThresholdProtocol(threshold=2.5), 2.5, id="threshold"),
        pytest.param(PercentileProtocol(percentile=75.0), 1.75, id="current_threshold_only"),
        pytest.param(LinearTrendProtocol(), None, id="none"),
    ],
)
def test_the_line_drawn_is_the_base_protocols(base, expected):
    p = OperantProtocol(base, schedule="FR", ratio=2)
    p.evaluate(1.0)
    p.evaluate(2.0)
    assert p.current_threshold == (None if expected is None else pytest.approx(expected))


def test_only_protocols_that_say_so_get_the_time():
    """A protocol whose `t` means something else is not given the window's time."""

    class Tolerant:
        def evaluate(self, value, t=0.5):
            return value > t, 0.0

    assert evaluate_protocol(Tolerant(), 1.0, t=12345.6) == (True, 0.0)
    inner = OperantProtocol(_always(), schedule="FI", interval=10.0)
    outer = OperantProtocol(inner, schedule="FR", ratio=1)
    rewarded = [outer.evaluate(1.0, t=t)[0] for t in (0.0, 5.0, 10.0)]
    assert rewarded == [False, False, True]  # the inner schedule got the time too
