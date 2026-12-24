"""RLProtocol."""

from __future__ import annotations

import pytest

from mne_rt.protocols import RLProtocol


@pytest.mark.parametrize(
    "kwargs, match",
    [
        pytest.param({"direction": "sideways"}, "direction", id="direction"),
        pytest.param({"lr": 0.0}, "lr", id="lr"),
        pytest.param({"target_hit_rate": 1.5}, "target_hit_rate", id="target_hit_rate"),
        pytest.param({"epsilon": 1.5}, "epsilon", id="epsilon"),
    ],
)
def test_invalid_arguments_raise(kwargs, match):
    with pytest.raises(ValueError, match=match):
        RLProtocol(**kwargs)


def test_warmup_rewards_nothing():
    p = RLProtocol(warmup_windows=10, epsilon=0.0)
    for _ in range(10):
        assert p.evaluate(1.0) == (False, 0.0)


@pytest.mark.parametrize("direction, threshold", [("up", 0.0), ("down", 10.0)])
def test_crossing_after_warmup(direction, threshold):
    # A near-zero lr keeps the threshold put. The warmup values need some
    # spread: the magnitude is in sigma.
    p = RLProtocol(
        initial_threshold=threshold, direction=direction, warmup_windows=5, epsilon=0.0, lr=1e-9
    )
    assert p.current_threshold == threshold
    for i in range(5):
        p.evaluate(1.0 + 0.01 * i)
    crossed, mag = p.evaluate(1.0)
    assert crossed
    assert mag > 0.0


def test_threshold_rises_when_rewarded_too_often():
    p = RLProtocol(
        initial_threshold=0.0,
        target_hit_rate=0.5,
        lr=0.5,
        epsilon=0.0,
        warmup_windows=5,
        history_len=10,
    )
    # The step is scaled by the running spread, so the values must vary.
    for i in range(5):
        p.evaluate(100.0 + i)
    before = p.threshold
    for i in range(10):
        p.evaluate(100.0 + i)  # every window rewarded, over the 0.5 target
    assert p.threshold > before
