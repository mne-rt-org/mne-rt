"""judged_threshold: the level each evaluate() compared against, for every protocol."""

from __future__ import annotations

import numpy as np
import pytest

from mne_rt.protocols import (
    LinearTrendProtocol,
    OperantProtocol,
    PercentileProtocol,
    RLProtocol,
    ShamProtocol,
    ThresholdProtocol,
    UpDownStaircaseProtocol,
    ZScoreProtocol,
)
from mne_rt.protocols._utils import judged_threshold


def _values(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return 1.0 + 0.3 * np.sin(np.arange(n) / 7.0) + 0.2 * rng.standard_normal(n)


@pytest.mark.parametrize(
    "make",
    [
        # The three that move their threshold after comparing.
        lambda: ThresholdProtocol(1.0, adaptive=True, adapt_rate=0.5),
        lambda: UpDownStaircaseProtocol(1.0, step_size=0.05),
        lambda: RLProtocol(initial_threshold=1.0, epsilon=0.0, lr=0.5, warmup_windows=5),
        # The ones that update their statistics first, this window included.
        lambda: PercentileProtocol(70, history_len=20),
        lambda: ZScoreProtocol(warmup_windows=5, zscore_threshold=0.3),
    ],
    ids=["threshold", "staircase", "rl", "percentile", "zscore"],
)
def test_each_window_crossed_exactly_when_it_was_over_its_judged_threshold(make):
    proto = make()
    moved, judged_n = False, 0
    for value in _values():
        before = proto.current_threshold
        crossed, _ = proto.evaluate(float(value))
        judged = proto.judged_threshold
        if judged is None:
            continue
        judged_n += 1
        assert crossed == (value > judged)
        moved |= before is not None and proto.current_threshold != before
    assert judged_n > 100 and moved  # adaptive: the current one moved on


def test_none_before_judging_and_after_reset():
    rl = RLProtocol(warmup_windows=3, epsilon=0.0)
    assert rl.judged_threshold is None
    for _ in range(3):
        rl.evaluate(1.0)
        assert rl.judged_threshold is None  # warmup: nothing compared
    rl.evaluate(1.0)
    assert rl.judged_threshold == 0.0
    rl.reset()
    assert rl.judged_threshold is None
    assert LinearTrendProtocol().judged_threshold is None


@pytest.mark.parametrize(
    "wrap", [lambda p: ShamProtocol(p, sham_rate=0.5), lambda p: OperantProtocol(p)]
)
def test_wrappers_pass_the_wrapped_protocols_on(wrap):
    inner = UpDownStaircaseProtocol(1.0, step_size=0.05)
    proto = wrap(inner)
    for value in _values(40):
        proto.evaluate(float(value))
        assert proto.judged_threshold == inner.judged_threshold is not None


def test_a_custom_protocol_without_it_is_shown_with_its_current_threshold():
    class Custom:
        current_threshold = 2.0

        def evaluate(self, value):
            return value > 2.0, 0.0

    assert judged_threshold(Custom()) == 2.0
    assert judged_threshold(object()) is None
