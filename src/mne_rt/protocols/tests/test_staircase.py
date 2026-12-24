"""UpDownStaircaseProtocol."""

import numpy as np
import pytest

from mne_rt.protocols.staircase import UpDownStaircaseProtocol


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"direction": "sideways"}, id="direction"),
        pytest.param({"n_up": 0}, id="n_up_zero"),
        pytest.param({"n_down": 0}, id="n_down_zero"),
        pytest.param({"step_size": 0.0}, id="step_size_zero"),
        pytest.param({"step_size": -0.1}, id="step_size_negative"),
        pytest.param({"step_factor": 0.0}, id="step_factor_zero"),
        pytest.param({"step_factor": 1.1}, id="step_factor_above_one"),
        pytest.param({"min_step": 0.0}, id="min_step_zero"),
        pytest.param({"smoothing": 1.0}, id="smoothing_one"),
        pytest.param({"smoothing": 1.5}, id="smoothing_above_one"),
        pytest.param({"max_reversals": 0}, id="max_reversals_zero"),
    ],
)
def test_invalid_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        UpDownStaircaseProtocol(0.5, **kwargs)


# The magnitude is the distance past the threshold.
@pytest.mark.parametrize(
    "direction, value, crossed, mag",
    [
        pytest.param("up", 1.0, True, 0.5, id="up_crossing"),
        pytest.param("up", 0.3, False, 0.0, id="up_no_crossing"),
        pytest.param("down", 0.2, True, 0.3, id="down_crossing"),
        pytest.param("down", 0.8, False, 0.0, id="down_no_crossing"),
    ],
)
def test_crossing(direction, value, crossed, mag):
    proto = UpDownStaircaseProtocol(initial_threshold=0.5, direction=direction)
    got_crossed, got_mag = proto.evaluate(value)
    assert got_crossed == crossed
    assert got_mag == pytest.approx(mag)


def test_n_up_successes_raise_and_n_down_failures_lower_the_threshold():
    proto = UpDownStaircaseProtocol(0.5, n_up=1, n_down=2, step_size=0.1)
    proto.evaluate(1.0)
    assert proto.current_threshold == pytest.approx(0.6)
    proto.evaluate(0.0)
    assert proto.current_threshold == pytest.approx(0.6)  # one failure of two
    proto.evaluate(0.0)
    assert proto.current_threshold == pytest.approx(0.5)


def test_a_change_of_direction_is_a_reversal_at_that_threshold():
    proto = UpDownStaircaseProtocol(0.5, n_up=1, n_down=1, step_size=0.05)
    proto.evaluate(1.0)
    assert proto.n_reversals == 0
    before = proto.threshold
    proto.evaluate(0.0)
    assert proto.n_reversals == 1
    assert proto.reversal_thresholds == [pytest.approx(before)]


def test_steps_shrink_after_n_reversals():
    proto = UpDownStaircaseProtocol(
        0.5, n_up=1, n_down=1, step_size=0.1, step_factor=0.5, n_reversals_before_halving=4
    )
    thresholds = []
    for _ in range(10):
        for value in (1.0, 0.0):
            proto.evaluate(value)
            thresholds.append(proto.threshold)
    steps = np.abs(np.diff(thresholds))
    assert steps[0] == pytest.approx(0.1)
    assert steps[-1] < 0.1


def test_max_reversals_freezes_the_threshold():
    proto = UpDownStaircaseProtocol(0.5, n_up=1, n_down=1, step_size=0.05, max_reversals=2)
    for _ in range(6):
        proto.evaluate(1.0)
        proto.evaluate(0.0)
    assert proto.n_reversals >= 2
    frozen = proto.threshold
    proto.evaluate(1.0)
    proto.evaluate(0.0)
    assert proto.threshold == frozen


def test_defaults_settle_near_seventy_percent():
    """Regression: the defaults were (1, 2), which hardened after one success
    and settled near 30-40 % success instead of the documented 70.7 %."""
    rng = np.random.default_rng(0)
    proto = UpDownStaircaseProtocol(initial_threshold=0.0, step_size=0.05, step_factor=1)
    hits = [proto.evaluate(v)[0] for v in rng.standard_normal(20_000)]
    assert abs(np.mean(hits[2000:]) - 0.707) < 0.03
