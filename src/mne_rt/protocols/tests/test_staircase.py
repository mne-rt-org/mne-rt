"""Tests for UpDownStaircaseProtocol."""

import numpy as np
import pytest

from mne_rt.protocols.staircase import UpDownStaircaseProtocol

# Constructor validation


@pytest.mark.parametrize(
    "args, kwargs",
    [
        pytest.param((0.5,), {"direction": "sideways"}, id="direction"),
        pytest.param((0.5,), {"n_up": 0}, id="n_up_zero"),
        pytest.param((0.5,), {"n_down": 0}, id="n_down_zero"),
        pytest.param((0.5,), {"step_size": 0.0}, id="step_size_zero"),
        pytest.param((0.5,), {"step_size": -0.1}, id="step_size_negative"),
        pytest.param((0.5,), {"step_factor": 0.0}, id="step_factor_zero"),
        pytest.param((0.5,), {"step_factor": 1.1}, id="step_factor_above_one"),
        pytest.param((0.5,), {"min_step": 0.0}, id="min_step_zero"),
        pytest.param((0.5,), {"smoothing": 1.0}, id="smoothing_one"),
        pytest.param((0.5,), {"smoothing": 1.5}, id="smoothing_above_one"),
        pytest.param((0.5,), {"max_reversals": 0}, id="max_reversals_zero"),
    ],
)
def test_invalid_arguments_raise(args, kwargs):
    with pytest.raises(ValueError):
        UpDownStaircaseProtocol(*args, **kwargs)


# Defaults


def test_defaults():
    proto = UpDownStaircaseProtocol(initial_threshold=1.0)
    assert proto.threshold == 1.0
    assert proto.direction == "up"
    assert proto.n_up == 2
    assert proto.n_down == 1
    assert proto.n_reversals == 0
    assert proto.reversal_thresholds == []
    assert proto._n_evaluated == 0


# Basic crossing: the magnitude is the distance past the threshold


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
    if crossed:
        assert got_mag == pytest.approx(mag)
    else:
        assert got_mag == 0.0


# Threshold adjustment: n_up=1 rule


def test_threshold_increases_after_success():
    """1-up: single success → threshold increases."""
    proto = UpDownStaircaseProtocol(initial_threshold=0.5, direction="up", n_up=1, step_size=0.1)
    proto.evaluate(1.0)  # success
    assert proto.threshold == pytest.approx(0.6)


def test_threshold_decreases_after_two_failures():
    """2-down: two consecutive failures → threshold decreases."""
    proto = UpDownStaircaseProtocol(initial_threshold=0.5, direction="up", n_down=2, step_size=0.1)
    proto.evaluate(0.0)  # failure 1
    assert proto.threshold == pytest.approx(0.5)  # not yet
    proto.evaluate(0.0)  # failure 2
    assert proto.threshold == pytest.approx(0.4)


# Reversal counting


def test_reversal_detected():
    """Success then failure should trigger a reversal."""
    proto = UpDownStaircaseProtocol(
        initial_threshold=0.5, direction="up", n_up=1, n_down=1, step_size=0.05
    )
    proto.evaluate(1.0)  # success → threshold goes up
    assert proto.n_reversals == 0
    proto.evaluate(0.0)  # failure → direction flip = reversal
    assert proto.n_reversals == 1


def test_reversal_thresholds_recorded():
    proto = UpDownStaircaseProtocol(
        initial_threshold=0.5, direction="up", n_up=1, n_down=1, step_size=0.05
    )
    proto.evaluate(1.0)  # success
    threshold_before = proto.threshold
    proto.evaluate(0.0)  # failure → reversal
    assert len(proto.reversal_thresholds) == 1
    assert proto.reversal_thresholds[0] == pytest.approx(threshold_before)


# Step size halving


def test_step_halving_after_n_reversals():
    proto = UpDownStaircaseProtocol(
        initial_threshold=0.5,
        direction="up",
        n_up=1,
        n_down=1,
        step_size=0.1,
        step_factor=0.5,
        n_reversals_before_halving=4,
        min_step=1e-6,
    )
    # Alternate success/failure to generate reversals
    for _ in range(10):
        proto.evaluate(1.0)  # success
        proto.evaluate(0.0)  # failure
    # After ≥4 reversals, step should have been halved
    assert proto._step_size < 0.1


# max_reversals freezes threshold


def test_max_reversals_freezes_threshold():
    proto = UpDownStaircaseProtocol(
        initial_threshold=0.5,
        direction="up",
        n_up=1,
        n_down=1,
        step_size=0.05,
        max_reversals=2,
    )
    # Drive reversals
    for _ in range(6):
        proto.evaluate(1.0)
        proto.evaluate(0.0)
    assert proto.n_reversals >= 2
    frozen_threshold = proto.threshold
    # Extra evaluations should not change threshold
    proto.evaluate(1.0)
    proto.evaluate(0.0)
    assert proto.threshold == frozen_threshold


# Smoothing


def test_smoothing_does_not_crash():
    proto = UpDownStaircaseProtocol(initial_threshold=0.5, smoothing=0.5)
    for i in range(20):
        proto.evaluate(float(i % 2))
    assert proto._n_evaluated == 20


# current_threshold


def test_current_threshold_tracks_adaptation():
    proto = UpDownStaircaseProtocol(initial_threshold=0.5, n_up=1, n_down=100, step_size=0.05)
    assert proto.current_threshold == proto.threshold == 0.5
    for _ in range(5):
        proto.evaluate(100.0)  # always crosses -> threshold rises every step
    assert proto.current_threshold == proto.threshold
    assert proto.current_threshold > 0.5


# reset


def test_reset_restores_initial_state():
    proto = UpDownStaircaseProtocol(initial_threshold=0.5, step_size=0.05)
    for _ in range(20):
        proto.evaluate(1.0)
        proto.evaluate(0.0)
    proto.reset()
    assert proto.threshold == pytest.approx(0.5)
    assert proto.n_reversals == 0
    assert proto.reversal_thresholds == []
    assert proto._n_evaluated == 0
    assert proto._step_size == pytest.approx(0.05)


def test_reset_preserves_params():
    proto = UpDownStaircaseProtocol(initial_threshold=2.0, direction="down", n_up=2, n_down=3)
    proto.reset()
    assert proto.direction == "down"
    assert proto.n_up == 2
    assert proto.n_down == 3


# repr


def test_repr():
    proto = UpDownStaircaseProtocol(initial_threshold=0.5)
    r = repr(proto)
    assert "UpDownStaircaseProtocol" in r
    assert "threshold" in r
    assert "n_reversals" in r


def test_defaults_settle_near_seventy_percent():
    """Regression: the defaults were (1, 2), which hardened after one success
    and settled near 30-40 % success instead of the documented 70.7 %."""
    rng = np.random.default_rng(0)
    proto = UpDownStaircaseProtocol(initial_threshold=0.0, step_size=0.05, step_factor=1)
    hits = [proto.evaluate(v)[0] for v in rng.standard_normal(20_000)]
    assert abs(np.mean(hits[2000:]) - 0.707) < 0.03
