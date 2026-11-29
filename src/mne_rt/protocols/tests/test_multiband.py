"""Tests for MultiBandProtocol."""

import math

import numpy as np
import pytest

from mne_rt.protocols import ThresholdProtocol, ZScoreProtocol
from mne_rt.protocols.multiband import MultiBandProtocol


def _up_proto(threshold=0.5):
    """ThresholdProtocol that rewards when value > threshold."""
    return ThresholdProtocol(threshold=threshold, direction="up")


def _down_proto(threshold=0.5):
    """ThresholdProtocol that rewards when value < threshold."""
    return ThresholdProtocol(threshold=threshold, direction="down")


class _FixedProtocol:
    """Returns a preset ``(crossed, magnitude)``, whatever it is given.

    MultiBandProtocol's job is combining two magnitudes, not producing them.
    Pinning the inputs keeps these tests independent of how a real protocol
    derives a magnitude from its own history.
    """

    def __init__(self, crossed, magnitude):
        self._result = (crossed, magnitude)
        self.current_threshold = 0.0

    def evaluate(self, value):
        return self._result


# Defaults


def test_defaults():
    proto = MultiBandProtocol(_up_proto(), _down_proto())
    assert proto.require_both is True
    assert proto.up_label == "up_band"
    assert proto.down_label == "down_band"
    assert proto.n_evaluated == 0


# AND logic (require_both=True) and OR logic (require_both=False). Thresholds
# 0.5: the up band crosses above (1.0, not 0.2), the down band below (0.0 or
# 0.1, not 0.8).


@pytest.mark.parametrize(
    "require_both, up, down, expected",
    [
        pytest.param(True, 1.0, 0.0, True, id="and_both"),
        pytest.param(True, 1.0, 0.8, False, id="and_only_up"),
        pytest.param(True, 0.2, 0.1, False, id="and_only_down"),
        pytest.param(True, 0.2, 0.8, False, id="and_neither"),
        pytest.param(False, 1.0, 0.0, True, id="or_both"),
        pytest.param(False, 1.0, 0.8, True, id="or_only_up"),
        pytest.param(False, 0.2, 0.1, True, id="or_only_down"),
        pytest.param(False, 0.2, 0.8, False, id="or_neither"),
    ],
)
def test_band_logic(require_both, up, down, expected):
    proto = MultiBandProtocol(_up_proto(0.5), _down_proto(0.5), require_both=require_both)
    crossed, mag = proto.evaluate(up, down)
    assert crossed == expected
    if not crossed:
        assert mag == 0.0


# magnitude — geometric mean when both > 0


@pytest.mark.parametrize("up_mag, down_mag", [(1.0, 1.0), (4.0, 0.5)])
def test_magnitude_geometric_mean(up_mag, down_mag):
    proto = MultiBandProtocol(
        _FixedProtocol(True, up_mag), _FixedProtocol(True, down_mag), require_both=True
    )
    crossed, mag = proto.evaluate(0.0, 0.0)  # _FixedProtocol ignores its input
    assert crossed
    assert mag == pytest.approx(math.sqrt(up_mag * down_mag))


# magnitude — arithmetic mean fallback when one is zero


def test_magnitude_arithmetic_fallback_up_zero():
    """up mag=0 (not crossed) but OR logic → fallback to arithmetic mean."""
    proto = MultiBandProtocol(
        _FixedProtocol(False, 0.0), _FixedProtocol(True, 1.0), require_both=False
    )
    # Only down crosses: mag_up=0, mag_down=1.0
    crossed, mag = proto.evaluate(0.2, 1.0)
    assert crossed
    assert mag == pytest.approx((0.0 + 1.0) / 2.0)


# n_evaluated counter


def test_n_evaluated_increments():
    proto = MultiBandProtocol(_up_proto(), _down_proto())
    for i in range(10):
        proto.evaluate(float(i), float(i))
    assert proto.n_evaluated == 10


# reset


def test_reset_counter():
    proto = MultiBandProtocol(_up_proto(), _down_proto())
    for _ in range(5):
        proto.evaluate(1.0, 0.0)
    proto.reset()
    assert proto.n_evaluated == 0


def test_reset_calls_inner_protocols():
    up = ZScoreProtocol(warmup_windows=5)
    down = ZScoreProtocol(warmup_windows=5)
    proto = MultiBandProtocol(up, down)
    for i in range(10):
        proto.evaluate(float(i), float(-i))
    proto.reset()
    assert up.n_evaluated == 0
    assert down.n_evaluated == 0


# Custom labels


def test_custom_labels():
    proto = MultiBandProtocol(_up_proto(), _down_proto(), up_label="alpha", down_label="theta")
    assert proto.up_label == "alpha"
    assert proto.down_label == "theta"


# repr


def test_repr():
    proto = MultiBandProtocol(_up_proto(), _down_proto(), up_label="alpha", down_label="theta")
    r = repr(proto)
    assert "MultiBandProtocol" in r
    assert "alpha" in r
    assert "theta" in r
