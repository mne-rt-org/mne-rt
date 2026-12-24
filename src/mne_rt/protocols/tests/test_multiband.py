"""MultiBandProtocol."""

import math

import pytest

from mne_rt.protocols import ThresholdProtocol, ZScoreProtocol
from mne_rt.protocols.multiband import MultiBandProtocol


class _FixedProtocol:
    """Returns a preset ``(crossed, magnitude)``, whatever it is given.

    MultiBandProtocol's job is combining two magnitudes, not producing them.
    """

    def __init__(self, crossed, magnitude):
        self._result = (crossed, magnitude)
        self.current_threshold = 0.0

    def evaluate(self, value):
        return self._result


# Thresholds 0.5: the up band crosses above (1.0, not 0.2), the down band
# below (0.0 or 0.1, not 0.8).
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
    proto = MultiBandProtocol(
        ThresholdProtocol(threshold=0.5, direction="up"),
        ThresholdProtocol(threshold=0.5, direction="down"),
        require_both=require_both,
    )
    crossed, mag = proto.evaluate(up, down)
    assert crossed == expected
    if not crossed:
        assert mag == 0.0


@pytest.mark.parametrize(
    "require_both, up, down, expected",
    [
        pytest.param(True, (True, 1.0), (True, 1.0), 1.0, id="geometric_mean"),
        pytest.param(True, (True, 4.0), (True, 0.5), math.sqrt(2.0), id="geometric_mean_unequal"),
        pytest.param(False, (True, 4.0), (True, 0.5), math.sqrt(2.0), id="geometric_mean_or"),
        pytest.param(False, (False, 0.0), (True, 1.0), 0.5, id="arithmetic_mean_when_one_is_zero"),
    ],
)
def test_magnitude_combines_the_two_bands(require_both, up, down, expected):
    proto = MultiBandProtocol(_FixedProtocol(*up), _FixedProtocol(*down), require_both=require_both)
    crossed, mag = proto.evaluate(0.0, 0.0)
    assert crossed
    assert mag == pytest.approx(expected)


def test_reset_starts_both_bands_over():
    up, down = ZScoreProtocol(warmup_windows=5), ZScoreProtocol(warmup_windows=5)
    proto = MultiBandProtocol(up, down)
    for i in range(10):
        proto.evaluate(float(i), float(-i))
    assert proto.n_evaluated == 10
    proto.reset()
    assert proto.n_evaluated == up.n_evaluated == down.n_evaluated == 0


def test_repr_shows_the_band_labels():
    proto = MultiBandProtocol(
        ThresholdProtocol(), ThresholdProtocol(), up_label="alpha", down_label="theta"
    )
    assert "alpha" in repr(proto) and "theta" in repr(proto)
