"""What every protocol does alike: reset, magnitudes, units, smoothing, and the
threshold each window was judged against."""

from __future__ import annotations

import json

import numpy as np
import pytest

from mne_rt.protocols import (
    LinearTrendProtocol,
    MultiBandProtocol,
    OperantProtocol,
    PercentileProtocol,
    RLProtocol,
    ShamProtocol,
    ThresholdProtocol,
    TransferProtocol,
    UpDownStaircaseProtocol,
    YokedShamProtocol,
    ZScoreProtocol,
)
from mne_rt.protocols._utils import judged_threshold, restore_protocol, snapshot_protocol


def _values(n=200, seed=0):
    rng = np.random.default_rng(seed)
    return 1.0 + 0.3 * np.sin(np.arange(n) / 7.0) + 0.2 * rng.standard_normal(n)


def _run(proto, values):
    return [proto.evaluate(float(v)) for v in values]


def _state(proto):
    """A protocol's public values: counters, logs, rates and thresholds."""
    state = {}
    for name in dir(proto):
        if name.startswith("_"):
            continue
        value = getattr(proto, name)
        if value is None or isinstance(value, (bool, int, float, str, list, tuple)):
            state[name] = repr(value)  # repr: NaN equals NaN
    return state


@pytest.fixture()
def prior(tmp_path):
    """A saved session for TransferProtocol to start from."""
    path = tmp_path / "beh.json"
    path.write_text(
        json.dumps(
            {"meta": {"modalities": ["sensor_power"]}, "data": {"sensor_power": [0.6, 0.9, 1.2]}}
        )
    )
    return path


# Deterministic settings: the random protocols draw anew after a reset.
_PROTOCOLS = {
    "threshold": lambda prior: ThresholdProtocol(1.0, adaptive=True, adapt_rate=0.5),
    "zscore": lambda prior: ZScoreProtocol(warmup_windows=5, smoothing=0.3),
    "percentile": lambda prior: PercentileProtocol(60, history_len=20, smoothing=0.3),
    "trend": lambda prior: LinearTrendProtocol(window=5, warmup_windows=5, smoothing=0.3),
    "staircase": lambda prior: UpDownStaircaseProtocol(1.0, step_size=0.05, smoothing=0.3),
    "rl": lambda prior: RLProtocol(initial_threshold=1.0, epsilon=0.0, warmup_windows=5),
    "sham": lambda prior: ShamProtocol(
        ZScoreProtocol(warmup_windows=5), sham_rate=1.0, buffer_len=1
    ),
    "yoked_sham": lambda prior: YokedShamProtocol([(False, 0.0), (True, 1.5), (True, 0.0)]),
    "operant": lambda prior: OperantProtocol(
        ZScoreProtocol(warmup_windows=5), schedule="FR", ratio=2
    ),
    "transfer": lambda prior: TransferProtocol(fname=prior, modality="sensor_power"),
}


@pytest.mark.parametrize("name", [n for n in _PROTOCOLS if n != "threshold"])
def test_reset_starts_over(name, prior):
    """After reset a protocol judges as a new one would, wrapped protocols included.

    ThresholdProtocol keeps the threshold it adapted to: see its own tests.
    """
    proto = _PROTOCOLS[name](prior)
    first = _run(proto, _values())
    proto.reset()
    assert _state(proto) == _state(_PROTOCOLS[name](prior))
    assert _run(proto, _values()) == first


@pytest.mark.parametrize("name", _PROTOCOLS)
def test_magnitude_is_zero_unless_rewarded(name, prior):
    results = _run(_PROTOCOLS[name](prior), _values())
    assert any(crossed for crossed, _ in results)
    for crossed, magnitude in results:
        assert magnitude >= 0.0
        assert crossed or magnitude == 0.0


@pytest.mark.parametrize("name", _PROTOCOLS)
def test_repr_names_the_protocol(name, prior):
    proto = _PROTOCOLS[name](prior)
    assert repr(proto).startswith(f"{type(proto).__name__}(")


@pytest.mark.parametrize(
    "make",
    [
        lambda: ThresholdProtocol(threshold=0.5, smoothing=0.5),
        lambda: UpDownStaircaseProtocol(0.5, n_down=100, step_size=0.01, smoothing=0.5),
    ],
    ids=["threshold", "staircase"],
)
def test_smoothing_delays_the_response_to_a_step(make):
    step = [0.0] * 10 + [1.0] * 10
    first = [crossed for crossed, _ in _run(make(), step)].index(True)
    assert first > 10


@pytest.mark.parametrize(
    "make",
    [
        lambda s: ThresholdProtocol(threshold=2.0 * s, direction="up"),
        lambda s: ZScoreProtocol(warmup_windows=50, zscore_threshold=0.5),
        lambda s: RLProtocol(initial_threshold=2.0 * s, warmup_windows=3, epsilon=0.0, lr=0.1),
    ],
    ids=["threshold", "zscore", "rl"],
)
@pytest.mark.parametrize("k", [1e-24, 1e-14, 1e6])
def test_units_change_nothing(make, k):
    """Magnitudes and adaptive steps are in sigma: scaling the signal by k
    scales the threshold and changes no verdict or magnitude."""
    xs = np.random.default_rng(1).normal(3.0, 0.7, 300)
    base, scaled = make(1.0), make(k)
    out, out_k = _run(base, xs), _run(scaled, xs * k)
    assert [c for c, _ in out_k] == [c for c, _ in out]
    np.testing.assert_allclose([m for _, m in out_k], [m for _, m in out], rtol=1e-9)
    assert scaled.current_threshold / k == pytest.approx(base.current_threshold, rel=1e-9)


# judged_threshold: the level each evaluate() compared against.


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


def test_judged_threshold_is_none_before_judging_and_after_reset():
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
def test_wrappers_report_the_wrapped_protocols_judged_threshold(wrap):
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


# Random ones too: a snapshot must put the generator back.
_RANDOM = {
    "rl_exploring": lambda prior: RLProtocol(
        initial_threshold=1.0, epsilon=0.3, warmup_windows=5, rng_seed=1
    ),
    "sham_random": lambda prior: ShamProtocol(
        ThresholdProtocol(1.0, adaptive=True, adapt_rate=0.5), sham_rate=0.5, rng_seed=1
    ),
    "operant_vr": lambda prior: OperantProtocol(
        ZScoreProtocol(warmup_windows=5), schedule="VR", ratio=3, rng_seed=1
    ),
}


@pytest.mark.parametrize("name", [*_PROTOCOLS, *_RANDOM])
def test_restoring_a_snapshot_undoes_the_windows_since(name, prior):
    """record_main drops a window that fails after its protocols judged it: they
    must forget it too, and judge the next windows as if it never came."""
    make = {**_PROTOCOLS, **_RANDOM}[name]
    kept, undone = make(prior), make(prior)
    values = _values()
    _run(kept, values[:100])
    _run(undone, values[:100])
    state = undone._snapshot()  # not snapshot_protocol, which hides a refusal
    _run(undone, 5.0 * _values(3, seed=1))  # the dropped windows
    restore_protocol(undone, state)
    assert _state(undone) == _state(kept)
    assert _run(undone, values[100:]) == _run(kept, values[100:])


def test_restoring_a_snapshot_undoes_both_bands_of_a_multiband():
    def make():
        return MultiBandProtocol(
            ThresholdProtocol(1.0, adaptive=True, adapt_rate=0.5),
            PercentileProtocol(40, history_len=20, direction="down"),
        )

    kept, undone = make(), make()
    pairs = list(zip(_values(), _values(seed=2)))
    for up, down in pairs[:100]:
        kept.evaluate(up, down)
        undone.evaluate(up, down)
    state = snapshot_protocol(undone)
    undone.evaluate(9.0, -9.0)
    restore_protocol(undone, state)
    assert [undone.evaluate(*p) for p in pairs[100:]] == [kept.evaluate(*p) for p in pairs[100:]]


def test_a_snapshot_does_not_grow_with_the_run():
    """Taken every window: the logs kept for the whole run are saved by length."""
    proto = ShamProtocol(ThresholdProtocol(1.0), rng_seed=0)
    _run(proto, _values(5000))
    assert snapshot_protocol(proto)["sham_log"] == ("length", 5000)


class _Custom:
    def evaluate(self, value):
        return value > 0, 1.0


def test_a_custom_protocol_or_one_wrapping_it_has_no_snapshot():
    assert snapshot_protocol(_Custom()) is None
    assert snapshot_protocol(ShamProtocol(_Custom())) is None


def test_a_snapshot_refuses_state_it_does_not_know_but_the_run_goes_on():
    """A subclass of a built-in may add any state: it is then not undone, as a
    custom protocol, rather than end the run."""

    class Logged(ThresholdProtocol):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.log = []  # neither growing nor constant

    proto = Logged(1.0)
    with pytest.raises(TypeError, match="Logged.log"):
        proto._snapshot()
    assert snapshot_protocol(proto) is None
