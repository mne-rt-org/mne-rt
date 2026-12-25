"""ShamProtocol."""

import json
import logging

import numpy as np
import pytest

from mne_rt.protocols import (
    OperantProtocol,
    ShamProtocol,
    ThresholdProtocol,
    YokedShamProtocol,
    ZScoreProtocol,
)


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"sham_rate": -0.1}, id="sham_rate_negative"),
        pytest.param({"sham_rate": 1.1}, id="sham_rate_above_one"),
        pytest.param({"buffer_len": 0}, id="buffer_len_zero"),
        pytest.param({"buffer_len": -5}, id="buffer_len_negative"),
    ],
)
def test_invalid_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        ShamProtocol(ThresholdProtocol(), **kwargs)


@pytest.mark.parametrize("sham_rate", [0.0, 0.4, 1.0])
def test_sham_rate_is_the_share_of_sham_windows(sham_rate):
    proto = ShamProtocol(ThresholdProtocol(), sham_rate=sham_rate, rng_seed=42)
    n = 500
    for i in range(n):
        proto.evaluate(float(i))
    assert len(proto.sham_log) == n
    assert proto.n_real + proto.n_sham == n == len(proto.sham_log)
    assert proto.sham_fraction == pytest.approx(proto.n_sham / n)
    assert abs(proto.sham_fraction - sham_rate) < 0.1
    if sham_rate in (0.0, 1.0):
        assert proto.sham_fraction == sham_rate


def test_the_inner_protocol_learns_from_sham_windows_too():
    inner = ZScoreProtocol(warmup_windows=5)
    proto = ShamProtocol(inner, sham_rate=1.0, rng_seed=0)
    for i in range(20):
        proto.evaluate(float(i))
    assert inner.n_evaluated == 20


def test_the_line_drawn_is_the_inner_protocols():
    proto = ShamProtocol(ThresholdProtocol(threshold=3.0), sham_rate=1.0, rng_seed=0)
    proto.evaluate(1.0)
    assert proto.current_threshold == 3.0

    class _NoThreshold:
        def evaluate(self, value):
            return False, 0.0

    assert ShamProtocol(_NoThreshold(), rng_seed=0).current_threshold is None


def test_rng_seed_repeats_the_same_shams():
    def run():
        proto = ShamProtocol(ThresholdProtocol(threshold=0.5), sham_rate=0.5, rng_seed=42)
        return [proto.evaluate(float(i)) for i in range(30)], proto.sham_log

    assert run() == run()


def test_a_sham_is_drawn_from_past_windows_only():
    """Regression: the window's real result was added to the pool before the
    draw, so with one slot a sham returned the real result itself."""
    sham = ShamProtocol(ThresholdProtocol(threshold=0.5), sham_rate=1.0, buffer_len=1, rng_seed=0)
    assert sham.evaluate(1.0) == (False, 0.0)  # crosses, but nothing past to draw
    assert sham.evaluate(0.0)[0]  # its sham is window 1's real result
    assert not sham.evaluate(1.0)[0]  # and this one window 2's


def test_sham_windows_are_rewarded_as_often_as_real_ones():
    """Regression: the pool started with buffer_len unrewarded entries, so
    sham windows were rewarded less often until it filled."""
    rng = np.random.default_rng(1)
    sham = ShamProtocol(ThresholdProtocol(threshold=0.0), sham_rate=0.5, buffer_len=60, rng_seed=1)
    rewarded = np.array([sham.evaluate(v)[0] for v in rng.standard_normal(120)])
    log = np.array(sham.sham_log)
    assert abs(rewarded[log].mean() - rewarded[~log].mean()) < 0.15


def test_time_is_passed_to_an_inner_protocol_that_takes_it():
    inner = OperantProtocol(ThresholdProtocol(threshold=0.0), schedule="FI", interval=10.0)
    sham = ShamProtocol(inner, sham_rate=0.0)
    rewarded = [sham.evaluate(1.0, t=t)[0] for t in (0.0, 5.0, 10.0, 12.0, 20.0)]
    assert rewarded == [False, False, True, False, True]


def test_yoked_sham_replays_outcomes_and_loops():
    outcomes = [(False, 0.0), (True, 1.5), (True, 0.0)]
    thresholds = [0.5, 0.7, None]
    proto = YokedShamProtocol(outcomes, thresholds=thresholds, loop=True)
    assert proto.current_threshold == 0.5
    got = [
        (proto.evaluate(999.0), proto.judged_threshold, proto.current_threshold) for _ in range(5)
    ]
    assert got == [
        ((False, 0.0), 0.5, 0.7),
        ((True, 1.5), 0.7, None),
        ((True, 0.0), None, 0.5),
        ((False, 0.0), 0.5, 0.7),
        ((True, 1.5), 0.7, None),
    ]
    assert proto.n_evaluated == 5


def test_yoked_sham_does_not_raise_when_exhausted_without_loop(caplog):
    proto = YokedShamProtocol([(True, 1.0)], thresholds=[0.5], loop=False)
    log = logging.getLogger("mne_rt")
    log.addHandler(caplog.handler)  # package logger does not propagate
    try:
        with caplog.at_level("WARNING", logger="mne_rt"):
            assert proto.evaluate(0.0) == (True, 1.0)
            assert proto.current_threshold is None
            assert proto.evaluate(0.0) == (False, 0.0)
            assert proto.evaluate(0.0) == (False, 0.0)
            assert proto.judged_threshold is None
            assert proto.n_evaluated == 3
            assert len([r for r in caplog.records if "ran past" in r.message]) == 1
            proto.reset()
            assert proto.n_evaluated == 0
            assert proto.evaluate(0.0) == (True, 1.0)
            assert proto.evaluate(0.0) == (False, 0.0)
            assert len([r for r in caplog.records if "ran past" in r.message]) == 2
    finally:
        log.removeHandler(caplog.handler)


@pytest.mark.parametrize(
    "outcomes, thresholds",
    [
        pytest.param([], None, id="empty"),
        pytest.param([("False", 0.0)], None, id="string_crossed"),
        pytest.param([(None, 0.0)], None, id="none_crossed"),
        pytest.param([(2, 0.0)], None, id="int_crossed_out_of_range"),
        pytest.param([(True, None)], None, id="none_magnitude"),
        pytest.param([(True, True)], None, id="bool_magnitude"),
        pytest.param([(True, -1.0)], None, id="negative_magnitude"),
        pytest.param([(True, float("nan"))], None, id="nan_magnitude"),
        pytest.param([(False, 0.5)], None, id="unrewarded_nonzero"),
        pytest.param([(True, 1.0)], [0.1, 0.2], id="threshold_length_mismatch"),
        pytest.param([(True, 1.0)], [float("nan")], id="nan_threshold"),
        pytest.param([(True, 1.0)], [True], id="bool_threshold"),
    ],
)
def test_yoked_sham_rejects_invalid_inputs(outcomes, thresholds):
    with pytest.raises(ValueError):
        YokedShamProtocol(outcomes, thresholds=thresholds)


def test_yoked_sham_from_session_loads_saved_json(tmp_path):
    path = tmp_path / "beh.json"
    path.write_text(
        json.dumps(
            {
                "data": {
                    "rewarded_sensor_power": [0, 1, 1],
                    "reward_sensor_power": [0.0, 2.0, 0.0],
                    "threshold_sensor_power": [0.4, 0.6, None],
                }
            }
        )
    )
    proto = YokedShamProtocol.from_session(path, "sensor_power")
    assert [(proto.evaluate(0.0), proto.judged_threshold) for _ in range(3)] == [
        ((False, 0.0), 0.4),
        ((True, 2.0), 0.6),
        ((True, 0.0), None),
    ]
    no_th = tmp_path / "no_th.json"
    no_th.write_text(json.dumps({"data": {"rewarded_a": [1, 0], "reward_a": [1.0, 0.0]}}))
    proto_no_th = YokedShamProtocol.from_session(no_th, "a", loop=False)
    assert proto_no_th.evaluate(0.0) == (True, 1.0)
    assert proto_no_th.evaluate(0.0) == (False, 0.0)
    assert proto_no_th.evaluate(0.0) == (False, 0.0)
    assert proto_no_th.judged_threshold is None
    with pytest.raises(FileNotFoundError):
        YokedShamProtocol.from_session(tmp_path / "missing.json", "sensor_power")
    with pytest.raises(KeyError, match="rewarded_other"):
        YokedShamProtocol.from_session(path, "other")


@pytest.mark.parametrize(
    "payload, exc, match",
    [
        pytest.param(None, ValueError, "JSON object", id="null_payload"),
        pytest.param({"meta": {}}, KeyError, "data", id="missing_data"),
        pytest.param({"data": []}, ValueError, "JSON object", id="non_dict_data"),
        pytest.param({"data": {"rewarded_a": [1]}}, KeyError, "reward_a", id="missing_reward"),
        pytest.param(
            {"data": {"rewarded_a": "010", "reward_a": [0.0, 1.0, 0.0]}},
            ValueError,
            "sequence",
            id="string_rewarded",
        ),
        pytest.param(
            {"data": {"rewarded_a": [1], "reward_a": [1.0, 0.0]}},
            ValueError,
            "length",
            id="length_mismatch",
        ),
    ],
)
def test_yoked_sham_from_session_rejects_malformed_json(tmp_path, payload, exc, match):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(exc, match=match):
        YokedShamProtocol.from_session(path, "a")
