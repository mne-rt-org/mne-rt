"""Marker streams, condition latching and feedback gating."""

from __future__ import annotations

import json
import pathlib
import time

import numpy as np
import pytest

from mne_rt.tests._helpers import _CountingProtocol, _make_array_data, _make_rt_stream

pytestmark = pytest.mark.usefixtures("fast_clock")


class _RecordingSender:
    """Stands in for an OSC or LSL sender, counting what actually goes out."""

    def __init__(self):
        self.sends = []

    def send_all(self, names, values):
        self.sends.append((list(names), list(values)))

    def push(self, names, values):
        self.sends.append((list(names), list(values)))


_MARKER_ID = {"speech": 1, "rest": 2}


def _gated_session(
    tmp_path, array_info, *, codes, onsets, duration=12.0, wait=0.0, marker_id=_MARKER_ID, **kwargs
):
    """Run a short gated session against an array stream and a marker schedule.

    Its tests are ``real_time``: the schedule starts at connect, before
    record_main's setup, so a sped-up clock moves the markers into the setup.
    """
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info, duration=40.0), array_info, n_repeat=np.inf)
    nf.connect_marker_array(codes=codes, onsets=onsets, marker_id=marker_id)
    time.sleep(wait)
    kwargs.setdefault("modality", "sensor_power")
    nf.record_main(duration=duration, winsize=1.0, **kwargs, viewers=[])
    return nf


def test_marker_array_stream_delivers_each_marker_once():
    """The high-water mark is what stops a marker being consumed twice.

    ``get_data`` returns the *entire* buffer on every call, so a poll loop
    without the mark would re-deliver everything it had already seen.
    """
    from mne_rt import MarkerArrayStream

    stream = MarkerArrayStream([1, 2, 3], [0.05, 0.15, 0.25], bufsize=16)
    stream.connect()
    try:
        seen, hwm = [], 0.0
        deadline = time.time() + 3.0
        while time.time() < deadline and len(seen) < 3:
            data, ts = stream.get_data()
            for i in range(ts.size):
                if ts[i] > hwm:
                    seen.append(int(data[0, i]))
            if ts.size:
                hwm = max(hwm, float(ts.max()))
            time.sleep(0.01)
    finally:
        stream.disconnect()

    assert seen == [1, 2, 3]


@pytest.mark.real_time
def test_marker_array_stream_uses_the_lsl_clock():
    """Markers and window onsets must be comparable without conversion."""
    from mne_lsl.lsl import local_clock

    from mne_rt import MarkerArrayStream

    stream = MarkerArrayStream([7], [0.0], bufsize=4)
    stream.connect()
    try:
        deadline = time.time() + 2.0
        ts = np.zeros(1)
        while time.time() < deadline and not ts.max():
            ts = stream.get_data()[1]
            time.sleep(0.01)
        assert ts.max() > 0
        assert abs(float(ts.max()) - local_clock()) < 1.0
    finally:
        stream.disconnect()


def test_marker_array_stream_zero_winsize_returns_nothing():
    """`ArrayStream` gets this wrong: a `[-0:]` slice returns the whole buffer."""
    from mne_rt import MarkerArrayStream

    stream = MarkerArrayStream([1], [0.0], bufsize=8).connect()
    try:
        data, ts = stream.get_data(0)
        assert data.shape == (1, 0) and ts.size == 0
    finally:
        stream.disconnect()


def test_marker_array_stream_rejects_mismatched_schedule():
    from mne_rt import MarkerArrayStream

    with pytest.raises(ValueError, match="same length"):
        MarkerArrayStream([1, 2], [0.0])
    with pytest.raises(ValueError, match="non-decreasing"):
        MarkerArrayStream([1, 2], [1.0, 0.0])


def test_marker_stream_is_not_spliced_onto_self(tmp_path, array_info):
    """`_finalize_stream` copies every non-dunder callable onto the RTStream.

    Running the marker stream through it would rebind `self.get_data`,
    `self.disconnect` and `self._push` to the marker stream, quietly cutting
    the signal path.
    """
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info), array_info, n_repeat=np.inf)
    signal_get_data = nf.get_data
    try:
        nf.connect_marker_array(codes=[1], onsets=[0.0], marker_id={"speech": 1})
        assert nf.get_data is signal_get_data
        assert nf.get_data.__self__ is nf.stream
    finally:
        nf.stream.disconnect()
        nf.marker_stream.disconnect()


def test_unknown_marker_channel_names_what_is_available(tmp_path):
    """mne-lsl's own message does not list the names the stream does publish."""

    class _Stub:
        info = {"nchan": 1, "sfreq": 0.0, "ch_names": ["0"]}
        disconnected = False

        def disconnect(self):
            self.disconnected = True

    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    stub = _Stub()
    with pytest.raises(ValueError, match=r"\['0'\]") as excinfo:
        nf._attach_marker_stream(stub, marker_id={"go": 1}, ch_name="markers")

    # An outlet that does not label its channel surfaces as "0".
    assert "'0', '1'" in str(excinfo.value)
    assert stub.disconnected


def test_gate_conditions_without_a_marker_stream_is_refused(tmp_path, array_info):
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info), array_info, n_repeat=np.inf)
    try:
        with pytest.raises(RuntimeError, match="needs a marker stream"):
            nf.record_main(
                duration=1.0,
                modality="sensor_power",
                gate_conditions=["speech"],
                viewers=[],
            )
    finally:
        nf.stream.disconnect()


@pytest.mark.parametrize(
    ("marker_id", "match"),
    [({"speech": 1}, "not in the marker stream"), (None, "can never match")],
)
def test_gate_condition_that_can_never_match_is_refused(tmp_path, array_info, marker_id, match):
    """A typo here would otherwise mute the whole session in silence; without a
    marker_id map, so would any name."""
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info), array_info, n_repeat=np.inf)
    nf.connect_marker_array(codes=[1], onsets=[0.0], marker_id=marker_id)
    try:
        with pytest.raises(ValueError, match=match):
            nf.record_main(
                duration=1.0,
                modality="sensor_power",
                gate_conditions=["speach"],
                viewers=[],
            )
    finally:
        nf.stream.disconnect()
        nf.marker_stream.disconnect()


@pytest.mark.real_time
def test_condition_latches_and_switches_with_the_markers(tmp_path, array_info):
    """Latch, not containment: every window after the first marker is labelled.

    With 50 % overlap most windows contain no marker at all, so a containment
    rule would leave them unlabelled. And `condition` and `n_markers` agree
    about which window a marker is in: the post-fetch poll also consumes
    markers newer than the window's last sample, and letting one of those
    label the window would open the gate early.
    """
    nf = _gated_session(tmp_path, array_info, codes=[1, 2], onsets=[2.0, 6.0], duration=10.0)

    counts = nf.window_marker_counts
    assert counts
    assert sum(counts) == len(nf.markers)  # each of the run's markers, once
    # The schedule starts at connect, so on a slow runner "speech" can come
    # before the run: then it is the starting condition, not the run's marker.
    labels = [{1: "speech", 2: "rest"}[code] for _, code in nf.markers]
    assert labels in (["speech", "rest"], ["rest"])
    # No condition until the first marker: "nothing has been announced yet" is
    # not the same as a condition, and a gated session must not treat it as one.
    condition = None if len(labels) == 2 else "speech"
    expected = []
    for n in counts:
        for _ in range(n):
            condition = labels.pop(0)
        expected.append(condition)
    assert nf.window_conditions == expected
    assert expected[-1] == "rest"


@pytest.mark.real_time
def test_a_marker_before_the_run_is_only_its_starting_condition(tmp_path, array_info):
    """It labels the first windows, but is not one of the run's markers."""
    nf = _gated_session(
        tmp_path, array_info, codes=[1, 2], onsets=[0.0, 8.0], duration=12.0, wait=1.0
    )

    assert [code for _, code in nf.markers] == [2]
    assert sum(nf.window_marker_counts) == 1
    assert nf.window_conditions[0] == "speech"


class _LateMarkers:
    """A marker stream whose markers are read only ``delay`` s after their stamp."""

    def __init__(self, stream, delay):
        self._stream, self._delay = stream, delay

    def __getattr__(self, name):
        return getattr(self._stream, name)

    def get_data(self, *args, **kwargs):
        from mne_lsl.lsl import local_clock

        data, ts = self._stream.get_data(*args, **kwargs)
        ts = ts.copy()
        ts[ts > local_clock() - self._delay] = 0.0  # 0.0: not written yet
        return data, ts


@pytest.mark.real_time
def test_a_marker_read_after_its_window_is_counted_in_the_next(tmp_path, array_info):
    """Its own window is done when it is read, so the next one counts it, as it
    is also where the condition switches."""
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info, duration=40.0), array_info, n_repeat=np.inf)
    nf.connect_marker_array(codes=[1], onsets=[3.0], marker_id={"speech": 1})
    nf.marker_stream = _LateMarkers(nf.marker_stream, delay=1.5)
    nf.record_main(
        duration=8.0,
        winsize=1.0,
        modality="sensor_power",
        viewers=[],
    )

    counts = nf.window_marker_counts
    assert sum(counts) == len(nf.markers) == 1
    assert counts[nf.window_conditions.index("speech")] == 1


@pytest.mark.real_time
def test_every_marker_is_counted_exactly_once(tmp_path, array_info):
    """Overlapping windows must not double-count a contained marker."""
    nf = _gated_session(
        tmp_path, array_info, codes=[1, 2, 1], onsets=[2.0, 5.0, 8.0], duration=11.0
    )

    # The invariant, not a count that depends on how long setup took: every
    # marker the run saw is attributed to exactly one window.
    assert len(nf.markers) >= 2
    assert max(nf.window_marker_counts) <= 1
    assert sum(nf.window_marker_counts) == len(nf.markers)


@pytest.mark.real_time
@pytest.mark.parametrize(
    ("marker_id", "gate"),
    [(_MARKER_ID, ["speech"]), (None, [1])],  # windows of an unmapped code carry "1"
    ids=["names", "codes"],
)
def test_gating_mutes_the_protocol_and_the_senders(tmp_path, array_info, marker_id, gate):
    """A muted window still records a value, but drives nothing outward.

    And every per-window record keeps one row per window: a missing reward
    placeholder would shift every later reward row silently.
    """
    proto = _CountingProtocol(threshold=-1e30)
    osc, lsl = _RecordingSender(), _RecordingSender()
    nf = _gated_session(
        tmp_path,
        array_info,
        codes=[1, 2],
        onsets=[0.2, 5.0],
        duration=10.0,
        marker_id=marker_id,
        gate_conditions=gate,
        protocol={"sensor_power": proto},
        outputs=[osc, lsl],
    )

    n_windows = len(nf.nf_data["sensor_power"])
    n_live = n_windows - nf.n_gated_windows
    assert 0 < n_live < n_windows  # the gate really did open and close
    assert len(proto.values) == n_live
    assert len(osc.sends) == n_live
    assert len(lsl.sends) == n_live
    # The trace itself stays dense -- a muted window is recorded, not skipped.
    assert len(nf.window_gated) == n_windows
    assert sum(nf.window_gated) == nf.n_gated_windows
    for per_window in (
        nf.reward_data["sensor_power"],
        nf.window_onsets,
        nf.window_conditions,
        nf.window_marker_counts,
    ):
        assert len(per_window) == n_windows


@pytest.mark.real_time
def test_ungated_session_is_unchanged(tmp_path, array_info):
    """`gate_conditions=None` must behave exactly as it did before."""
    proto = _CountingProtocol(threshold=-1e30)
    osc = _RecordingSender()
    nf = _gated_session(
        tmp_path,
        array_info,
        codes=[1, 2],
        onsets=[0.2, 5.0],
        duration=8.0,
        protocol={"sensor_power": proto},
        outputs=[osc],
    )

    n_windows = len(nf.nf_data["sensor_power"])
    assert nf.n_gated_windows == 0
    assert len(proto.values) == n_windows
    assert len(osc.sends) == n_windows
    # Windows are still labelled -- annotation happens whether or not it gates.
    assert nf.window_conditions[0] == "speech"


def test_warmup_no_longer_rewards_native_units(tmp_path, array_info):
    """`_apply_zscore` passes the raw value through until warmup completes.

    Evaluating those windows rewarded native-unit power (~1e-11) against a
    z-score-calibrated threshold -- random reinforcement at the start of every
    run.
    """
    proto = _CountingProtocol(threshold=-1e30)
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info, duration=40.0), array_info, n_repeat=np.inf)
    nf.record_main(
        duration=10.0,
        winsize=1.0,
        modality="sensor_power",
        protocol={"sensor_power": proto},
        viewers=[],
        normalize={"warmup": 6},
    )

    n_windows = len(nf.nf_data["sensor_power"])
    assert n_windows > 6
    assert len(proto.values) == n_windows - 5  # windows 1..5 are pass-through
    # Nothing the protocol saw is still in native units.
    assert max(abs(v) for v in proto.values) > 1e-6


@pytest.mark.real_time
def test_markers_and_gate_round_trip_through_save(tmp_path, array_info):
    nf = _gated_session(
        tmp_path,
        array_info,
        codes=[1, 2],
        onsets=[0.2, 5.0],
        duration=10.0,
        gate_conditions=["speech"],
    )

    path = next(pathlib.Path(nf.subject_dir).rglob("*_beh.json"))
    payload = json.loads(path.read_text())

    # The data block stays modality-only: meta["modalities"], the TSV columns
    # and TransferProtocol all derive from its keys.
    assert set(payload["data"]) == {"sensor_power"}
    assert payload["windows"]["condition"][0] == "speech"
    assert set(payload["windows"]["gated"]) == {0, 1}
    assert payload["meta"]["gate_conditions"] == ["speech"]
    assert payload["meta"]["n_gated_windows"] > 0
    assert payload["meta"]["marker_id"] == {"speech": 1, "rest": 2}
    # The raw markers, as ground truth for anything the columns cannot express.
    assert payload["markers"]["code"] == [1, 2]

    # And the TSV carries the marker columns, before the modalities.
    tsv = next(pathlib.Path(nf.subject_dir).rglob("*_beh.tsv"))
    lines = tsv.read_text().splitlines()
    header = lines[0].split("\t")
    assert header[:5] == ["onset", "duration", "condition", "n_markers", "gated"]
    assert lines[1].split("\t")[2] == "speech"


def test_reconnecting_the_signal_stream_drops_the_marker_stream_loudly(
    tmp_path, array_info, monkeypatch
):
    """Marker timestamps only mean anything against the recording they came with.

    Dropping one silently would leave a session that looks gated but never gates.
    `caplog` cannot see this: the package logger sets ``propagate = False``.
    """
    from mne_rt import rt_stream as rt_stream_mod

    warnings_seen = []
    monkeypatch.setattr(
        rt_stream_mod.logger,
        "warning",
        lambda msg, *a, **kw: warnings_seen.append(str(msg)),
    )

    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info), array_info, n_repeat=np.inf)
    nf.connect_marker_array(codes=[1], onsets=[0.0], marker_id={"speech": 1})
    try:
        nf.connect_to_array(_make_array_data(array_info), array_info, n_repeat=np.inf)
        assert nf.marker_stream is None
        assert any("drops the marker stream" in w for w in warnings_seen)
    finally:
        nf.stream.disconnect()


def test_no_marker_stream_leaves_the_table_unchanged(tmp_path, array_info):
    """The marker columns must not appear for a session that had no markers.

    They are appended per window, so placeholders would give every existing
    user's table three new all-empty columns. (No save() here: record_main
    writes the JSON and the TSV by default.)
    """
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info, duration=20.0), array_info, n_repeat=np.inf)
    nf.record_main(
        duration=4.0,
        winsize=1.0,
        modality="sensor_power",
        viewers=[],
    )

    assert nf.window_conditions == []
    payload = json.loads(next(pathlib.Path(nf.subject_dir).rglob("*_beh.json")).read_text())
    # The artifact flags, tracked by default, are the session's, not markers'.
    assert set(payload["windows"]) == {"onset", "duration", "onset_lsl", "artifact"}
    assert "markers" not in payload

    tsvs = list(pathlib.Path(nf.subject_dir).rglob("*_beh.tsv"))
    assert tsvs, "record_main must write the TSV by default, without save()"
    header = tsvs[0].read_text().splitlines()[0].split("\t")
    assert header == ["onset", "duration", "sensor_power"]


def test_marker_overflow_is_detectable_before_the_read():
    """`n_new_samples` is reset by `get_data`, so it has to be read first.

    Read afterwards it is always 0, and the one diagnostic that would tell a
    user their markers were overwritten never fires.
    """
    from mne_rt import MarkerArrayStream

    stream = MarkerArrayStream([1, 2, 3, 4], [0.0, 0.01, 0.02, 0.03], bufsize=2)
    stream.connect()
    try:
        deadline = time.time() + 2.0
        while time.time() < deadline and stream.n_new_samples < 2:
            time.sleep(0.01)
        assert stream.n_new_samples >= 2
        stream.get_data()
        assert stream.n_new_samples == 0
    finally:
        stream.disconnect()


def test_sidecar_omits_empty_levels():
    """`"Levels": null` would break a reader doing `Levels.items()`."""
    from mne_rt.tools.bids_io import describe_nf_columns

    cols = describe_nf_columns(
        nf_data={"sensor_power": [1.0]},
        windows={"condition": ["speech"], "n_markers": [1], "gated": [0]},
    )
    assert "Levels" not in cols["condition"]

    cols = describe_nf_columns(
        nf_data={"sensor_power": [1.0]},
        windows={"condition": ["speech"], "n_markers": [1], "gated": [0]},
        meta={"marker_id": {"speech": 1, "rest": 2}},
    )
    assert cols["condition"]["Levels"] == {"rest": "rest", "speech": "speech"}


@pytest.mark.real_time
@pytest.mark.parametrize(
    ("marker_id", "keys", "labels"),
    [
        (_MARKER_ID, ("speech", "rest"), ("speech", "rest")),
        (None, (1, "2"), ("1", "2")),  # by code: an int or its digits, never judged before
        (_MARKER_ID, (1, "rest"), ("speech", "rest")),  # a mapped code stands for its name
    ],
    ids=["names", "codes", "mapped-code"],
)
def test_each_condition_is_judged_by_its_own_protocol(
    tmp_path, array_info, marker_id, keys, labels
):
    """A window is judged by its condition's protocol; one with none is not judged."""
    speech, rest = _CountingProtocol(threshold=-1e30), _CountingProtocol(threshold=-1e30)
    nf = _gated_session(
        tmp_path,
        array_info,
        codes=[1, 2],
        onsets=[4.0, 8.0],
        duration=12.0,
        marker_id=marker_id,
        protocol={"sensor_power": dict(zip(keys, (speech, rest)))},
    )

    conds = nf.window_conditions
    assert len(speech.values) == conds.count(labels[0]) > 0
    assert len(rest.values) == conds.count(labels[1]) > 0
    unjudged = [c not in labels for c in conds]
    thresholds = np.asarray(nf.threshold_data["sensor_power"])
    assert np.isnan(thresholds[unjudged]).all()
    assert not any(np.asarray(nf.rewarded_data["sensor_power"])[unjudged])


@pytest.mark.parametrize(
    ("markers", "protocol", "error", "match"),
    [
        (False, {"sensor_power": {"speech": None}}, RuntimeError, "needs a marker stream"),
        (True, {"sensor_power": {"speach": None}}, ValueError, "not in the marker stream"),
        (True, {"speech": None}, ValueError, "It is a condition"),
        (None, {"sensor_power": {"speech": None}}, ValueError, "can never match"),
        (True, {"sensor_power": {1: None, "speech": None}}, ValueError, "twice"),
        (True, {"sensor_power": {1.5: None}}, ValueError, "not in the marker stream"),
        (True, {"sensor_power": {7: None}}, ValueError, "not in the marker stream"),
    ],
)
def test_protocols_per_condition_are_checked(tmp_path, array_info, markers, protocol, error, match):
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info), array_info, n_repeat=np.inf)
    if markers is not False:
        marker_id = {"speech": 1} if markers else None
        nf.connect_marker_array(codes=[1], onsets=[0.0], marker_id=marker_id)
    try:
        with pytest.raises(error, match=match):
            nf.record_main(duration=1.0, modality="sensor_power", protocol=protocol, viewers=[])
    finally:
        nf.stream.disconnect()
        if markers is not False:
            nf.marker_stream.disconnect()


@pytest.mark.real_time
def test_scp_trial_baseline_is_the_shift_since_the_latest_marker(tmp_path, array_info):
    nf = _gated_session(
        tmp_path,
        array_info,
        codes=[1, 2],
        onsets=[4.0, 8.0],
        duration=12.0,
        modality=["scp@level", "scp@trial"],
        modality_params={"scp@trial": {"baseline": "trial"}},
        signal_smoothing=1.0,
    )

    level = np.asarray(nf.nf_data["scp@level"])
    trial = np.asarray(nf.nf_data["scp@trial"])
    starts = [0] + [k for k, n in enumerate(nf.window_marker_counts) if n]
    assert len(starts) == 3
    for start, end in zip(starts, starts[1:] + [len(level)]):
        assert trial[start] == 0.0
        np.testing.assert_allclose(trial[start:end], level[start:end] - level[start], atol=1e-12)


@pytest.mark.real_time
@pytest.mark.parametrize(
    ("marker_id", "trial_markers", "codes", "onsets"),
    [
        (_MARKER_ID, ["speech"], [1, 2, 1], [3.0, 6.0, 9.0]),
        (None, [1], [1, 2, 1], [3.0, 6.0, 9.0]),
        (_MARKER_ID, [1], [1, 2, 1, 2], [3.0, 6.0, 9.0, 9.0]),
    ],
    ids=["names", "codes", "code_with_map_and_same_window"],
)
def test_scp_trial_markers_only_reset_on_chosen_markers(
    tmp_path, array_info, marker_id, trial_markers, codes, onsets
):
    nf = _gated_session(
        tmp_path,
        array_info,
        codes=codes,
        onsets=onsets,
        duration=12.0,
        marker_id=marker_id,
        modality=["scp@level", "scp@all", "scp@trial"],
        modality_params={
            "scp@all": {"baseline": "trial"},
            "scp@trial": {"baseline": "trial", "trial_markers": trial_markers},
        },
        signal_smoothing=1.0,
    )

    level = np.asarray(nf.nf_data["scp@level"])
    all_trial = np.asarray(nf.nf_data["scp@all"])
    trial = np.asarray(nf.nf_data["scp@trial"])
    win_markers = [k for k, n in enumerate(nf.window_marker_counts) if n]
    assert len(win_markers) == 3  # the response marker is still recorded
    assert sum(nf.window_marker_counts) == len(codes)
    # scp@all resets on every marker window; scp@trial skips the response-only one.
    assert all_trial[win_markers[1]] == 0.0
    assert trial[win_markers[1]] != 0.0
    starts = [0, win_markers[0], win_markers[2]]
    for start, end in zip(starts, starts[1:] + [len(level)]):
        assert trial[start] == 0.0
        np.testing.assert_allclose(trial[start:end], level[start:end] - level[start], atol=1e-12)


@pytest.mark.parametrize(
    ("marker_id", "trial_markers", "match"),
    [
        (_MARKER_ID, ["speach"], "never reset the trial reference"),
        (None, ["speech"], "no marker_id map"),
    ],
)
def test_scp_trial_markers_refuses_unmatched_markers(
    tmp_path, array_info, marker_id, trial_markers, match
):
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info), array_info, n_repeat=np.inf)
    nf.connect_marker_array(codes=[1], onsets=[0.0], marker_id=marker_id)
    try:
        with pytest.raises(ValueError, match=match):
            nf.record_main(
                duration=1.0,
                modality="scp",
                modality_params={"scp": {"baseline": "trial", "trial_markers": trial_markers}},
                viewers=[],
            )
    finally:
        nf._disconnect()


def test_a_late_trial_reference_is_reported(tmp_path, array_info, fast_clock):
    """A trial's first windows without a value move its reference later, and its
    shifts with it: that must not pass for a shift from the cue."""
    import logging

    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info, duration=20.0), array_info, n_repeat=np.inf)
    nf.connect_marker_array(codes=[1], onsets=[1000.0], marker_id={"speech": 1})  # none
    from mne_rt.modalities import Scp

    calls = []

    class Late(Scp):
        name = "late_scp"

        def __call__(self, window):  # no value for the run's first two windows
            calls.append(1)
            return float("nan") if len(calls) <= 2 else float(len(calls))

    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logging.getLogger("mne_rt").addHandler(handler)
    try:
        nf.record_main(
            duration=4.0,
            winsize=0.5,
            modality=Late(baseline="trial"),
            signal_smoothing=1.0,
            viewers=[],
        )
    finally:
        logging.getLogger("mne_rt").removeHandler(handler)
        nf._disconnect()
    values = nf.nf_data["late_scp"]
    assert np.isnan(values[:2]).all() and values[2] == 0.0  # the reference: window 3
    late = [r.getMessage() for r in records if "trial reference" in r.getMessage()]
    assert len(late) == 1 and "2 window(s)" in late[0]


def test_scp_trial_baseline_needs_a_marker_stream(tmp_path, array_info):
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info), array_info, n_repeat=np.inf)
    try:
        with pytest.raises(RuntimeError, match="needs a marker stream"):
            nf.record_main(
                duration=1.0,
                modality="scp",
                modality_params={"scp": {"baseline": "trial"}},
                viewers=[],
            )
        with pytest.raises(ValueError, match="baseline must be None or 'trial'"):
            nf.record_main(
                duration=1.0,
                modality="scp",
                modality_params={"scp": {"baseline": "session"}},
                viewers=[],
            )
    finally:
        nf.stream.disconnect()


@pytest.mark.parametrize(
    ("key", "labels", "expected"),
    [
        ("speech", {1: "speech"}, "speech"),
        (1, {1: "speech"}, "speech"),  # a mapped code: its name
        ("1", {1: "speech"}, "speech"),
        (7, {1: "speech"}, None),  # outside a map: a typo, or never carried (one-hot)
        (7, {}, "7"),  # without a map, windows carry their code
        (np.int64(7), {}, "7"),
        ("-3", {}, "-3"),
        ("speech", {}, None),  # without a map no window has a name
        ("speach", {1: "speech"}, None),
        (True, {1: "speech"}, None),  # not a code, though an int
        (1.0, {1: "speech"}, None),
    ],
)
def test_a_condition_key_is_the_label_its_windows_carry(key, labels, expected):
    from mne_rt.rt_stream import _condition_label

    assert _condition_label(key, labels) == expected
