"""Saving a session (JSON, BIDS TSV, raw) and the HTML report."""

from __future__ import annotations

import json
import pathlib
import time
from types import SimpleNamespace

import numpy as np
import pytest

from mne_rt.tests._helpers import _make_array_data, _make_baseline_raw, _make_rt_stream

pytestmark = pytest.mark.usefixtures("fast_clock")


def test_save_with_no_data_returns_empty_dict(tmp_path):
    nf = _make_rt_stream(tmp_path)
    saved = nf.save()
    assert saved == {}
    assert (nf.subject_dir / "beh").is_dir()


def test_save_writes_nf_data_json(tmp_path):
    nf = _make_rt_stream(tmp_path)
    nf.nf_data = {"sensor_power": [0.1, 0.2, 0.3]}
    nf._sfreq = 256.0
    nf.winsize = 1.0
    nf.duration = 3.0

    saved = nf.save()

    assert "nf_data" in saved
    with open(saved["nf_data"]) as fh:
        payload = json.load(fh)
    assert payload["data"]["sensor_power"] == [0.1, 0.2, 0.3]
    assert payload["meta"]["subject_id"] == "sub01"
    assert payload["meta"]["modalities"] == ["sensor_power"]


def test_save_rejects_an_unsupported_format_before_writing(tmp_path):
    """``format`` was accepted and ignored, so ``"csv"`` silently wrote JSON."""
    nf = _make_rt_stream(tmp_path)
    nf.nf_data = {"sensor_power": [0.1, 0.2, 0.3]}
    with pytest.raises(ValueError, match="format"):
        nf.save(format="csv")
    assert not list(tmp_path.rglob("*_beh.json"))


def test_save_writes_bids_tsv_when_requested(tmp_path):
    nf = _make_rt_stream(tmp_path)
    nf.nf_data = {"sensor_power": [0.1, 0.2]}
    nf._sfreq = 256.0
    nf.winsize = 1.0
    nf.duration = 2.0

    saved = nf.save(bids_tsv=True)

    assert "nf_tsv" in saved
    lines = saved["nf_tsv"].read_text().splitlines()
    assert lines[0] == "sensor_power"
    assert len(lines) == 3  # header + 2 rows


def test_load_nf_data_round_trip(tmp_path):
    from mne_rt import RTStream

    payload = {"meta": {"subject_id": "sub01"}, "data": {"sensor_power": [1.0, 2.0]}}
    fname = tmp_path / "beh.json"
    with open(fname, "w") as fh:
        json.dump(payload, fh)

    loaded = RTStream.load_nf_data(fname)
    assert loaded == payload


def _report_ready(nf, **kwargs):
    """Give an RTStream the attributes record_main would have left behind."""
    nf.raw_baseline = _make_baseline_raw()
    nf.modality = "sensor_power"
    nf.nf_data = {"sensor_power": [0.1, 0.2, 0.3, 0.4]}
    nf.winsize = 1.0
    nf._sfreq = 256.0
    nf.n_total_windows = 4
    for key, value in kwargs.items():
        setattr(nf, key, value)
    return nf


def test_create_report_happy_path(tmp_path):
    nf = _report_ready(_make_rt_stream(tmp_path))

    report_path = nf.create_report(include_psd=True, include_nf_signal=True)

    assert report_path.exists()
    assert report_path.suffix == ".html"
    html = report_path.read_text(encoding="utf-8")
    assert "Session summary" in html
    assert "sub-sub01" in html
    assert "Session timeline" in html


def test_create_report_psd_survives_extra_channel_types(tmp_path):
    # compute_psd drops ECG/EMG/misc, so counting channel types on the raw
    # over-counts and the spectrum plot refuses the axes list. An ordinary EEG
    # cap with one ECG lead is enough to hit it.
    import mne

    rng = np.random.default_rng(0)
    info = mne.create_info(
        ch_names=[f"EEG{i:03d}" for i in range(8)] + ["ECG"],
        sfreq=256.0,
        ch_types=["eeg"] * 8 + ["ecg"],
    )
    raw = mne.io.RawArray(rng.standard_normal((9, 512)) * 1e-6, info, verbose=False)
    nf = _report_ready(_make_rt_stream(tmp_path))
    nf.raw_baseline = raw

    assert nf.create_report(include_psd=True).exists()


def test_create_report_without_a_baseline_raises_the_documented_error(tmp_path):
    # Previously an AttributeError from deep inside, despite the docstring and
    # the changelog both promising a RuntimeError here.
    nf = _make_rt_stream(tmp_path)

    with pytest.raises(RuntimeError, match="record_baseline"):
        nf.create_report()


def test_create_report_uses_real_window_onsets(tmp_path):
    from mne_lsl.lsl import local_clock

    t0 = local_clock()
    nf = _report_ready(
        _make_rt_stream(tmp_path),
        window_onsets=[t0, t0 + 0.5, t0 + 1.0, t0 + 1.5],
        window_durations=[1.0] * 4,
    )

    times, measured = nf._report_times(4)

    assert measured
    assert times[0] == 0.0
    assert times[-1] == pytest.approx(1.5)


def test_create_report_falls_back_to_the_nominal_grid_and_says_so(tmp_path):
    nf = _report_ready(_make_rt_stream(tmp_path))  # no window_onsets at all

    times, measured = nf._report_times(4)
    html = nf.create_report().read_text(encoding="utf-8")

    assert not measured
    assert times[1] == pytest.approx(0.5)  # winsize / 2
    assert "nominal" in html.lower()


def _gated(nf, conditions, gate=("speech",)):
    """Set the gating attributes exactly as record_main would.

    `n_gated_windows` counts the windows gated *out* (feedback withheld), and
    `window_gated` is 1 for those same windows -- deriving both from one list of
    conditions is what keeps a test from asserting against a state the loop
    cannot produce.
    """
    from mne_lsl.lsl import local_clock

    t0 = local_clock()
    out = [0 if c in gate else 1 for c in conditions]
    nf.gate_conditions = list(gate)
    nf.window_conditions = list(conditions)
    nf.window_gated = out
    nf.window_marker_counts = [1] * len(conditions)
    nf.n_gated_windows = sum(out)
    nf.n_total_windows = len(conditions)
    nf.window_onsets = [t0 + 0.5 * i for i in range(len(conditions))]
    nf.window_durations = [1.0] * len(conditions)
    nf.marker_id = {"rest": 1, "speech": 2}
    nf.markers = [(t0 + 0.5 * i, 2 if c in gate else 1) for i, c in enumerate(conditions)]
    nf.nf_data = {"sensor_power": [0.1] * len(conditions)}
    return nf


def test_create_report_reports_gating(tmp_path):
    nf = _gated(_report_ready(_make_rt_stream(tmp_path)), ["rest", "speech", "speech", "rest"])

    html = nf.create_report().read_text(encoding="utf-8")

    assert "Gating" in html
    assert "speech" in html
    assert "Session timeline" in html
    # Two of four were in the gate, so two received feedback and two did not.
    assert nf.n_gated_windows == 2
    assert "2 of 4" in html
    assert "No feedback was delivered" not in html

    # The data dictionary is built from the same windows table save() writes;
    # without it, the six columns a reader most needs explained were missing.
    for column in ("onset", "duration", "condition", "n_markers", "gated"):
        assert column in html
    assert "Feedback withheld" in html


def test_create_report_shouts_when_the_gate_never_opened(tmp_path):
    # The failure this whole section exists for: features are computed and saved,
    # the plot updates, and the subject simply never receives anything.
    nf = _gated(_report_ready(_make_rt_stream(tmp_path)), ["rest"] * 4)

    html = nf.create_report().read_text(encoding="utf-8")

    # n_gated_windows counts the *withheld* windows, so "all withheld" is the
    # alarm and "none withheld" is the benign case -- not the other way round.
    assert nf.n_gated_windows == 4
    assert "No feedback was delivered" in html


def test_the_report_escapes_names_from_the_session(tmp_path):
    """Condition names are the user's: in the HTML they are text, not markup."""
    nf = _gated(_report_ready(_make_rt_stream(tmp_path)), ["<i>rest</i>"] * 4, gate=("<b>go",))

    html = nf.create_report().read_text(encoding="utf-8")

    assert "No feedback was delivered" in html  # the note that names the gate
    assert "&lt;b&gt;go" in html and "<b>go" not in html
    assert "&lt;i&gt;rest&lt;/i&gt;" in html and "<i>rest</i>" not in html


def test_create_report_does_not_alarm_when_every_window_was_in_gate(tmp_path):
    nf = _gated(_report_ready(_make_rt_stream(tmp_path)), ["speech"] * 4)

    html = nf.create_report().read_text(encoding="utf-8")

    assert nf.n_gated_windows == 0
    assert "No feedback was delivered" not in html
    assert "gating never suppressed feedback" in html


def test_session_windows_is_shared_with_save(tmp_path):
    nf = _gated(_report_ready(_make_rt_stream(tmp_path)), ["rest", "speech", "speech", "rest"])

    windows = nf._session_windows()
    saved = json.loads(nf.save()["nf_data"].read_text())["windows"]

    assert windows["condition"] == saved["condition"]
    assert windows["gated"] == saved["gated"]
    assert windows["onset"][0] == 0.0


def test_report_times_keeps_measured_onsets_despite_one_unknown(tmp_path):
    # A window the stream had not timestamped yet is routine at session start;
    # discarding every real onset because of it made the caption claim none were
    # recorded and sent the reader after a clock-sync problem that is not there.
    from mne_lsl.lsl import local_clock

    t0 = local_clock()
    nf = _report_ready(
        _make_rt_stream(tmp_path),
        window_onsets=[float("nan"), t0, t0 + 0.5, t0 + 1.0],
        window_durations=[1.0] * 4,
    )

    times, measured = nf._report_times(4)

    assert measured
    assert np.isnan(times[0])
    assert times[1] == 0.0
    assert times[-1] == pytest.approx(1.0)


def test_create_report_omits_marker_and_source_sections_when_absent(tmp_path):
    nf = _report_ready(_make_rt_stream(tmp_path))

    html = nf.create_report().read_text(encoding="utf-8")

    assert "Gating" not in html
    assert "Source-space configuration" not in html


def test_create_report_renders_instanced_names_and_the_combined_trace(tmp_path):
    from mne_rt._naming import parse_modality

    nf = _make_rt_stream(tmp_path)
    _report_ready(nf)
    nf._mod_specs = [parse_modality("sensor_power@alpha"), parse_modality("sensor_power@theta")]
    nf.nf_data = {
        "sensor_power@alpha": [1.0, 2.0, 3.0],
        "sensor_power@theta": [3.0, 2.0, 1.0],
        "reward": [0.5, 0.5, 0.5],
    }
    nf._combined_name = "reward"

    html = nf.create_report().read_text(encoding="utf-8")

    assert "sensor_power@alpha" in html
    assert "sensor_power@theta" in html
    # _label_for already appends the instance label; adding it again rendered
    # "Power (alpha)\n(alpha)" on the y-axis.
    from mne_rt.viz._labels import _label_for

    assert _label_for("sensor_power@alpha").count("alpha") == 1
    # The combined trace is the signal the subject actually saw; it is not in
    # _mod_specs, so it has to be added back explicitly.
    assert "reward" in html


def test_create_report_names_the_source_configuration(tmp_path):
    from mne_rt._naming import parse_modality

    nf = _make_rt_stream(tmp_path, source_space="volume", source_atlas="aparc+aseg")
    _report_ready(nf)
    nf._mod_specs = [parse_modality("source_connectivity@bw")]
    nf.nf_data = {"source_connectivity@bw": [0.1, 0.2, 0.3]}
    nf.mod_params_dict = {
        "source_connectivity@bw": {
            "atlas": "aparc+aseg",
            "inverse_method": "LCMV",
            "frange": [8.0, 13.0],
            "rois": [
                {"Broca": ["ctx-lh-parsopercularis"]},
                {"Wernicke": ["ctx-lh-superiortemporal"]},
            ],
            "pairs": [["Broca", "Wernicke"]],
        }
    }

    html = nf.create_report().read_text(encoding="utf-8")

    assert "Source-space configuration" in html
    assert "Broca" in html
    assert "LCMV" in html


def test_create_report_flags_a_run_that_cannot_keep_up(tmp_path):
    nf = _report_ready(
        _make_rt_stream(tmp_path),
        method_delays={"sensor_power": [0.9] * 10},  # 900 ms against a 500 ms hop
    )

    html = nf.create_report().read_text(encoding="utf-8")

    assert "cannot keep up" in html


def test_create_report_does_not_cry_wolf_over_the_hop(tmp_path):
    # Four modalities at 140 ms each: the per-window total is 560 ms only if all
    # four peak on the same window. Summing each one's own p95 assumes exactly
    # that, and raises the alarm on a run that never approached the hop.
    rng = np.random.default_rng(0)
    delays = {f"m{i}": list(rng.normal(0.10, 0.02, 200).clip(0.02, 0.14)) for i in range(4)}
    nf = _report_ready(_make_rt_stream(tmp_path), method_delays=delays)

    html = nf.create_report().read_text(encoding="utf-8")

    assert "cannot keep up" not in html


def test_create_report_writes_one_file_per_run(tmp_path):
    nf = _report_ready(_make_rt_stream(tmp_path))

    first = nf.create_report(run=1)
    second = nf.create_report(run=2)

    assert first != second
    assert "run-01" in first.name and "run-02" in second.name
    assert first.exists() and second.exists()


def test_create_report_refuses_a_run_it_does_not_hold(tmp_path):
    # run_blocks rebinds nf_data on every block, so the stream only ever holds
    # the last one; naming an earlier run would file those traces under the
    # wrong block.
    nf = _report_ready(_make_rt_stream(tmp_path))
    nf._session_stem = "sub-sub01_ses-01_task-neurofeedback_run-03"

    with pytest.raises(ValueError, match="does not match"):
        nf.create_report(run=1)


def test_create_report_reuses_the_stem_record_main_built(tmp_path):
    nf = _report_ready(_make_rt_stream(tmp_path))
    nf._session_stem = "sub-sub01_ses-01_task-neurofeedback_run-03"

    assert "run-03" in nf.create_report().name


def test_session_meta_is_shared_with_save(tmp_path):
    # The report renders the same dict save() serialises, so they cannot drift.
    nf = _report_ready(_make_rt_stream(tmp_path), gate_conditions=["speech"], n_gated_windows=2)

    meta = nf._session_meta()
    saved = json.loads(nf.save()["nf_data"].read_text())["meta"]

    assert meta["gate_conditions"] == saved["gate_conditions"] == ["speech"]
    assert meta["n_gated_windows"] == saved["n_gated_windows"] == 2
    assert meta["modalities"] == saved["modalities"]


def _timed_session(tmp_path, array_info, **kwargs):
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info, duration=30.0)
    nf.connect_to_array(data, array_info, n_repeat=np.inf)
    try:
        nf.record_main(
            duration=4.0,
            winsize=1.0,
            modality="sensor_power",
            **kwargs,
            viewers=[],
        )
    finally:
        nf.save(bids_tsv=True)
    return nf


@pytest.mark.real_time
def test_window_onsets_are_recorded_per_window(tmp_path, array_info):
    nf = _timed_session(tmp_path, array_info)
    onsets = nf.window_onsets
    assert len(onsets) == len(nf.nf_data["sensor_power"]) > 2
    assert all(b > a for a, b in zip(onsets, onsets[1:]))  # strictly increasing
    assert all(d == pytest.approx(1.0, rel=1e-3) for d in nf.window_durations)
    # The mean gap, not each one: an onset is the newest sample's timestamp, so a
    # delivery the runner delays (macOS CI) shortens one gap and lengthens the
    # next. A band, not equality: the hop re-reads the clock after each compute.
    gaps = np.diff(onsets)
    assert 0.4 <= gaps.mean() <= 0.9


def test_window_timing_round_trips_through_save(tmp_path, array_info):
    """The window timing, in the JSON and in the BIDS TSV, which leads with
    onset and duration; the JSON describes the TSV's columns (BIDS wants a
    sidecar, and its filename is taken by the session payload)."""
    nf = _timed_session(tmp_path, array_info)
    beh = next(pathlib.Path(nf.subject_dir).rglob("*_beh.json"))
    payload = json.loads(beh.read_text())

    w = payload["windows"]
    n = len(nf.nf_data["sensor_power"])
    assert len(w["onset"]) == len(w["duration"]) == len(w["onset_lsl"]) == n
    assert w["onset"][0] == 0.0  # session-relative
    assert w["onset_lsl"][0] == pytest.approx(payload["meta"]["t0_lsl"])
    assert payload["meta"]["clock"] == "lsl_stream_clock"

    # The data block must stay modality-only: meta["modalities"], the TSV
    # columns and TransferProtocol all derive from its keys.
    assert set(payload["data"]) == {"sensor_power"}
    assert payload["meta"]["modalities"] == ["sensor_power"]

    cols = payload["columns"]
    assert cols["onset"]["Units"] == "s"
    assert cols["duration"]["Units"] == "s"
    assert "sensor_power" in cols

    tsv = next(pathlib.Path(nf.subject_dir).rglob("*_beh.tsv"))
    lines = tsv.read_text().splitlines()
    header = lines[0].split("\t")
    assert header[:2] == ["onset", "duration"]  # BIDS ordering
    assert len(lines) - 1 == n
    # Sub-millisecond resolution: %.6g would round a ~1e3 s onset to 10 ms.
    assert len(lines[2].split("\t")[0].split(".")[1]) >= 3


def test_non_integral_winsize_still_produces_windows(tmp_path, array_info):
    """`winsize * sfreq` need not be a whole number.

    The window was sized with int() but fetched with ceil(), so the two
    disagreed by one sample and the length check discarded every window —
    a silently empty session.
    """
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info, duration=20.0)
    nf.connect_to_array(data, array_info, n_repeat=np.inf)
    try:
        nf.record_main(
            duration=3.0,
            winsize=1.501,  # 1.501 * 256 = 384.256
            modality="sensor_power",
            viewers=[],
        )
    finally:
        nf.save()
    assert len(nf.nf_data["sensor_power"]) > 0
    assert nf.n_short_windows == 0


def test_short_window_count_is_saved_even_with_no_windows(tmp_path, array_info):
    """The diagnostic must survive the case it exists for: an empty session."""
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info, duration=20.0)
    nf.connect_to_array(data, array_info, n_repeat=np.inf)
    # winsize beyond the buffer: get_data can never return a whole window.
    try:
        nf.record_main(
            duration=2.0,
            winsize=float(nf.bufsize) + 5.0,
            modality="sensor_power",
            viewers=[],
        )
    finally:
        nf.save()
    assert nf.nf_data["sensor_power"] == []
    payload = json.loads(next(pathlib.Path(nf.subject_dir).rglob("*_beh.json")).read_text())
    assert payload["meta"]["n_short_windows"] > 0


def test_the_timeline_puts_markers_window_states_features_and_snr_on_one_axis(tmp_path):
    import matplotlib.pyplot as plt

    nf = _gated(_report_ready(_make_rt_stream(tmp_path)), ["rest", "speech", "speech", "rest"])
    nf.window_rejected = [0, 0, 1, 0]
    nf.window_artifact = [1, 0, 0, 0]
    nf.reward_data = {"sensor_power": [0, 1, 1, 0]}
    nf.snr_data = [3.0, 4.0, 5.0, 4.0]

    fig, measured = nf._report_timeline_figure(["sensor_power"])
    axes = fig.axes
    try:
        assert measured
        assert len(axes) == 4  # markers, window states, the feature, SNR
        ticks = [[t.get_text() for t in ax.get_yticklabels()] for ax in axes[:2]]
        assert ticks[0] == ["rest (1)", "speech (2)"]
        assert ticks[1] == [
            "withheld by the gate",
            "rejected (bad window)",
            "over the artifact limit",
        ]
        assert axes[-1].get_ylabel() == "SNR (dB)"
        assert len({ax.get_xlim() for ax in axes}) == 1  # one time axis
    finally:
        plt.close(fig)

    fig, _ = nf._report_timeline_figure(["sensor_power"], markers=False, quality=False)
    try:
        assert len(fig.axes) == 2  # window states and the feature
    finally:
        plt.close(fig)


def test_the_timeline_stays_on_the_session_and_without_the_features(tmp_path):
    import matplotlib.pyplot as plt

    nf = _gated(_report_ready(_make_rt_stream(tmp_path)), ["rest", "speech", "speech", "rest"])
    nf.markers = [(nf.window_onsets[0] - 120.0, 1)] + nf.markers  # sent during setup
    fig, _ = nf._report_timeline_figure(["sensor_power"])
    try:
        assert fig.axes[0].get_xlim()[0] > -5.0
    finally:
        plt.close(fig)
    html = nf.create_report(include_nf_signal=False).read_text(encoding="utf-8")
    assert "Session timeline" in html


def test_the_saved_raw_is_the_recording_once_not_the_overlapping_windows(tmp_path):
    """Windows overlap by half: kept whole, each sample was saved twice."""
    import mne

    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    ramp = np.arange(1, int(30 * 256.0) + 1, dtype=float)
    data = np.tile(ramp * 1e-9, (4, 1))  # each sample's index from 1, on every channel
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(data, info, n_repeat=np.inf)
    try:
        nf.record_main(duration=4.0, winsize=1.0, modality="sensor_power", viewers=[])
    finally:
        saved = nf.save(raw_data=True)
    raw = mne.io.read_raw_fif(saved["raw"], verbose=False)
    samples = np.round(raw.get_data()[0] * 1e9)
    skipped = np.zeros(samples.size, bool)
    for a in raw.annotations:
        start = int(round(a["onset"] * 256.0))
        skipped[start : start + int(round(a["duration"] * 256.0))] = True
    # One sample after the other, but where the session did not read (marked).
    steps = np.diff(samples)[~(skipped[1:] | skipped[:-1])]
    assert np.all(steps == 1)
    # The stream's samples, none of the unfilled buffer's zeros.
    assert np.all(samples[~skipped] >= 1)
    # From its first sample to the last window's end, on the stream's clock.
    meta = json.loads(saved["nf_data"].read_text())["meta"]
    last_end = nf.window_onsets[-1] + 1.0 - 1 / 256.0
    assert raw.times[-1] == pytest.approx(last_end - meta["raw_t0_lsl"], abs=1.5 / 256.0)
    assert meta["raw_t1_lsl"] == pytest.approx(last_end, abs=1.5 / 256.0)


def test_samples_the_session_did_not_read_are_marked_in_the_saved_raw(tmp_path, monkeypatch):

    import mne

    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    ramp = np.arange(int(60 * 256.0), dtype=float)
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(np.tile(ramp * 1e-9, (4, 1)), info, n_repeat=np.inf)
    from mne_rt.modalities import SensorPower

    original, calls = SensorPower.__call__, [0]

    def _slow_once(self, *a, **k):
        calls[0] += 1
        if calls[0] == 3:
            # Held until the stream has run 3 s past it, longer than a window:
            # a sleep can pass with the stream starved of time too.
            t = nf.stream._last_sample_timestamp
            deadline = time.monotonic() + 10.0
            while nf.stream._last_sample_timestamp < t + 3.0 and time.monotonic() < deadline:
                time.sleep(0.005)
        return original(self, *a, **k)

    monkeypatch.setattr(SensorPower, "__call__", _slow_once)
    try:
        # Long enough that windows follow the gap however late it comes.
        nf.record_main(duration=20.0, winsize=1.0, modality="sensor_power", viewers=[])
    finally:
        saved = nf.save(raw_data=True)
    raw = mne.io.read_raw_fif(saved["raw"], verbose=False)
    (skip,) = raw.annotations
    assert skip["description"] == "BAD_ACQ_SKIP" and skip["duration"] > 0.5
    samples = np.round(raw.get_data()[0] * 1e9)
    after = int(round((skip["onset"] + skip["duration"]) * 256.0))
    # The samples after the gap are where they were in the stream.
    assert samples[after] - samples[int(round(skip["onset"] * 256.0)) - 1] == pytest.approx(
        after - int(round(skip["onset"] * 256.0)) + 1, abs=1
    )


def test_a_saved_session_replays_with_its_raw_in_step(tmp_path):
    pytest.importorskip("qtpy")
    import mne
    from qtpy.QtWidgets import QApplication

    from mne_rt.viz import SessionReplay
    from mne_rt.viz.tests._helpers import tear_down_widgets

    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(info, 30.0), info, n_repeat=np.inf)
    try:
        nf.record_main(duration=4.0, winsize=1.0, modality="sensor_power", viewers=[])
    finally:
        saved = nf.save(raw_data=True)
    app = QApplication.instance() or QApplication([])
    try:
        w = SessionReplay(saved["nf_data"])  # finds the raw beside it
        assert w._raw is not None
        n = len(nf.window_onsets)
        assert w.window_at(w._t_max)["index"] == n - 1
        # The raw's last sample is the last window's.
        last = w._raw_offset + (w._raw_data.shape[1] - 1) / 256.0
        assert last == pytest.approx(w._win_t1[-1] - 1 / 256.0, abs=1.5 / 256.0)
        w.close()
    finally:
        tear_down_widgets(app)


@pytest.mark.parametrize(
    "true_rate, stall, back, n_zeros",
    [
        (256.05, 0.0, False, 0),  # an amplifier a little fast: no gap from drift
        (256.0, 90.0, False, 90 * 256),  # a long stall: filled, later samples in place
        (256.0, 0.0, True, 0),  # a clock that goes back: nothing to fill
        (256.0, 3600.0, False, 0),  # a jump longer than the session: the clock's
    ],
)
def test_the_saved_raw_fills_real_gaps_only(tmp_path, true_rate, stall, back, n_zeros):
    nf = _make_rt_stream(tmp_path)
    nf._sfreq = 256.0
    nf.duration = 300.0
    chunks, starts, ends, t = [], [], [], 100.0
    for k in range(40):
        if k == 20:
            t += stall - (1.0 if back else 0.0)
        chunks.append(np.full((2, 128), float(k)))
        starts.append(t)
        ends.append(t + 127 / true_rate)
        t += 128 / true_rate
    nf._raw_chunks, nf._raw_starts, nf._raw_ends = chunks, starts, ends
    data, t0, skips = nf._continuous_raw()
    assert t0 == 100.0
    assert data.shape[1] == 40 * 128 + n_zeros
    assert sum(round(d * 256) for _, d in skips) == n_zeros
    if n_zeros:
        ((onset, _),) = skips
        assert onset == 20 * 128 / 256.0
        assert data[0, 20 * 128 + n_zeros] == 20  # the piece after the stall


@pytest.mark.real_time
def test_a_clock_that_goes_back_loses_no_raw(tmp_path):
    """A sender that restarts stamps from an earlier time: nothing is new by time.

    On the real clock: at 10x, a 0.2 s stall of a busy runner is a whole window,
    and samples no window held are lost whatever the session counts.
    """
    import logging

    import mne

    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    ramp = np.arange(int(60 * 256.0), dtype=float)
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(np.tile(ramp * 1e-9, (4, 1)), info, n_repeat=np.inf)
    read, calls = nf._read_window, [0]

    def _back_after_five(*a, **k):
        from mne_rt import rt_stream

        calls[0] += 1
        if calls[0] == 6:
            rt_stream._sleep(0.2)  # read late, as on a busy machine: more than a hop is new
        win, ts = read(*a, **k)
        if calls[0] == 5:
            rt_stream._sleep(0.4)  # a stall after a read: the clock alone would miss it
        return win, (ts - 5.0 if calls[0] > 5 else ts)

    nf._read_window = _back_after_five
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    logging.getLogger("mne_rt").addHandler(handler)  # it does not propagate
    try:
        # 2 s windows: the late read, a hop and two stalls, still fits in one.
        nf.record_main(duration=8.0, winsize=2.0, modality="sensor_power", viewers=[])
    finally:
        logging.getLogger("mne_rt").removeHandler(handler)
        saved = nf.save(raw_data=True)
    assert sum("went back" in r.getMessage() for r in records) == 1
    samples = np.round(mne.io.read_raw_fif(saved["raw"], verbose=False).get_data()[0] * 1e9)
    # In order and once, but at the jump: the stream's times cannot tell how far
    # it got, its count of new samples can, but for those arriving during a read
    # (a step of 1 - k is k samples kept twice).
    steps = np.diff(samples)
    assert np.sum(steps != 1) <= 1
    assert -32 < steps.min() and steps.max() < 64


def test_each_window_is_saved_with_the_threshold_it_was_judged_against(tmp_path):
    """A staircase moves after comparing: the level read after evaluate() is the next."""
    import mne

    from mne_rt.protocols import UpDownStaircaseProtocol

    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(info, 30.0), info, n_repeat=np.inf)
    first = None
    try:
        nf.record_main(duration=6.0, winsize=1.0, modality="sensor_power", viewers=[])
        first = float(np.median(nf.nf_data["sensor_power"]))
    finally:
        nf.save()
    proto = UpDownStaircaseProtocol(first, n_up=1, n_down=1, step_size=0.2 * first)
    nf = _make_rt_stream(tmp_path, session="02", montage="easycap-M1")
    nf.connect_to_array(_make_array_data(info, 30.0), info, n_repeat=np.inf)
    try:
        nf.record_main(
            duration=6.0, winsize=1.0, modality="sensor_power", viewers=[], protocol=proto
        )
    finally:
        saved = nf.save(bids_tsv=True)
    values = np.array(nf.nf_data["sensor_power"])
    thr = np.array(nf.threshold_data["sensor_power"])
    rewarded = np.array(nf.reward_data["sensor_power"]) > 0
    assert len(thr) == len(values) and np.isfinite(thr).all()
    assert np.ptp(thr) > 0  # it moved
    assert np.array_equal(rewarded, values > thr)
    payload = json.loads(saved["nf_data"].read_text())
    assert payload["data"]["threshold_sensor_power"] == pytest.approx(thr.tolist())
    assert "threshold_sensor_power" in payload["columns"]
    header = saved["nf_tsv"].read_text().splitlines()[0].split("\t")
    assert "threshold_sensor_power" in header


def test_a_rewarded_window_is_saved_as_rewarded_whatever_its_magnitude(tmp_path):
    """ThresholdProtocol's first window has no spread yet: rewarded, magnitude 0."""
    import mne

    from mne_rt._runs import load_session
    from mne_rt.protocols import ThresholdProtocol

    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(info, 30.0), info, n_repeat=np.inf)
    try:
        nf.record_main(
            duration=6.0,
            winsize=1.0,
            modality="sensor_power",
            viewers=[],
            protocol=ThresholdProtocol(threshold=-1.0),  # every window crosses it
        )
    finally:
        saved = nf.save(bids_tsv=True)
    magnitude = nf.reward_data["sensor_power"]
    assert magnitude[0] == 0.0 and len(magnitude) > 3
    assert nf.rewarded_data["sensor_power"] == [True] * len(magnitude)
    payload = json.loads(saved["nf_data"].read_text())
    assert payload["data"]["rewarded_sensor_power"] == [1] * len(magnitude)
    assert payload["columns"]["rewarded_sensor_power"]["Levels"] == {
        "0": "not rewarded",
        "1": "rewarded",
    }
    rows = [r.split("\t") for r in saved["nf_tsv"].read_text().splitlines()]
    col = rows[0].index("rewarded_sensor_power")
    assert {r[col] for r in rows[1:]} == {"1"}
    ns = SimpleNamespace()
    load_session(ns, payload)
    assert ns._rewarded["sensor_power"].all()
    # A file saved before 1.4 has the magnitudes only.
    del payload["data"]["rewarded_sensor_power"]
    load_session(ns, payload)
    assert not ns._rewarded["sensor_power"][0] and ns._rewarded["sensor_power"][1:].all()
    # reward_data replaced by hand: its magnitudes, not the session's flags.
    nf.reward_data = {"sensor_power": [0.0, 1.0, 1.0, 0.0]}
    payload = json.loads(nf.save()["nf_data"].read_text())
    assert "rewarded_sensor_power" not in payload["data"]


class _NoLevel:
    """Rewards every window it judges, with no threshold to save (as LinearTrend)."""

    def evaluate(self, value):
        return True, 1.0


def test_windows_a_protocol_did_not_judge_are_saved_as_such(tmp_path):
    """With no threshold saved, the judged windows came from the values, so the
    warm-up's windows counted as misses and the reward rate read low."""
    import mne

    from mne_rt._runs import judged, load_session, reward_rates

    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(info, 30.0), info, n_repeat=np.inf)
    try:
        nf.record_main(
            duration=8.0,
            winsize=1.0,
            modality="sensor_power",
            normalize={"warmup": 3},  # its first windows are not judged
            viewers=[],
            protocol=_NoLevel(),
        )
    finally:
        saved = nf.save(bids_tsv=True)
    n = len(nf.nf_data["sensor_power"])
    w = nf.rewarded_data["sensor_power"].index(True)  # the warm-up's windows
    assert n > w + 2 and w > 0
    assert nf.rewarded_data["sensor_power"] == [False] * w + [True] * (n - w)
    payload = json.loads(saved["nf_data"].read_text())
    assert payload["data"]["rewarded_sensor_power"] == [None] * w + [1] * (n - w)
    rows = [r.split("\t") for r in saved["nf_tsv"].read_text().splitlines()]
    col = rows[0].index("rewarded_sensor_power")
    assert [r[col] for r in rows[1:]] == ["n/a"] * w + ["1"] * (n - w)
    ns = SimpleNamespace()
    load_session(ns, payload)
    assert judged(ns, "sensor_power").tolist() == [False] * w + [True] * (n - w)
    assert reward_rates(ns, "sensor_power", [])["all windows"] == 1.0
    assert payload["meta"]["rewarded_unjudged"] == ["sensor_power"]
    # The report counts the same windows.
    import matplotlib.pyplot as plt

    fig, _ = nf._report_timeline_figure(["sensor_power"], markers=False, quality=False)
    labels = [t.get_text() for ax in fig.axes if ax.get_legend() for t in ax.get_legend().texts]
    plt.close(fig)
    assert f"rewarded ({n - w}/{n - w})" in labels
    # Verdicts set by hand, of the same length: theirs, not masked by the session's.
    nf.rewarded_data = {"sensor_power": [True] * n}
    payload = json.loads(nf.save()["nf_data"].read_text())
    assert payload["data"]["rewarded_sensor_power"] == [1] * n
    assert "rewarded_unjudged" not in payload["meta"]


@pytest.mark.parametrize(
    ("verdicts", "n", "expected"),
    [
        ([{"a": True}, {}, {"a": False}, {"b": True}], 5, {"a": [1, 0], "b": [1]}),
        ([{"a": True}, {"a": False}, {"a": True}], 2, {"a": [0, 1]}),  # the last n
        ([{}, {}], 3, {"a": [], "b": []}),  # judged by none yet
        ([{"a": True}] + [{}] * 5, 3, {"a": []}),  # beyond the walk's span
    ],
)
def test_the_operator_panel_rate_is_over_judged_windows(verdicts, n, expected):
    from mne_rt.rt_stream import _recent_verdicts

    mods = ["a", "b"] if "b" in expected else ["a"]
    assert _recent_verdicts(verdicts, mods, n, span=5) == expected


def test_a_saved_session_says_how_its_baseline_compares_and_replays_with_it(tmp_path):
    pytest.importorskip("qtpy")
    import mne
    from qtpy.QtWidgets import QApplication

    from mne_rt.viz import SessionReplay
    from mne_rt.viz.tests._helpers import tear_down_widgets

    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    nf = _make_rt_stream(tmp_path, montage="easycap-M1", bandpass_freq=(1.0, 40.0), notch_freq=50.0)
    nf.connect_to_array(_make_array_data(info, 30.0), info, n_repeat=np.inf)
    try:
        nf.record_baseline(baseline_duration=3)  # before the stream's filters
        nf.record_main(duration=3.0, winsize=1.0, modality="sensor_power", viewers=[])
    finally:
        saved = nf.save(raw_data=True)
    meta = json.loads(saved["nf_data"].read_text())["meta"]
    assert meta["bandpass_hz"] == [1.0, 40.0] and meta["notch_hz"] == [50.0]
    assert meta["baseline_filtered"] is False
    app = QApplication.instance() or QApplication([])
    try:
        w = SessionReplay(saved["nf_data"])
        assert w._baseline is not None and w._baseline.shape[0] == len(w._raw.ch_names)
        w.close()
        nf.connect_to_array(_make_array_data(info, 30.0), info, n_repeat=np.inf)
        try:
            nf.record_baseline(baseline_duration=3)  # overwrites the file
        finally:
            nf._disconnect()
        w = SessionReplay(saved["nf_data"])
        assert w._baseline is None  # not the one the session ran with
        w.close()
    finally:
        tear_down_widgets(app)


@pytest.mark.parametrize("lsl, outputs", [(False, []), (True, ["lsl"])])
def test_the_session_file_says_where_the_values_went(tmp_path, array_info, lsl, outputs):
    """A replay tells a display's values from values nothing received."""
    import uuid

    from mne_rt.lsl_output import LSLSender

    name = f"test-{uuid.uuid4().hex[:8]}"
    outs = [LSLSender(stream_name=name, source_id=name, n_channels=1)] if lsl else None
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info, duration=30.0), array_info, n_repeat=np.inf)
    nf.record_main(duration=2.0, winsize=1.0, modality="sensor_power", viewers=[], outputs=outs)
    saved = json.loads(nf.save()["nf_data"].read_text())["meta"]
    assert saved["feedback_outputs"] == outputs


@pytest.mark.parametrize(
    "baseline, kw, note",
    [
        (True, {}, None),
        (False, {}, "no baseline was recorded"),
        (True, {"normalize": True}, "z-scores"),
    ],
)
def test_each_feature_on_the_baseline_is_saved_as_the_runs_reference(
    tmp_path, fast_clock, baseline, kw, note
):
    """RunComparison shows a run as its change from this reference."""
    import mne

    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(info, 30.0), info, n_repeat=np.inf)
    if baseline:
        nf.record_baseline(baseline_duration=4.0, winsize=1.0)
    try:
        nf.record_main(duration=4.0, winsize=1.0, modality="sensor_power", viewers=[], **kw)
    finally:
        saved = nf.save()
    meta = json.loads(saved["nf_data"].read_text())["meta"]
    if note is not None:
        assert meta["baseline_reference"] is None and note in meta["baseline_reference_note"]
        return
    ref = meta["baseline_reference"]["sensor_power"]
    assert meta["baseline_reference_note"] is None
    assert 2 <= ref["n_windows"] <= 7 and ref["mean"] > 0 and ref["sd"] > 0


def test_the_baseline_reference_is_computed_after_the_session(tmp_path, fast_clock, monkeypatch):
    """It neither delays the session's first window nor stops a session it cannot read."""
    import mne

    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(info, 30.0), info, n_repeat=np.inf)
    nf.record_baseline(baseline_duration=4.0, winsize=1.0)
    from mne_rt.modalities import SensorPower

    calls, real = [], SensorPower.__call__
    monkeypatch.setattr(
        SensorPower, "__call__", lambda self, w: (calls.append(1), real(self, w))[1]
    )

    def unreadable():
        raise ValueError("Cz is not in the baseline")

    monkeypatch.setattr(nf, "_filtered_baseline", unreadable)
    try:
        nf.record_main(duration=3.0, winsize=1.0, modality="sensor_power", viewers=[])
    finally:
        saved = nf.save()
    assert len(calls) == len(nf.nf_data["sensor_power"])  # the session's windows only
    meta = json.loads(saved["nf_data"].read_text())["meta"]
    assert meta["baseline_reference"] is None
    assert "Cz is not in the baseline" in meta["baseline_reference_note"]


def _as_modality(nf, fn, **kwargs):
    """``fn`` as the session runs a built-in modality, prepared with ``kwargs``."""
    from mne_rt._modality import _MixinModality

    nf._feature = fn
    modality = _MixinModality(nf, "feature")
    modality._kwargs = kwargs
    return modality


def test_a_slow_feature_gets_a_bounded_reference(tmp_path, monkeypatch):
    from mne_rt import rt_stream

    nf = _make_rt_stream(tmp_path)
    nf.raw_baseline = _make_baseline_raw(n_channels=2, duration=40.0)
    nf.artifact_correction = None
    nf.window_size_s = 256
    nf._filtered_baseline = lambda: nf.raw_baseline.get_data()
    monkeypatch.setattr(rt_stream, "_BASELINE_REF_SECONDS", 0.05)
    # A clock of its own: each window takes 0.02 s, however busy the machine.
    clock = [0.0]
    monkeypatch.setattr(rt_stream, "time", SimpleNamespace(perf_counter=lambda: clock[0]))

    def slow(data):
        clock[0] += 0.02
        return float(np.var(data)), 0.0

    ref, _ = nf._baseline_reference(["f"], [_as_modality(nf, slow)], 1.0, normalized=False)
    assert ref["f"]["n_windows"] == 3  # past 0.05 s after the third, of the 60 it could use


def test_the_baseline_reference_leaves_a_features_state_alone(tmp_path):
    """individual_peak_power's running estimate is the session's own, untouched."""
    nf = _make_rt_stream(tmp_path)
    nf.raw_baseline = _make_baseline_raw(n_channels=2, duration=4.0)
    nf.artifact_correction = None
    nf.window_size_s = 256
    nf._filtered_baseline = lambda: nf.raw_baseline.get_data()
    cell = [10.0]

    def feature(data, *, _state):
        _state[0] += 1.0
        return float(np.var(data)), 0.0

    modality = _as_modality(nf, feature, _state=cell)
    ref, why = nf._baseline_reference(["f"], [modality], 1.0, normalized=False)
    assert cell == [10.0]
    # Windows of 1 s every 0.5 s, as the session's.
    data = nf.raw_baseline.get_data()
    var = [np.var(data[:, s : s + 256]) for s in range(0, data.shape[1] - 255, 128)]
    assert why is None and ref["f"]["n_windows"] == len(var) == 7
    assert ref["f"]["mean"] == pytest.approx(np.mean(var))
    assert ref["f"]["sd"] == pytest.approx(np.std(var, ddof=1))


def _saved_run(nf, run, start, rewarded=True, d=1.0):
    """A neurofeedback run saved under the subject, rest then task in 4-window blocks."""
    n = 32
    cond = [("rest", "task")[(k // 4) % 2] for k in range(n)]
    rng = np.random.default_rng(run)
    values = [float(c == "task") * d + 0.3 * rng.standard_normal() for c in cond]
    data = {"sensor_power": values}
    if rewarded:
        data["reward_sensor_power"] = [float(k % 3 == 0) for k in range(n)]
        data["threshold_sensor_power"] = [0.5] * n
    payload = {
        "meta": {"modalities": ["sensor_power"], **({"start_time": start} if start else {})},
        "data": data,
        "windows": {"onset": [0.5 * k for k in range(n)], "duration": [1.0] * n, "condition": cond},
    }
    beh = nf.subject_dir / "beh"
    beh.mkdir(parents=True, exist_ok=True)
    f = beh / f"sub-sub01_ses-01_task-neurofeedback_run-{run:02d}_beh.json"
    f.write_text(json.dumps(payload))
    return f


def test_the_report_compares_the_runs_so_far(tmp_path):
    import datetime as dt

    nf = _report_ready(_make_rt_stream(tmp_path))
    _saved_run(nf, 1, "2026-01-01T10:00:00+00:00", d=0.2)
    _saved_run(nf, 2, "2026-01-01T10:10:00+00:00", rewarded=False)  # no feedback
    _saved_run(nf, 3, "2026-01-01T10:20:00+00:00", d=2.0)
    _saved_run(nf, 4, "2026-01-01T10:30:00+00:00")  # after this one: not so far
    nf._session_stem = "sub-sub01_ses-01_task-neurofeedback_run-03"
    html = nf.create_report().read_text(encoding="utf-8")
    assert "Runs so far" in html and "Task − rest (d)" in html
    assert "run 2 (no feedback)" in html and "run 3 ← this run" in html
    assert "run 4" not in html
    assert "left out of the slope" in html  # run 2 has no feedback

    # Not saved yet: the runs recorded before it, none marked as this one.
    nf._session_stem = "sub-sub01_ses-01_task-neurofeedback_run-05"
    nf._session_start_time = dt.datetime(2026, 1, 1, 10, 25, tzinfo=dt.timezone.utc)
    html = nf.create_report().read_text(encoding="utf-8")
    assert "run 3" in html and "run 4" not in html and "this run" not in html
    assert "Runs so far" not in nf.create_report(include_runs=False).read_text(encoding="utf-8")


def test_the_runs_so_far_by_time_not_by_count(tmp_path):
    import datetime as dt

    nf = _report_ready(_make_rt_stream(tmp_path))
    _saved_run(nf, 1, None)  # saved before 1.4: no start time
    _saved_run(nf, 2, None)
    _saved_run(nf, 3, "2026-01-01T10:30:00+00:00")
    _saved_run(nf, 4, "2026-01-01T10:40:00+00:00")
    _saved_run(nf, 6, "2026-01-01T11:00:00+00:00")  # after this one
    nf._session_stem = "sub-sub01_ses-01_task-neurofeedback_run-05"
    nf._session_start_time = dt.datetime(2026, 1, 1, 10, 50, tzinfo=dt.timezone.utc)
    html = nf.create_report().read_text(encoding="utf-8")
    assert all(f">run {k}<" in html for k in (1, 2, 3, 4)) and "run 6" not in html


def test_an_earlier_recording_under_the_same_name_is_not_this_run(tmp_path):
    import datetime as dt

    nf = _report_ready(_make_rt_stream(tmp_path))
    first = _saved_run(nf, 1, "2026-01-01T10:00:00+00:00")
    first.rename(first.with_name("sub-sub01_ses-01_task-neurofeedback_beh.json"))  # no run=
    _saved_run(nf, 2, "2026-01-01T10:10:00+00:00")
    # A second recording without run=, its report made before it is saved.
    nf._session_stem = "sub-sub01_ses-01_task-neurofeedback"
    nf._session_start_time = dt.datetime(2026, 1, 1, 10, 20, tzinfo=dt.timezone.utc)
    html = nf.create_report().read_text(encoding="utf-8")
    assert "Runs so far" in html and "this run" not in html and ">run 2<" in html


def test_one_run_is_not_compared(tmp_path):
    nf = _report_ready(_make_rt_stream(tmp_path))
    _saved_run(nf, 1, "2026-01-01T10:00:00+00:00")
    nf._session_stem = "sub-sub01_ses-01_task-neurofeedback_run-01"
    assert "Runs so far" not in nf.create_report().read_text(encoding="utf-8")
