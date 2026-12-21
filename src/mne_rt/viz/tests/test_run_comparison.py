"""RunComparison: several saved runs on one time axis."""

import json

import numpy as np
import pytest

from mne_rt.viz.tests._helpers import _session

pytestmark = pytest.mark.usefixtures("_destroy_widgets")


def _run(rewarded, thresholds=True, mods=("sensor_power",), n=20):
    """A run of ``n`` windows, rest then task in turn, rewarded where given."""
    p = _session(n=n)
    p["meta"]["modalities"] = list(mods)
    p["windows"]["paused"] = [0] * n
    for m in mods:
        p["data"][m] = list(np.arange(n, dtype=float))
        p["data"][f"reward_{m}"] = [float(k in rewarded) for k in range(n)]
        if thresholds:
            p["data"][f"threshold_{m}"] = [0.5] * n
    return p


def _files(tmp_path, *payloads):
    out = []
    for k, p in enumerate(payloads):
        f = tmp_path / f"sub-01_ses-01_task-neurofeedback_run-{k + 1:02d}_beh.json"
        f.write_text(json.dumps(p))
        out.append(f)
    return out


def test_reward_rates_per_run_and_condition(qt_app, tmp_path):
    from mne_rt.viz import RunComparison

    first = _run(rewarded=set(range(0, 20, 2)))  # every other window
    second = _run(rewarded=set(range(20)))
    w = RunComparison(_files(tmp_path, first, second))
    assert w.labels == ["run 1", "run 2"]
    conds = first["windows"]["condition"]
    rates = w.reward_rates()
    expected_rest = np.mean([k % 2 == 0 for k in range(20) if conds[k] == "rest"])
    assert rates["run 1"]["all windows"] == pytest.approx(0.5)
    assert rates["run 1"]["rest"] == pytest.approx(expected_rest)
    assert rates["run 2"] == {"all windows": 1.0, "rest": 1.0, "task": 1.0}


def test_unjudged_windows_do_not_count(qt_app):
    """Windows with no judged threshold were not evaluated: they are not misses."""
    from mne_rt.viz import RunComparison

    judged_half = _run(rewarded=set(range(10)))
    judged_half["data"]["threshold_sensor_power"] = [0.5] * 10 + [None] * 10
    old_file = _run(rewarded=set(range(10)), thresholds=False)  # before 1.4
    old_file["windows"]["paused"] = [0] * 10 + [1] * 10
    w = RunComparison([judged_half, old_file])
    rates = w.reward_rates()
    assert rates["#1"]["all windows"] == pytest.approx(1.0)
    assert rates["#2"]["all windows"] == pytest.approx(1.0)


def test_the_cursor_runs_through_every_run(qt_app, tmp_path):
    from mne_rt.viz import RunComparison

    w = RunComparison(_files(tmp_path, _run({4}), _run(set())))
    w.seek(3.0)
    assert all(c.value() == pytest.approx(3.0) for c in w._cursors)
    assert len(w._cursors) == 4  # each run's row and its conditions
    text = w.statusBar().currentMessage()
    assert "run 1: 4 rewarded" in text and "run 2: 4" in text
    w.seek(1e6)
    assert w.time == pytest.approx(w._t_max)


def test_runs_share_one_scale(qt_app):
    from mne_rt.viz import RunComparison

    low, high = _run(set()), _run(set())
    high["data"]["sensor_power"] = [100.0 + v for v in high["data"]["sensor_power"]]
    w = RunComparison([low, high])
    ranges = [w._rows[k].viewRange()[1] for k in (1, 3)]  # the feature rows
    assert ranges[0] == pytest.approx(ranges[1])
    assert ranges[0][0] < 0 and ranges[0][1] > 119


def test_a_modality_not_in_every_run(qt_app):
    from mne_rt.viz import RunComparison

    both = _run(set(), mods=("sensor_power", "band_ratio"))
    one = _run(set(), mods=("sensor_power",))
    w = RunComparison([one, both])
    assert w.modality == "sensor_power"  # the shared one first
    w.set_modality("band_ratio")
    assert np.isnan(w.reward_rates()["#1"]["all windows"])
    with pytest.raises(ValueError, match="No run has"):
        w.set_modality("phase")


def test_a_double_click_opens_the_run_at_the_cursor(qt_app, tmp_path):
    from mne_rt.viz import RunComparison, SessionReplay

    w = RunComparison(_files(tmp_path, _run(set()), _run(set())))
    w.seek(4.0)
    replay = w.open_run(1)
    assert isinstance(replay, SessionReplay) and replay.time == pytest.approx(4.0)
    replay.close()
    given = RunComparison([_run(set()), _run(set())])
    with pytest.raises(ValueError, match="given as a dict"):
        given.open_run(0)


@pytest.mark.parametrize(
    "fnames, kw, match",
    [
        ([{}], {}, "at least two"),
        ([None, None], {"labels": ["a"]}, "1 labels for 2"),
        ([None, None], {"modality": "phase"}, "No run has"),
    ],
)
def test_refuses_what_it_cannot_compare(qt_app, fnames, kw, match):
    from mne_rt.viz import RunComparison

    fnames = [_run(set()) if f is None else f for f in fnames]
    with pytest.raises(ValueError, match=match):
        RunComparison(fnames, **kw)


def test_a_run_that_cannot_be_read_is_named(qt_app, tmp_path):
    from mne_rt.viz import RunComparison

    bad = _run(set())
    bad["windows"]["onset"] = []
    files = _files(tmp_path, _run(set()), bad)
    with pytest.raises(ValueError, match="run-02_beh.json: The session has no window times"):
        RunComparison(files)


def test_two_sessions_first_runs_keep_their_own_rates(qt_app, tmp_path):
    from mne_rt.viz import RunComparison

    files = []
    for ses, rewarded in (("01", set()), ("02", set(range(20)))):
        folder = tmp_path / f"ses-{ses}"
        folder.mkdir()
        f = folder / f"sub-01_ses-{ses}_task-neurofeedback_run-01_beh.json"
        f.write_text(json.dumps(_run(rewarded)))
        files.append(f)
    w = RunComparison(files)
    assert w.labels == [
        "sub-01_ses-01_task-neurofeedback_run-01",
        "sub-01_ses-02_task-neurofeedback_run-01",
    ]
    rates = w.reward_rates()
    assert [rates[label]["all windows"] for label in w.labels] == [0.0, 1.0]
    assert RunComparison([files[0], files[0]]).labels[0].endswith("(1)")
    with pytest.raises(ValueError, match="its own label"):
        RunComparison(files, labels=["a", "a"])


def test_an_older_file_with_a_short_flag_column(qt_app):
    """No thresholds saved, so the judged windows come from the flags."""
    from mne_rt.viz import RunComparison

    old = _run(set(range(20)), thresholds=False)
    old["windows"]["paused"] = [0] * 19  # the last window not flagged
    rates = RunComparison([old, _run(set())]).reward_rates()
    assert rates["#1"]["all windows"] == 1.0


def test_a_run_that_has_ended_reads_nothing(qt_app):
    from mne_rt.viz import RunComparison

    w = RunComparison([_run(set(), n=40), _run(set(), n=10)])
    w.seek(15.0)  # the second ended at 5.5 s
    assert "#2: —" in w.statusBar().currentMessage()


@pytest.mark.parametrize("one", ["run-01_beh.json", {"meta": {}}])
def test_one_run_is_refused_clearly(qt_app, one):
    from mne_rt.viz import RunComparison

    with pytest.raises(ValueError, match="at least two"):
        RunComparison(one)


def test_a_run_that_cannot_be_opened_says_so(qt_app, tmp_path, monkeypatch):
    from qtpy.QtCore import Qt

    from mne_rt.viz import run_comparison

    w = run_comparison.RunComparison(_files(tmp_path, _run(set()), _run(set())))

    def broken(*a, **k):
        raise OSError("truncated raw")

    monkeypatch.setattr(run_comparison, "SessionReplay", broken)

    class _Click:
        def button(self):
            return Qt.MouseButton.LeftButton

        def double(self):
            return True

        def scenePos(self):
            return w._rows[1].getViewBox().sceneBoundingRect().center()

    w.resize(900, 600)
    w.show()
    qt_app.processEvents()
    w._clicked(_Click())
    assert "Could not open run 1: truncated raw" in w.statusBar().currentMessage()


def _blocked(values, n=40, block=4, ref=None, paused=()):
    """``n`` windows in blocks of ``block``, rest then task; ``values(k, cond)``."""
    p = _run(rewarded=(), n=n)
    cond = [("rest", "task")[(k // block) % 2] for k in range(n)]
    p["windows"]["condition"] = cond
    p["windows"]["paused"] = [int(k in paused) for k in range(n)]
    p["data"]["sensor_power"] = [float(values(k, c)) for k, c in enumerate(cond)]
    if ref is not None:
        p["meta"]["baseline_reference"] = ref
    return p


def test_blocks_are_runs_of_one_condition():
    from mne_rt.viz.run_comparison import _blocks

    assert _blocks(["a", "a", None, "b", "b", "a"]) == [("a", 0, 2), ("b", 3, 5), ("a", 5, 6)]


def test_block_average_aligns_each_block_to_its_start(qt_app):
    from mne_rt.viz import RunComparison

    # Each window: its place in the block, plus 10 in task; a paused one is left out.
    p = _blocked(lambda k, c: k % 4 + 10 * (c == "task"), paused=(1,))
    w = RunComparison([p, _blocked(lambda k, c: 0.0)])
    t, mean, sd, n = w.block_average(0, "task")
    np.testing.assert_allclose(t, [1.0, 1.5, 2.0, 2.5])  # window ends from the block's start
    np.testing.assert_allclose(mean, [10, 11, 12, 13])
    np.testing.assert_allclose(sd, 0.0, atol=1e-12)
    assert n.tolist() == [5, 5, 5, 5]
    assert w.block_average("#1", "rest")[3].tolist() == [5, 4, 5, 5]  # window 1 paused
    assert w.block_average(0, "nothing")[0].size == 0


def test_the_regulation_effect_compares_task_with_rest(qt_app):
    from mne_rt.viz import RunComparison

    rng = np.random.default_rng(0)
    noise = rng.normal(size=40)
    runs = [_blocked(lambda k, c, g=g: g * (c == "task") + noise[k]) for g in (0.0, 1.0, 3.0)]
    w = RunComparison(runs)
    assert (w.task, w.rest) == ("task", "rest")
    eff = w.effects()
    d = [eff[label]["d"] for label in w.labels]
    assert d[0] < d[1] < d[2] and d[2] > 2
    assert eff["#1"]["n_task"] == eff["#1"]["n_rest"] == 20
    w.set_conditions("rest", "task")  # the other way round
    assert w.effects()["#3"]["d"] == pytest.approx(-d[2])
    assert w._task_box.currentText() == "rest"
    w.set_conditions("task", None)
    assert np.isnan(w.effects()["#1"]["d"])


def test_the_learning_curve_leaves_transfer_runs_out_of_its_slope(qt_app):
    from mne_rt.viz import RunComparison

    rng = np.random.default_rng(1)
    noise = rng.normal(size=40)
    runs = [_blocked(lambda k, c, g=g: g * (c == "task") + noise[k]) for g in (0.5, 1.0, 1.5, 9.0)]
    w = RunComparison(runs, transfer=[3])
    y, slope = w.learning_curve()
    assert w.transfer == ["#4"]
    assert np.all(np.diff(y[:3]) > 0) and y[3] > y[2]
    assert slope == pytest.approx(np.polyfit([0, 1, 2], y[:3], 1)[0])
    assert w.learning_curve("reward")[0].shape == (4,)
    assert w.learning_curve("task")[0] == pytest.approx([0.5, 1.0, 1.5, 9.0], abs=0.5)
    assert RunComparison(runs, transfer=["#2", "#4"]).transfer == ["#2", "#4"]


def test_values_from_each_runs_baseline(qt_app):
    from mne_rt.viz import RunComparison

    ref = {"sensor_power": {"mean": 10.0, "sd": 2.0, "n_windows": 60}}
    day1 = _blocked(lambda k, c: 10.0 + 2.0 * (c == "task"), ref=ref)
    day2 = _blocked(lambda k, c: 20.0 + 4.0 * (c == "task"))  # saved before 1.4
    w = RunComparison([day1, day2], reference="baseline")
    eff = w.effects()
    assert eff["#1"]["task"] == pytest.approx(1.0) and eff["#1"]["rest"] == pytest.approx(0.0)
    assert np.isnan(eff["#2"]["task"])
    assert w.baseline_notes() == {"#1": "", "#2": "saved before MNE-RT 1.4"}
    w.set_reference("recorded")
    assert w.effects()["#2"]["task"] == pytest.approx(24.0)
    assert w._ref_box.currentIndex() == 0
    none = _blocked(lambda k, c: 1.0, ref=None)
    none["meta"]["baseline_reference"] = None
    none["meta"]["baseline_reference_note"] = "the session's values are z-scores"
    assert "z-scores" in RunComparison([none, day1]).baseline_notes()["#1"]


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"transfer": ["run 9"]}, "No run 'run 9'"),
        ({"transfer": [5]}, "No run 5"),
        ({"reference": "z"}, "reference must be"),
        ({"task": "nap"}, "condition 'nap'"),
    ],
)
def test_refuses_what_it_cannot_compare_by(qt_app, kw, match):
    from mne_rt.viz import RunComparison

    with pytest.raises(ValueError, match=match):
        RunComparison([_blocked(lambda k, c: 0.0), _blocked(lambda k, c: 1.0)], **kw)


def test_refuses_an_unknown_measure(qt_app):
    from mne_rt.viz import RunComparison

    w = RunComparison([_blocked(lambda k, c: 0.0), _blocked(lambda k, c: 1.0)])
    with pytest.raises(ValueError, match="metric"):
        w.learning_curve("auc")
    with pytest.raises(ValueError, match="reference"):
        w.set_reference("z")


def test_runs_align_on_their_first_block_of_a_condition(qt_app):
    from mne_rt.viz import RunComparison

    early = _blocked(lambda k, c: 0.0)  # task from window 4
    late = _blocked(lambda k, c: 0.0)
    late["windows"]["condition"] = ["rest"] * 10 + late["windows"]["condition"][:-10]
    never = _blocked(lambda k, c: 0.0)
    never["windows"]["condition"] = ["rest"] * 40
    w = RunComparison([early, late, never], align="task")
    offsets = w.offsets()
    assert offsets["#2"] > offsets["#1"] > 0 and offsets["#3"] is None
    for k, label in enumerate(["#1", "#2"]):
        view = w._views[k]
        first = view._conditions.index("task")
        assert view._slot_t0[first] == pytest.approx(0.0)  # its task block starts at 0
    assert w._views[2]._slot_t0[0] == w._runs[2]._slot_t0[0]  # kept at its start
    assert w._t_min < 0  # the rest before each first block, left of 0
    rows = w.table()
    assert rows[1]["start_of_first_task_s"] == pytest.approx(offsets["#2"])
    w.set_align(None)
    assert w.offsets() == {"#1": 0.0, "#2": 0.0, "#3": 0.0}
    assert w._views[1] is w._runs[1]
    with pytest.raises(ValueError, match="condition 'nap'"):
        w.set_align("nap")


def test_the_overlay_draws_every_run_on_one_plot(qt_app):
    from mne_rt.viz import RunComparison

    runs = [_blocked(lambda k, c, v=v: v + (c == "task")) for v in (0.0, 5.0, 10.0)]
    w = RunComparison(runs, layout="overlay", transfer=[2])
    assert len(w._rows) == 1 and len(w._cursors) == 1  # one plot, one cursor
    plot = w._rows[0]
    names = [label.text for _, label in plot.legend.items]
    assert names == ["#1", "#2", "#3 (transfer)"]
    curves = plot.listDataItems()
    styles = [c.opts["pen"].style() for c in curves]
    assert styles[2] != styles[0]  # the transfer run dashed
    # Later runs brighter: their order is what the shades tell.
    lightness = [c.opts["pen"].color().lightness() for c in curves]
    assert lightness == sorted(lightness) and len(set(lightness)) == 3
    # The block average beside it: the task condition's, one curve per run.
    blocks = w._view.getItem(0, 1)
    assert len(blocks.listDataItems()) == 3
    # A double click opens the run whose value is nearest it.
    assert w._nearest_run(10.0, 9.0) == 2 and w._nearest_run(10.0, 0.4) == 0
    w.set_layout("stacked")
    assert len(w._rows) == 6  # each run's row and its conditions
    with pytest.raises(ValueError, match="layout must be"):
        w.set_layout("grid")


def test_the_overlay_names_a_run_it_cannot_draw(qt_app):
    from mne_rt.viz import RunComparison

    other = _run(set(), mods=("band_ratio",))
    w = RunComparison([_run(set()), other], modality="sensor_power", layout="overlay")
    names = [label.text for _, label in w._rows[0].legend.items]
    assert names[1] == "#2: no Sensor Power in this run"


def _save(root, name, payload):
    beh = root / "beh"
    beh.mkdir(parents=True, exist_ok=True)
    (beh / name).write_text(json.dumps(payload))
    return beh / name


def _at(start_time):
    p = _run(set())
    p["meta"]["start_time"] = start_time
    return p


def test_a_subjects_runs_in_the_order_they_were_recorded(qt_app, tmp_path):
    from mne_rt.viz import RunComparison

    sub = tmp_path / "sub-01"
    # By the saved start times: "post" was recorded after "pre", whatever their names.
    _save(sub / "ses-post", "sub-01_ses-post_task-nf_run-01_beh.json", _at("2026-02-01T10:00"))
    _save(sub / "ses-pre", "sub-01_ses-pre_task-nf_run-02_beh.json", _at("2026-01-01T11:00"))
    _save(sub / "ses-pre", "sub-01_ses-pre_task-nf_run-01_beh.json", _at("2026-01-01T10:00"))
    w = RunComparison.from_subject(sub)
    assert w.labels == ["ses-pre run 1", "ses-pre run 2", "ses-post run 1"]
    # Without start times: by session and run, numbers in numerical order.
    old = tmp_path / "old" / "sub-02"
    for ses in ("10", "2"):
        _save(old / f"ses-{ses}", f"sub-02_ses-{ses}_task-nf_run-01_beh.json", _run(set()))
    assert RunComparison.from_subject(old).labels == ["ses-2 run 1", "ses-10 run 1"]


def test_one_sessions_runs_are_labelled_by_run(qt_app, tmp_path):
    from mne_rt.viz import RunComparison

    ses = tmp_path / "sub-01" / "ses-01"
    files = [
        _save(ses, f"sub-01_ses-01_task-nf_run-0{k}_beh.json", _at(f"2026-01-01T1{k}:00"))
        for k in (1, 2, 3)
    ]
    # A BIDS export's column sidecar and a derivative copy are not runs.
    _save(ses, "sub-01_ses-01_task-nf_run-04_beh.json", {"onset": {"Description": "s"}})
    _save(tmp_path / "sub-01" / "derivatives", "sub-01_ses-01_task-nf_run-05_beh.json", _run(set()))
    w = RunComparison.from_subject(tmp_path / "sub-01", transfer=["run 3"])
    assert w.labels == ["run 1", "run 2", "run 3"] and w.transfer == ["run 3"]
    # A transfer run given by its file, as the CLI passes it.
    w = RunComparison.from_subject(tmp_path / "sub-01", transfer=[str(files[1])])
    assert w.transfer == ["run 2"]


@pytest.mark.parametrize(
    "layout, kw, match",
    [
        ("two subjects", {}, r"several subjects, \['01', '02'\]"),
        ("two tasks", {}, r"several tasks, \['nf', 'rest'\]"),
        ("two tasks", {"bids_task": "rest"}, "found 1"),
        ("a file", {}, "not a folder"),
    ],
)
def test_a_subject_folder_it_cannot_compare(qt_app, tmp_path, layout, kw, match):
    from mne_rt.viz import RunComparison

    root = tmp_path / "bids"
    for name in ("sub-01_task-nf_run-01", "sub-01_task-nf_run-02"):
        f = _save(root / "sub-01", f"{name}_beh.json", _run(set()))
    if layout == "two subjects":
        _save(root / "sub-02", "sub-02_task-nf_run-01_beh.json", _run(set()))
    elif layout == "two tasks":
        _save(root / "sub-01", "sub-01_task-rest_run-01_beh.json", _run(set()))
    with pytest.raises(ValueError, match=match):
        RunComparison.from_subject(f if layout == "a file" else root, **kw)
    if layout == "two tasks":
        assert len(RunComparison.from_subject(root, bids_task="nf").labels) == 2


def test_aligned_a_run_opens_at_its_own_time(qt_app, tmp_path):
    from mne_rt.viz import RunComparison

    fnames = _files(tmp_path, _blocked(lambda k, c: 0.0), _blocked(lambda k, c: 0.0))
    w = RunComparison(fnames, align="task")
    w.seek(1.0)
    replay = w.open_run(0)
    assert replay.time == pytest.approx(1.0 + w.offsets()["run 1"])
    replay.close()


def test_the_overlays_block_average_follows_the_task(qt_app):
    from mne_rt.viz import RunComparison

    w = RunComparison([_blocked(lambda k, c: 0.0), _blocked(lambda k, c: 1.0)], layout="overlay")
    assert "task" in w._view.getItem(0, 1).titleLabel.text
    w.set_conditions("rest", None)
    assert "rest" in w._view.getItem(0, 1).titleLabel.text


def test_the_figure_and_its_table_are_saved(qt_app, tmp_path):
    import csv

    from mne_rt.viz import RunComparison

    no_task = _blocked(lambda k, c: 1.0)
    no_task["windows"]["condition"] = ["rest"] * 40
    w = RunComparison([_blocked(lambda k, c: float(c == "task") + 0.1 * (k % 3)), no_task])
    rows = w.table()
    assert [r["run"] for r in rows] == ["#1", "#2"]
    assert rows[0]["task"] == "task" and rows[0]["rest"] == "rest"
    assert np.isnan(rows[1]["task_mean"])  # no task windows
    fname = w.save_table(tmp_path / "runs.csv")
    with open(fname, newline="") as fh:
        saved = list(csv.DictReader(fh))
    assert saved[0]["cohen_d"] != "" and saved[1]["task_mean"] == ""  # empty, not "nan"
    assert float(saved[0]["task_mean"]) == pytest.approx(rows[0]["task_mean"])
    tsv = w.save_table(tmp_path / "runs.tsv")
    assert tsv.read_text().splitlines()[0].startswith("run\ttransfer\t")
    with pytest.raises(ValueError, match=r"\.csv or \.tsv"):
        w.save_table(tmp_path / "runs.xlsx")
    w.resize(900, 600)
    png = w.save_figure(tmp_path / "runs.png")
    assert png.stat().st_size > 1000
