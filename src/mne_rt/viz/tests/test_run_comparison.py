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
