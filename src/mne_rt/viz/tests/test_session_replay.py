"""SessionReplay: scrubbing through a saved session."""

from __future__ import annotations

import json

import mne
import numpy as np
import pytest

from mne_rt._montage import make_standard_montage

pytestmark = pytest.mark.usefixtures("_destroy_widgets")
SFREQ = 100.0
T0 = 1000.0  # the stream's clock at the first window's onset


def _session(n=20, hop=0.5, winsize=1.0, raw_t0=T0, markers=True):
    """A saved session's payload: windows every ``hop`` s from ``T0``."""
    onset = [k * hop for k in range(n)]
    payload = {
        "meta": {
            "modalities": ["sensor_power"],
            "winsize_s": winsize,
            "t0_lsl": T0,
            "raw_t0_lsl": raw_t0,
        },
        "data": {
            "sensor_power": [float(k) for k in range(n)],
            "reward_sensor_power": [k % 4 == 0 for k in range(n)],
        },
        "windows": {
            "onset": onset,
            "duration": [winsize] * n,
            "condition": ["rest"] * (n // 2) + ["task"] * (n - n // 2),
            "paused": [int(k == 5) for k in range(n)],
        },
    }
    if markers:
        payload["markers"] = {"onset_lsl": [T0 + 2.0, T0 + 6.0], "code": [1, 2]}
        payload["operator"] = {
            "onset_lsl": [T0 + 3.0, T0 + 4.0],
            "kind": ["mark", "pause"],
            "text": ["blink", ""],
        }
    return payload


def _raw(seconds, start_sample=0):
    """Two channels whose value is their sample's time from the raw's start."""
    t = (start_sample + np.arange(int(seconds * SFREQ))) / SFREQ
    info = mne.create_info(["C3", "C4"], SFREQ, "eeg")
    return mne.io.RawArray(np.vstack([t, -t]) * 1e-6, info, verbose=False)


def test_the_window_under_the_cursor_is_the_last_that_ended(qt_app):
    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session())
    assert w.time == 0.0 and w.window_at() is None  # no window has ended yet
    w.seek(1.0)
    assert w.window_at()["index"] == 0
    w.seek(3.2)  # windows end at 1.0, 1.5, ... ; 3.0 is window 4's end
    got = w.window_at()
    assert got["index"] == 4
    assert got["values"] == {"sensor_power": 4.0}
    assert got["rewarded"] == {"sensor_power": True}
    assert got["condition"] == "rest" and not got["paused"]
    assert w.window_at(3.5)["paused"]
    assert "Window 5" in w._status.currentMessage()
    w.seek(1e6)  # clipped to the session
    assert w.time == pytest.approx(19 * 0.5 + 1.0)
    w.seek(-5)
    assert w.time == 0.0


def test_step_moves_window_by_window(qt_app):
    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session())
    w.step(1)
    assert w.time == pytest.approx(1.0)
    w.step(1)
    assert w.time == pytest.approx(1.5)
    w.step(3)
    assert w.time == pytest.approx(3.0)
    w.step(-2)
    assert w.time == pytest.approx(2.0)
    for _ in range(40):
        w.step(-1)
    assert w.time == pytest.approx(1.0)  # the first window's end


def test_playing_advances_at_the_chosen_speed_and_stops_at_the_end(qt_app):
    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session(), speed=4.0)
    w.play()
    assert w._playing
    w._tick()
    assert w.time == pytest.approx(0.05 * 4.0)
    w._speed_box.setCurrentIndex(0)  # 0.5x
    w._tick()
    assert w.time == pytest.approx(0.05 * 4.0 + 0.05 * 0.5)
    w.seek(w._t_max - 0.01)
    w._tick()
    assert w.time == pytest.approx(w._t_max) and not w._playing
    w.play()  # from the end: starts over
    assert w.time == 0.0 and w._playing
    w.pause()


def test_the_raw_signal_is_drawn_at_its_session_time(qt_app):
    from mne_rt.viz import SessionReplay

    # The raw starts 0.3 s before the first window (its first window's buffer).
    w = SessionReplay(_session(raw_t0=T0 - 0.3), raw=_raw(10.8))  # to the last window's end
    assert w._raw_offset == pytest.approx(-0.3)
    w.seek(5.0)
    x, y = w._raw_curves[0].getData()
    assert x[0] == pytest.approx(-0.3)  # 10 s back is before the raw's start
    assert x[-1] == pytest.approx(5.0, abs=1 / SFREQ)
    # The value at session time t is the raw's time t + 0.3, in µV.
    assert y[-1] == pytest.approx(5.3, abs=0.02)
    w._span_box.setCurrentIndex(0)  # 5 s
    x, _ = w._raw_curves[0].getData()
    assert x[0] == pytest.approx(0.0, abs=1 / SFREQ)


def test_a_raw_from_a_drifting_amplifier_stays_in_step(qt_app):
    """At 102 Hz on a nominal 100, its sample count says 2 s more than it took."""
    from mne_rt.viz import SessionReplay

    payload = _session(n=200)  # 100.5 s
    true_rate = 102.0
    n = int(100.5 * true_rate)
    payload["meta"]["raw_t1_lsl"] = T0 + (n - 1) / true_rate
    t = np.arange(n) / true_rate  # each sample's real time
    info = mne.create_info(["C3"], SFREQ, "eeg")
    w = SessionReplay(payload, raw=mne.io.RawArray(t[None] * 1e-6, info, verbose=False))
    assert w._raw is not None
    w.seek(80.0)
    x, y = w._raw_curves[0].getData()
    assert x[-1] == pytest.approx(80.0, abs=0.02)
    assert y[-1] == pytest.approx(80.0, abs=0.02)  # the sample taken at 80 s


def test_raw_beside_the_session_file_is_found(qt_app, tmp_path):
    from mne_rt.viz import SessionReplay

    beh = tmp_path / "beh" / "sub-01_ses-01_task-neurofeedback_beh.json"
    beh.parent.mkdir()
    beh.write_text(json.dumps(_session()))
    (tmp_path / "eeg").mkdir()
    _raw(10.5).save(tmp_path / "eeg" / "sub-01_ses-01_task-neurofeedback_eeg.fif")
    w = SessionReplay(beh)
    assert w._raw is not None and w._raw.ch_names == ["C3", "C4"]
    assert "sub-01_ses-01_task-neurofeedback" in w.windowTitle()


@pytest.mark.parametrize(
    "raw_t0, seconds, match",
    [
        (None, 10.5, "before mne-rt 1.4"),  # its windows end to end: cannot be placed
        (T0, 60.0, "not the file the session saved"),  # another recording
    ],
)
def test_a_raw_that_cannot_be_placed_is_not_shown(qt_app, caplog, raw_t0, seconds, match):
    import logging

    from mne_rt.viz import SessionReplay

    payload = _session()
    payload["meta"]["raw_t0_lsl"] = raw_t0
    logging.getLogger("mne_rt").addHandler(caplog.handler)  # it does not propagate
    try:
        w = SessionReplay(payload, raw=_raw(seconds))
    finally:
        logging.getLogger("mne_rt").removeHandler(caplog.handler)
    assert w._raw is None
    assert match in caplog.text


def test_markers_and_operator_events_are_on_the_session_clock(qt_app):
    import pyqtgraph as pg

    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session())
    assert w._marker_t.tolist() == [2.0, 6.0]
    assert w._op_t.tolist() == [3.0, 4.0]
    assert len(w._feature_plots) == 2  # the condition strip, then the feature
    lines = [i for i in w._feature_plots[1].items if isinstance(i, pg.InfiniteLine)]
    # Two markers, the operator's mark (a pause shows as the paused window), the cursor.
    assert sorted(line.value() for line in lines) == [0.0, 2.0, 3.0, 6.0]


@pytest.mark.parametrize(
    "change, match",
    [
        (lambda p: p.pop("windows"), "no window times"),
        (lambda p: p["data"].clear(), "no feature"),
    ],
)
def test_a_session_that_cannot_be_replayed_says_why(qt_app, change, match):
    from mne_rt.viz import SessionReplay

    payload = _session()
    change(payload)
    with pytest.raises(ValueError, match=match):
        SessionReplay(payload)


def test_rejects_an_unknown_span_or_speed(qt_app):
    from mne_rt.viz import SessionReplay

    with pytest.raises(ValueError, match="span"):
        SessionReplay(_session(), span=7)
    with pytest.raises(ValueError, match="speed"):
        SessionReplay(_session(), speed=3)


def test_keys_play_and_step_whatever_was_clicked(qt_app):
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest
    from qtpy.QtWidgets import QWidget

    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session())
    w.show()
    # Nothing in it takes the keys but the note field, when clicked: a slider
    # would take the arrows, a button the space.
    takes = [c for c in w.findChildren(QWidget) if c.focusPolicy() != Qt.FocusPolicy.NoFocus]
    assert takes == [w._note_edit]
    w._play.click()  # a click leaves no focus behind
    assert w._playing
    QTest.keyClick(w, Qt.Key.Key_Space)
    assert not w._playing
    QTest.keyClick(w, Qt.Key.Key_Right)
    assert w.time == pytest.approx(1.0)
    QTest.keyClick(w, Qt.Key.Key_Left)
    assert w.time == pytest.approx(1.0)  # already the first window's end
    w._note_edit.setFocus()
    QTest.keyClicks(w._note_edit, "a b")  # typed, not played
    assert not w._playing
    QTest.keyClick(w._note_edit, Qt.Key.Key_Return)
    assert w.debrief[-1]["text"] == "a b" and not w._note_edit.hasFocus()


def test_plus_and_minus_scale_the_raw(qt_app):
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session(), raw=_raw(10.5))
    QTest.keyClick(w, Qt.Key.Key_Plus)
    QTest.keyClick(w, Qt.Key.Key_Plus)
    QTest.keyClick(w, Qt.Key.Key_Minus)
    assert w._raw_gain == 2.0


class _Click:
    """What a scene click event tells its handler."""

    def __init__(self, pos, double=False):
        self._pos, self._double = pos, double

    def button(self):
        from qtpy.QtCore import Qt

        return Qt.MouseButton.LeftButton

    def double(self):
        return self._double

    def scenePos(self):  # noqa: N802 (Qt's name)
        return self._pos


def test_a_click_jumps_and_the_view_follows_when_zoomed(qt_app):
    from qtpy.QtCore import QPointF

    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session())
    w.resize(1200, 800)
    w.show()
    qt_app.processEvents()
    plot = w._feature_plots[-1]
    vb = plot.getViewBox()
    w._clicked(_Click(vb.mapViewToScene(QPointF(6.0, 5.0))))
    assert w.time == pytest.approx(6.0, abs=0.05)
    # Zoomed in, a cursor that leaves the view turns the page.
    plot.setXRange(2.0, 4.0, padding=0)
    w.seek(5.0)
    x0, x1 = w._feature_plots[0].viewRange()[0]
    assert x0 <= 5.0 <= x1 and x1 - x0 == pytest.approx(2.0, abs=0.01)
    # Every row moves together; a double click shows the whole session.
    assert w._feature_plots[1].viewRange()[0] == pytest.approx([x0, x1])
    w._clicked(_Click(vb.mapViewToScene(QPointF(5.0, 5.0)), double=True))
    x0, x1 = w._feature_plots[0].viewRange()[0]
    assert x0 <= w._t_min and x1 >= w._t_max


def test_raw_channels_are_chosen_and_scaled(qt_app):
    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session(raw_t0=T0 - 0.3), raw=_raw(10.8))
    w.seek(5.0)
    assert w._raw_shown == ["C3", "C4"] and len(w._raw_curves) == 2
    w.set_raw_channels(["C4"])
    assert len(w._raw_curves) == 1 and w._selector.selected == ["C4"]
    _, y = w._raw_curves[0].getData()
    assert y[-1] == pytest.approx(-5.3, abs=0.02)  # C4 is minus the raw's time
    w.scale_raw(2.0)
    _, y = w._raw_curves[0].getData()
    assert y[-1] == pytest.approx(-10.6, abs=0.04)
    assert w._gain_label.text() == "×2"
    with pytest.raises(ValueError, match="at least one"):
        w.set_raw_channels([])


def test_quality_shows_artifacts_rejections_snr_and_bad_channels(qt_app):
    from mne_rt.viz import SessionReplay

    payload = _session()
    n = len(payload["windows"]["onset"])
    payload["windows"]["artifact"] = [int(k in (2, 3)) for k in range(n)]
    payload["windows"]["rejected"] = [int(k == 3) for k in range(n)]
    payload["data"]["snr_db"] = [float(-k) for k in range(n)]
    payload["meta"]["bad_channels_found"] = {"C4": 6}  # window 6 ends at 4.0 s
    w = SessionReplay(payload, raw=_raw(10.5))
    # Condition, quality, the feature, the SNR.
    assert len(w._feature_plots) == 4
    got = w.window_at(2.0)  # window 2 ends at 2.0
    assert got["artifact"] and not got["rejected"] and got["snr"] == -2.0
    w.seek(2.0)
    assert "SNR -2.0 dB" in w._status.currentMessage()
    assert "over the artifact limit" in w._status.currentMessage()
    # C4 turns red from the window that found it bad.
    assert not w._raw_curves[1]._bad
    w.seek(4.5)
    assert w._raw_curves[1]._bad and not w._raw_curves[0]._bad


def test_each_window_is_drawn_with_the_threshold_it_was_judged_against(qt_app):
    from mne_rt.viz import SessionReplay

    payload = _session()
    thr = [None, None] + [0.5 * k for k in range(2, 20)]  # not judged during warmup
    payload["data"]["threshold_sensor_power"] = thr
    w = SessionReplay(payload)
    w.seek(1.0)
    assert np.isnan(w.window_at()["thresholds"]["sensor_power"])
    assert "threshold" not in w._status.currentMessage()
    w.seek(3.2)
    assert w.window_at()["thresholds"] == {"sensor_power": 2.0}
    assert "(threshold 2)" in w._status.currentMessage()
    # Held flat over each window's stretch, so a step from one window to the next.
    import pyqtgraph as pg

    held = [
        item
        for view in w.findChildren(pg.GraphicsLayoutWidget)
        for item in view.scene().items()
        if isinstance(item, pg.PlotDataItem) and len(item.yData) == 40
    ]
    assert len(held) == 1
    x, y = held[0].xData, held[0].yData
    assert y[4] == y[5] == 1.0 and x[5] == pytest.approx(w._win_t1[2])


def test_a_session_saved_before_thresholds_replays_without_them(qt_app):
    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session())
    w.seek(3.2)
    assert w.window_at()["thresholds"] == {}


def test_a_column_shorter_than_the_windows_is_not_drawn_past_its_end(qt_app):
    from mne_rt.viz import SessionReplay

    payload = _session()
    for key in ("sensor_power", "reward_sensor_power"):
        payload["data"][key] = payload["data"][key][:18]
    payload["data"]["threshold_sensor_power"] = [1.0] * 15
    w = SessionReplay(payload)
    w.seek(1e6)
    got = w.window_at()
    assert np.isnan(got["values"]["sensor_power"])
    assert np.isnan(got["thresholds"]["sensor_power"]) and not got["rewarded"]["sensor_power"]


def _scalp_raw(seconds):
    """Four scalp channels, 10 Hz at the back, each sample's time on C3."""
    t = np.arange(int(seconds * SFREQ)) / SFREQ
    info = mne.create_info(["Fz", "C3", "C4", "Oz"], SFREQ, "eeg")
    info.set_montage(make_standard_montage("standard_1020"))
    alpha = np.sin(2 * np.pi * 10 * t)
    data = np.vstack([0.1 * alpha, t, -t, alpha]) * 1e-6
    return mne.io.RawArray(data, info, verbose=False)


def test_analyse_shows_the_window_under_the_cursor_against_the_baseline(qt_app, monkeypatch):
    from mne_rt.viz import PSDPlot, SessionReplay, TopomapPlot

    pushed = {"psd": [], "topo": []}
    monkeypatch.setattr(PSDPlot, "push", lambda self, d: pushed["psd"].append(d))
    monkeypatch.setattr(TopomapPlot, "push", lambda self, d: pushed["topo"].append(d))
    payload = _session()
    payload["meta"]["bandpass_hz"] = [1.0, 40.0]
    base = _scalp_raw(20.0)
    w = SessionReplay(payload, raw=_scalp_raw(10.5), baseline=base)
    assert w._baseline is not None  # filtered: recorded before the session's filters
    assert not np.allclose(w._baseline, base.get_data())
    w.seek(3.2)  # window 4: 2.0 to 3.0 s
    w._analyse.setChecked(True)
    assert w._psd._base is not None and w._topo is not None
    (got,) = pushed["psd"]
    assert got.shape == (4, 100)
    assert got[1, 0] == pytest.approx(2.0e-6) and got[1, -1] == pytest.approx(2.99e-6)
    assert np.array_equal(pushed["topo"][0], got)
    assert "window 5" in w._psd.windowTitle()
    w.seek(3.4)  # the same window: nothing new
    w.seek(5.2)
    w._analysis_timer.timeout.emit()  # the coalescing timer, fired now
    assert len(pushed["psd"]) == 2 and pushed["psd"][1][1, 0] == pytest.approx(4.0e-6)
    w._psd.close()
    qt_app.processEvents()  # dropped once Qt finished closing it
    assert w._psd is None and w._analyse.isChecked()  # the topomap is still open
    w._topo.close()
    qt_app.processEvents()
    assert not w._analyse.isChecked()


def test_the_analysis_follows_while_playing(qt_app, monkeypatch):
    """Played, the cursor moves every 50 ms: a timer restarted each time never fires."""
    from mne_rt.viz import PSDPlot, SessionReplay

    pushed = []
    monkeypatch.setattr(PSDPlot, "push", lambda self, d: pushed.append(d))
    w = SessionReplay(_session(), raw=_scalp_raw(10.5))
    w.seek(1.2)
    w._analyse.setChecked(True)
    starts = []
    timer = w._analysis_timer
    for k in range(10):  # ten ticks, 0.05 s of session time apart
        w.seek(1.25 + 0.3 * k)
        starts.append(timer.isActive())
        if k == 4:
            timer.timeout.emit()
            timer.stop()  # as the single shot does when it fires
    assert len(pushed) == 2 and all(starts)


def test_a_window_outside_the_saved_raw_is_not_shown_as_another(qt_app, monkeypatch):
    from mne_rt.viz import PSDPlot, SessionReplay

    monkeypatch.setattr(PSDPlot, "push", lambda self, d: None)
    w = SessionReplay(_session(), raw=_scalp_raw(10.5))
    w._raw.crop(tmax=9.0)  # as a raw that ended up to a second early would
    w.seek(5.2)
    w._analyse.setChecked(True)
    assert "outside" not in w._psd.windowTitle()
    w.seek(10.5)
    w._analysis_timer.timeout.emit()
    assert "window 20" in w._psd.windowTitle() and "outside the saved raw" in w._psd.windowTitle()


def test_a_window_without_an_onset_leaves_a_gap_in_the_threshold(qt_app):
    import pyqtgraph as pg

    from mne_rt.viz import SessionReplay

    payload = _session()
    payload["windows"]["onset"][10] = None
    payload["data"]["threshold_sensor_power"] = [1.0] * 20
    w = SessionReplay(payload)
    (line,) = [
        item
        for view in w.findChildren(pg.GraphicsLayoutWidget)
        for item in view.scene().items()
        if isinstance(item, pg.PlotDataItem) and len(item.yData) == 40
    ]
    x = line.xData[np.isfinite(line.xData)]
    assert np.all(np.diff(x) >= 0)  # nothing drawn back to the start


def test_a_baseline_recorded_through_the_filters_is_not_filtered_again(qt_app):
    from mne_rt.viz import SessionReplay

    payload = _session()
    payload["meta"].update(bandpass_hz=[1.0, 40.0], notch_hz=[50.0], baseline_filtered=True)
    base = _scalp_raw(20.0)
    w = SessionReplay(payload, raw=_scalp_raw(10.5), baseline=base)
    assert np.array_equal(w._baseline, base.get_data())


def test_closing_the_replay_closes_its_analysis(qt_app):
    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session(), raw=_scalp_raw(10.5))
    w.seek(3.2)
    w._analyse.setChecked(True)
    psd, topo = w._psd, w._topo
    assert psd._base is None  # no baseline: the spectrum alone
    closed = []
    psd.closed.connect(lambda: closed.append("psd"))
    topo.closed.connect(lambda: closed.append("topo"))
    w.close()
    assert sorted(closed) == ["psd", "topo"]


def test_analyse_needs_the_raw_and_a_baseline_must_match_it(qt_app, caplog):
    from mne_rt.viz import SessionReplay

    assert not SessionReplay(_session())._analyse.isEnabled()
    w = SessionReplay(_session(), raw=_scalp_raw(10.5), baseline=_raw(20.0))
    assert w._baseline is None


@pytest.mark.parametrize(
    "file_id, session_id, used",
    [
        ("a1", "a1", True),  # the baseline the session ran with
        ("b2", "a1", False),  # a later baseline overwrote it
        (None, None, False),  # a session on a baseline set by hand
    ],
)
def test_the_baseline_beside_the_session_file_is_its_own(
    qt_app, tmp_path, file_id, session_id, used
):
    from mne_rt.rt_stream import _BASELINE_ID
    from mne_rt.viz import SessionReplay

    payload = _session()
    payload["meta"]["baseline_id"] = session_id
    beh = tmp_path / "beh" / "sub-01_ses-01_task-neurofeedback_beh.json"
    beh.parent.mkdir()
    beh.write_text(json.dumps(payload))
    (tmp_path / "eeg").mkdir()
    _scalp_raw(10.5).save(tmp_path / "eeg" / "sub-01_ses-01_task-neurofeedback_eeg.fif")
    base = _scalp_raw(20.0)
    if file_id:
        base.info["description"] = _BASELINE_ID + file_id
    base.save(tmp_path / "eeg" / "sub-01_ses-01_task-baseline_eeg.fif")
    w = SessionReplay(beh)
    assert (w._baseline is not None) == used
    if used:
        assert w._baseline.shape == (4, 2000)


def _bar(w, m="sensor_power"):
    bar, thr, text = w._sent_bars[m]
    return float(bar.opts["height"][0]), thr, text.toPlainText()


def test_the_display_shows_what_was_sent_and_nothing_when_nothing_was(qt_app):
    from mne_rt.viz import SessionReplay

    payload = _session()
    payload["data"]["threshold_sensor_power"] = [2.5] * 20
    payload["windows"]["gated"] = [int(k == 7) for k in range(20)]
    payload["windows"]["rejected"] = [int(k == 9) for k in range(20)]
    w = SessionReplay(payload)
    w.seek(3.0)  # window 4: sent, rewarded (k % 4 == 0)
    height, thr, text = _bar(w)
    assert height == 4.0 and text == "4"
    assert thr.isVisible() and thr.value() == 2.5
    assert "rewarded" in w._sent_note.text()
    w.seek(3.5)  # window 5: paused
    assert _bar(w)[0] == 0.0 and _bar(w)[2] == "—" and not _bar(w)[1].isVisible()
    assert "Paused" in w._sent_note.text()
    w.seek(4.5)  # window 7: outside the feedback conditions
    assert _bar(w)[2] == "—" and "conditions" in w._sent_note.text()
    w.seek(5.5)  # window 9: rejected
    assert _bar(w)[2] == "—" and "Rejected" in w._sent_note.text()
    w.seek(6.0)  # window 10: sent, not rewarded
    assert _bar(w)[0] == 10.0 and "rewarded" not in w._sent_note.text()


def test_debrief_notes_are_saved_in_the_session_file_apart_from_the_operator(qt_app, tmp_path):
    from mne_rt.viz import SessionReplay

    fname = tmp_path / "sub-01_ses-01_task-nf_run-01_beh.json"
    fname.write_text(json.dumps(_session()))
    w = SessionReplay(fname)
    w.seek(4.0)
    w._note_edit.setText("drowsy here")
    w._add_typed_note()
    w.add_note("", t=2.0)  # a mark
    assert [(d["onset"], d["kind"], d["text"]) for d in w.debrief] == [
        (2.0, "mark", ""),
        (4.0, "note", "drowsy here"),
    ]
    assert w._note_list.count() == 2
    saved = json.loads(fname.read_text())
    assert saved["debrief"]["text"] == ["", "drowsy here"]
    assert saved["operator"]["text"] == ["blink", ""]  # the session's own, untouched
    assert saved["data"] == _session()["data"]
    assert not fname.with_name(fname.name + ".tmp").exists()
    w.close()

    again = SessionReplay(fname)  # read back, and drawn
    assert [d["text"] for d in again.debrief] == ["", "drowsy here"]
    assert len(again._debrief_lines) == 2 * len(again._feature_plots)
    again._note_list.setCurrentRow(0)
    again._remove_selected()
    assert json.loads(fname.read_text())["debrief"]["kind"] == ["note"]
    again._note_list.itemDoubleClicked.emit(again._note_list.item(0))
    assert again.time == pytest.approx(4.0)


def test_debrief_notes_without_a_session_file_stay_in_the_replay(qt_app):
    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session())
    w.add_note("in memory")
    assert w.debrief[0]["text"] == "in memory"
    assert "debrief" not in _session()


def test_a_note_that_cannot_be_saved_stays_in_the_replay(qt_app, tmp_path, monkeypatch):
    import mne_rt.viz.session_replay as replay

    fname = tmp_path / "sub-01_ses-01_task-nf_beh.json"
    fname.write_text(json.dumps(_session()))
    w = replay.SessionReplay(fname)

    def locked(*args):  # a read-only share, a full disk, a file open elsewhere
        raise PermissionError("denied")

    monkeypatch.setattr(replay.os, "replace", locked)
    w.add_note("kept")
    assert w.debrief[0]["text"] == "kept"
    assert w._note_hint.text().startswith("Not saved")
    assert "debrief" not in json.loads(fname.read_text())
    assert list(tmp_path.iterdir()) == [fname]  # no .tmp left behind


def test_two_replays_of_one_session_keep_each_others_notes(qt_app, tmp_path):
    from mne_rt.viz import SessionReplay

    fname = tmp_path / "sub-01_ses-01_task-nf_beh.json"
    fname.write_text(json.dumps(_session()))
    a, b = SessionReplay(fname), SessionReplay(fname)
    a.add_note("drowsy", t=2.0)
    b.add_note("blink", t=3.0)
    assert json.loads(fname.read_text())["debrief"]["text"] == ["drowsy", "blink"]
    assert [d["text"] for d in b.debrief] == ["drowsy", "blink"]


def test_debrief_columns_short_or_missing_are_filled_not_dropped(qt_app, tmp_path):
    from mne_rt.viz import SessionReplay

    payload = _session()
    payload["debrief"] = {"onset": [1.0, None, 2.0], "text": ["a", "b", ""]}  # no kind, no written
    fname = tmp_path / "sub-01_ses-01_task-nf_beh.json"
    fname.write_text(json.dumps(payload))
    w = SessionReplay(fname)
    assert [(d["onset"], d["kind"], d["text"]) for d in w.debrief] == [
        (1.0, "note", "a"),
        (2.0, "mark", ""),
    ]
    w.add_note("c", t=3.0)
    assert json.loads(fname.read_text())["debrief"]["text"] == ["a", "", "c"]


def test_a_note_is_placed_in_the_session(qt_app):
    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session())
    with pytest.raises(ValueError, match="finite"):
        w.add_note("x", t=float("nan"))
    w.add_note("late", t=1e6)
    assert w.debrief[0]["onset"] == pytest.approx(w._t_max)


def test_escape_or_a_click_on_the_plots_gives_the_keys_back(qt_app):
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session())
    w.show()
    w.activateWindow()
    w._note_edit.setFocus()
    QTest.keyClick(w._note_edit, Qt.Key.Key_Escape)
    assert not w._note_edit.hasFocus()


@pytest.mark.parametrize(
    "outputs, title", [(["osc"], "Sent to the display"), ([], "Feedback values")]
)
def test_the_panel_says_whether_a_display_got_the_values(qt_app, outputs, title):
    from qtpy.QtWidgets import QGroupBox

    from mne_rt.viz import SessionReplay

    payload = _session()
    payload["meta"]["feedback_outputs"] = outputs
    w = SessionReplay(payload)
    w.seek(3.0)
    assert title in [g.title() for g in w.findChildren(QGroupBox)]
    assert ("no OSC or LSL output" in w._sent_note.text()) is (not outputs)


@pytest.mark.parametrize("suffix", [".mp4", ".gif"])
def test_a_clip_is_written_on_a_fixed_clock(qt_app, tmp_path, suffix):
    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session())
    w.resize(900, 600)
    w.show()
    w.seek(7.0)
    times = []
    seek = w.seek
    w.seek = lambda t: (times.append(t), seek(t))
    out = w.export(tmp_path / f"clip{suffix}", 1.0, 3.0, speed=2.0, fps=10, width=600)
    w.seek = seek
    # Each frame a 1/fps step of the clip, speed seconds of session a second.
    np.testing.assert_allclose(times[:-1], 1.0 + 0.2 * np.arange(11))
    assert w.time == pytest.approx(7.0)  # and the cursor where it was
    if suffix == ".mp4":
        import imageio_ffmpeg

        gen = imageio_ffmpeg.read_frames(str(out))
        meta = gen.__next__()
        n = sum(1 for _ in gen)
        assert meta["size"][0] == 600 and meta["size"][1] % 2 == 0
        assert meta["fps"] == pytest.approx(10.0)
    else:
        from PIL import Image

        with Image.open(out) as gif:
            n, size, duration = gif.n_frames, gif.size, gif.info["duration"]
        assert size[0] == 600 and duration == 100
    assert n == 11


def test_a_clip_can_be_stopped_and_leaves_no_file(qt_app, tmp_path):
    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session())
    w.seek(5.0)
    out = w.export(tmp_path / "clip.mp4", 0.0, 4.0, fps=10, progress=lambda f: f < 0.3)
    assert out is None and not (tmp_path / "clip.mp4").exists()
    assert w.time == pytest.approx(5.0)


@pytest.mark.parametrize(
    "fname, kw, match",
    [
        ("clip.avi", {}, "mp4 or .gif"),
        ("clip.mp4", {"start": 4.0, "stop": 2.0}, "after start"),
        ("clip.mp4", {"speed": 0.0}, "positive"),
        ("clip.mp4", {"width": -10}, "positive"),
        ("clip.gif", {"fps": 15}, "divide 100"),  # stored as 60 ms: played 11% fast
        ("clip.gif", {"speed": 0.01}, "too long"),  # its frames all held in memory
    ],
)
def test_a_clip_refuses_what_it_cannot_write(qt_app, tmp_path, fname, kw, match):
    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session())
    with pytest.raises(ValueError, match=match):
        w.export(tmp_path / fname, **kw)
    assert not list(tmp_path.iterdir())


def test_a_clip_ends_on_its_stop_despite_rounding(qt_app, tmp_path):
    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session())
    times = []
    seek = w.seek
    w.seek = lambda t: (times.append(t), seek(t))
    w.export(tmp_path / "clip.mp4", 1.0, 1.3, speed=1.0, fps=10)  # 0.3 * 10 = 2.9999...
    assert times[:-1] == pytest.approx([1.0, 1.1, 1.2, 1.3])


def test_a_clip_not_written_says_so_in_the_window(qt_app, tmp_path, monkeypatch):
    from qtpy.QtWidgets import QFileDialog

    from mne_rt.viz import SessionReplay

    w = SessionReplay(_session())
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *a, **k: (str(tmp_path / "clip.avi"), "")
    )
    w._export_dialog()
    assert w.statusBar().currentMessage().startswith("Clip not written")
