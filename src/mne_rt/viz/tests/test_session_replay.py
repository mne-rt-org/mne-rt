"""SessionReplay: scrubbing through a saved session."""

from __future__ import annotations

import json

import mne
import numpy as np
import pytest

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
    # Nothing in it takes the keys: a slider would take the arrows, a button the space.
    assert all(c.focusPolicy() == Qt.FocusPolicy.NoFocus for c in w.findChildren(QWidget))
    w._play.click()  # a click leaves no focus behind
    assert w._playing
    QTest.keyClick(w, Qt.Key.Key_Space)
    assert not w._playing
    QTest.keyClick(w, Qt.Key.Key_Right)
    assert w.time == pytest.approx(1.0)
    QTest.keyClick(w, Qt.Key.Key_Left)
    assert w.time == pytest.approx(1.0)  # already the first window's end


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
