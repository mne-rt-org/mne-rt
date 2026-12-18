"""OperatorPanel: the experimenter's window."""

from __future__ import annotations

import mne
import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("_destroy_widgets")
NAMES = ["Fp1", "Fp2", "C3", "C4", "O1", "O2"]


def _panel():
    from mne_rt.viz import OperatorPanel

    info = mne.create_info(NAMES, 256.0, "eeg")
    info.set_montage("easycap-M1")
    p = OperatorPanel(NAMES, info, duration=300, modalities=["sensor_power", "hjorth"])
    got = []
    for sig in ("pauseToggled", "markRequested", "noteAdded", "endRequested"):
        getattr(p, sig).connect(lambda *a, s=sig: got.append((s, *a)))
    return p, got


def test_update_shows_the_session(qt_app):
    from mne_rt.viz.operator_panel import FLAT, GOOD, NOISY

    p, _ = _panel()
    p.update(
        elapsed=102.4,
        n_windows=203,
        values=[0.83, float("nan")],
        thresholds=[0.75, None],
        rewards={"sensor_power": [1.0, 0.0, 0.5, 0.0]},
        n_markers=12,
        condition="rest",
        quality=np.array([GOOD, NOISY, GOOD, FLAT, GOOD, GOOD]),
    )
    assert p._clock.text() == "01:42" and "03:17 left" in p._remaining.text()
    assert (p._windows.text(), p._markers.text(), p._condition.text()) == ("203", "12", "rest")
    assert [w.text() for w in p._rows["sensor_power"]] == ["0.83", "0.75", "50 %"]
    assert [w.text() for w in p._rows["hjorth"]] == ["—", "—", "—"]
    assert "good 4" in p._quality_text.text() and "noisy 1" in p._quality_text.text()
    assert p._quality._colors["Fp2"] != p._quality._colors["Fp1"]


def test_controls_emit_what_the_operator_asks(qt_app):
    p, got = _panel()
    p._mark_label.setText("blink")
    p._mark()
    p._note_edit.setText("participant moved")
    p._note()
    p._note()  # empty: nothing
    p._toggle_pause()
    p._toggle_pause()
    assert got == [
        ("markRequested", "blink"),
        ("noteAdded", "participant moved"),
        ("pauseToggled", True),
        ("pauseToggled", False),
    ]
    assert p._history.count() == 4


def test_ending_takes_two_clicks_and_disables_the_controls(qt_app):
    p, got = _panel()
    p._end()
    assert got == [] and p._end_armed
    p._disarm_end()  # the three seconds passed
    p._end()
    p._end()
    assert got == [("endRequested",)]
    assert not p._pause_btn.isEnabled() and p._state.text() == "Ended"
    p._disarm_end()  # its timer, still pending from the first click
    assert p._end_btn.text() == "Session ended"
    p._mark()
    assert got == [("endRequested",)]


def test_preset_marks_and_their_keys(qt_app):
    from qtpy.QtCore import Qt
    from qtpy.QtTest import QTest

    p, got = _panel()
    p.show()
    p.activateWindow()
    QTest.qWaitForWindowActive(p, 1000)
    p._pause_btn.setFocus()
    p._preset_btns[1].click()
    QTest.keyClick(p._pause_btn, Qt.Key.Key_3)
    QTest.keyClick(p._pause_btn, Qt.Key.Key_P)
    assert got == [
        ("markRequested", "movement"),
        ("markRequested", "talking"),
        ("pauseToggled", True),
    ]
    # Typing a note does not trigger the shortcuts.
    p._note_edit.setFocus()
    QTest.keyClicks(p._note_edit, "p1m")
    assert p._note_edit.text() == "p1m" and len(got) == 3


def test_channels_bad_in_most_recent_windows_are_listed(qt_app):
    from mne_rt.viz.operator_panel import FLAT, GOOD, NOISY

    p, _ = _panel()
    for k in range(10):
        q = np.full(len(NAMES), GOOD)
        q[1] = NOISY  # always
        q[3] = FLAT if k % 2 else GOOD  # half the windows
        q[4] = NOISY if k == 0 else GOOD  # once
        p.update(elapsed=k, n_windows=k, quality=q)
    assert p._often_bad.text() == "Fp2 100 %, C4 50 %"


def test_the_time_paused_adds_up(qt_app):
    p, _ = _panel()
    p.update(elapsed=10, n_windows=1)
    p._toggle_pause()
    p.update(elapsed=25, n_windows=2)
    assert p._paused_total.text() == "00:15"
    p._toggle_pause()
    p.update(elapsed=40, n_windows=3)
    p._toggle_pause()
    p.update(elapsed=45, n_windows=4)
    assert p._paused_total.text() == "00:20"


def test_nfplot_shows_the_pause(qt_app):
    from mne_rt.viz import NFPlot

    nf = NFPlot(["sensor_power"], {}, sfreq=30)
    nf.show()
    nf.set_feedback_paused(True)
    assert nf._pause_banner.isVisible()
    nf.set_feedback_paused(False)
    assert not nf._pause_banner.isVisible()
