"""LoadShedder: the viewers slow down together while the event loop runs late."""

from __future__ import annotations

import pytest

from mne_rt.viz._pacing import LoadShedder


def _timers():
    from qtpy.QtCore import QTimer

    fast, slow = QTimer(), QTimer()
    fast.setInterval(33)
    slow.setInterval(200)
    return [(fast, 33), (slow, 200)]


def _probe(shedder, late_ms, n):
    t = 0.0
    for _ in range(n):
        t += (shedder.PROBE_MS + late_ms) / 1e3
        shedder.observe(t)


def test_an_on_time_loop_keeps_the_full_rate(qt_app):
    timers = _timers()
    shedder = LoadShedder(timers)
    _probe(shedder, late_ms=1.0, n=50)
    assert shedder.factor == 1.0
    assert [t.interval() for t, _ in timers] == [33, 200]


def test_a_late_loop_stretches_every_timer_together_up_to_the_cap(qt_app):
    timers = _timers()
    shedder = LoadShedder(timers, max_factor=4.0)
    _probe(shedder, late_ms=60.0, n=50)
    assert shedder.factor == 4.0
    assert [t.interval() for t, _ in timers] == [132, 800]


def test_the_full_rate_comes_back_once_the_loop_is_on_time(qt_app):
    timers = _timers()
    shedder = LoadShedder(timers)
    _probe(shedder, late_ms=60.0, n=30)
    assert shedder.factor > 1.0
    _probe(shedder, late_ms=0.0, n=200)
    assert shedder.factor == 1.0
    assert [t.interval() for t, _ in timers] == [33, 200]


def test_a_slow_viewer_is_said_once(qt_app, caplog):
    import logging

    from mne_rt.viz._pacing import FrameClock

    logging.getLogger("mne_rt").addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="mne_rt"):
            fast = FrameClock("A fast viewer", budget_ms=33)
            slow = FrameClock("A slow viewer", budget_ms=33, hint="Show less.")
            for _ in range(2 * FrameClock.SETTLE):
                fast.draw(5.0)
                fast.paint(10.0)
                slow.draw(10.0)
                slow.paint(40.0, " with 306 channels")
    finally:
        logging.getLogger("mne_rt").removeHandler(caplog.handler)
    fast.paint(500.0)  # a repaint with no new data: no frame
    for _ in range(100):  # a hidden window draws without painting
        fast.draw(5.0)
    fast.paint(10.0)
    assert fast.frame_ms == pytest.approx(15.0)
    assert slow.frame_ms == pytest.approx(50.0)
    said = [r.getMessage() for r in caplog.records]
    assert len(said) == 1
    assert said[0].startswith("A slow viewer takes about 50 ms a frame with 306 channels")
    assert said[0].endswith("Show less.")


def test_stretching_the_timers_is_said_once(qt_app, caplog):
    import logging

    logging.getLogger("mne_rt").addHandler(caplog.handler)
    try:
        with caplog.at_level(logging.INFO, logger="mne_rt"):
            shedder = LoadShedder(_timers())
            _probe(shedder, late_ms=60.0, n=30)
            _probe(shedder, late_ms=0.0, n=200)
            _probe(shedder, late_ms=60.0, n=30)
    finally:
        logging.getLogger("mne_rt").removeHandler(caplog.handler)
    said = [r.getMessage() for r in caplog.records if "refresh less often" in r.getMessage()]
    assert len(said) == 1
