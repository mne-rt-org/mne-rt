"""Viewer windows fit the screen and tile over it without overlapping."""

from __future__ import annotations

import pytest

from mne_rt.viz import _layout
from mne_rt.viz._layout import _row_sizes, fit_to_screen, tile_windows

pytestmark = pytest.mark.usefixtures("_destroy_widgets")


def _windows(sizes):
    from qtpy.QtWidgets import QWidget

    out = []
    for w, h in sizes:
        win = QWidget()
        win.resize(w, h)
        out.append(win)
    return out


@pytest.mark.parametrize(
    "n, rows", [(1, [1]), (2, [2]), (3, [1, 2]), (4, [1, 3]), (5, [1, 2, 2]), (6, [1, 2, 3])]
)
def test_from_three_windows_the_first_has_the_top_row(n, rows):
    """In a session the first is the participant's NF display."""
    assert _row_sizes(n) == rows


def test_a_window_wider_than_the_screen_is_capped_to_it(qt_app, monkeypatch):
    monkeypatch.setattr(_layout, "_headless", lambda: False)
    (win,) = _windows([(10, 10)])
    geo = _layout.available_geometry(win)
    fit_to_screen(win, 10 * geo.width(), 10 * geo.height())
    assert win.width() <= geo.width() and win.height() <= geo.height()
    fit_to_screen(win, 200, 150)  # one that fits keeps its size
    assert (win.width(), win.height()) == (200, 150)


def test_headless_windows_keep_their_size(qt_app):
    """Offscreen (tests, CI, docs) there is no screen: exports keep full size."""
    assert _layout._headless()  # this suite runs offscreen
    (win,) = _windows([(10, 10)])
    fit_to_screen(win, 5000, 3000)
    assert (win.width(), win.height()) == (5000, 3000)


@pytest.mark.parametrize("platform, ok", [("xcb", True), ("cocoa", True), ("wayland", False)])
def test_windows_are_not_arranged_where_they_cannot_be_placed(monkeypatch, platform, ok):
    """Wayland ignores move(): tiling would only shrink the windows."""
    monkeypatch.setattr(_layout, "_platform", lambda: platform)
    assert _layout.can_arrange_windows() is ok


def test_tiled_windows_fill_the_screen_without_overlapping(qt_app):
    from qtpy.QtCore import QRect

    geo = QRect(0, 0, 1920, 1080)
    wins = _windows([(1440, 800), (1200, 540), (1600, 1000), (300, 200)])
    tile_windows([wins[0], None, *wins[1:]], geometry=geo)  # None: a viewer not shown
    rects = [w.geometry() for w in wins]
    for i, a in enumerate(rects):
        assert geo.contains(a)
        for b in rects[i + 1 :]:
            assert not a.intersects(b)
    assert (wins[3].width(), wins[3].height()) == (300, 200)  # never enlarged
    assert rects[0].topLeft() == geo.topLeft()
    assert rects[0].width() == 1440  # alone in the top row: its full width


def test_on_a_real_screen_the_windows_are_tiled_and_tiled_again(qt_app, monkeypatch):
    """There, frames may come after show() (X11): tiled once now, once later."""
    from qtpy.QtCore import QRect, QTimer

    geo = QRect(0, 0, 1600, 900)
    later = []
    monkeypatch.setattr(_layout, "can_arrange_windows", lambda: True)
    monkeypatch.setattr(_layout, "available_geometry", lambda widget=None: geo)
    monkeypatch.setattr(QTimer, "singleShot", lambda ms, fn: later.append((ms, fn)))
    wins = _windows([(1440, 800), (1200, 540), (1500, 720)])
    for w in wins:
        w.show()
    tile_windows(wins)
    assert wins[0].frameGeometry().topLeft() == geo.topLeft()  # the frame, not the client area
    assert [ms for ms, _ in later] == [_layout._RETILE_MS]
    wins[1].move(900, 800)  # say, where a window manager put it
    later[0][1]()
    assert geo.contains(wins[1].frameGeometry())


def test_the_second_pass_skips_windows_closed_in_between(qt_app, monkeypatch):
    from qtpy.QtCore import QRect

    monkeypatch.setattr(_layout, "available_geometry", lambda widget=None: QRect(0, 0, 800, 600))
    wins = _windows([(300, 200), (300, 200)])
    wins[0].show()
    _layout._retile(wins, gap=6)  # the hidden one is left out, not moved
    assert wins[0].frameGeometry().topLeft().isNull()
    wins[0].hide()
    _layout._retile(wins, gap=6)  # nothing left to tile


def test_tiling_is_skipped_where_windows_cannot_be_placed(qt_app):
    wins = _windows([(300, 200), (300, 200)])
    for w in wins:
        w.move(50, 60)
    tile_windows(wins)  # headless here: no screen to tile over
    assert [w.pos().x() for w in wins] == [50, 50]


def test_the_screen_is_the_window_s_own_once_shown(qt_app):
    (win,) = _windows([(200, 100)])
    unshown = _layout.available_geometry(win)
    win.show()
    assert _layout.available_geometry(win) == win.screen().availableGeometry()
    assert unshown.width() > 0


def test_without_a_screen_a_window_keeps_its_size(monkeypatch):
    """BrainPlot built before any QApplication found no screen, and raised."""
    from qtpy.QtGui import QGuiApplication

    monkeypatch.setattr(_layout, "_headless", lambda: False)
    monkeypatch.setattr(QGuiApplication, "screenAt", staticmethod(lambda pos: None))
    monkeypatch.setattr(QGuiApplication, "primaryScreen", staticmethod(lambda: None))
    assert _layout.available_geometry() is None
    assert _layout.fit_size(1500, 720) == (1500, 720)


# Remembered geometries


def _shown_window(qt_app, x, y, w, h):
    from qtpy.QtWidgets import QWidget

    win = QWidget()
    win.setGeometry(x, y, w, h)
    win.show()
    qt_app.processEvents()
    return win


def test_a_window_reopens_where_it_was_closed(qt_app, monkeypatch, _window_settings):
    from qtpy.QtWidgets import QWidget

    monkeypatch.setattr(_layout, "_headless", lambda: False)
    first = QWidget()
    fit_to_screen(first, 300, 200, key="Viewer")
    assert not first.property(_layout._RESTORED)  # nothing kept yet: the default size
    first.show()
    first.setGeometry(60, 70, 420, 310)
    qt_app.processEvents()
    first.close()  # kept on close

    again = QWidget()
    fit_to_screen(again, 300, 200, key="Viewer")
    assert again.property(_layout._RESTORED)
    assert (again.width(), again.height()) == (420, 310)
    other = QWidget()  # another viewer keeps its own, so has none yet
    fit_to_screen(other, 300, 200, key="Other")
    assert not other.property(_layout._RESTORED)
    assert (other.width(), other.height()) == (300, 200)


def test_headless_nothing_is_read_or_kept(qt_app, monkeypatch):
    from qtpy.QtWidgets import QWidget

    def _fail():
        raise AssertionError("the settings were touched headless")

    monkeypatch.setattr(_layout, "_settings", _fail)
    win = QWidget()
    fit_to_screen(win, 300, 200)
    win.show()
    win.close()
    assert (win.width(), win.height()) == (300, 200)


def _session(qt_app, monkeypatch, keys):
    """Windows as record_main opens them: kept, shown, then tiled."""
    from qtpy.QtWidgets import QWidget

    monkeypatch.setattr(_layout, "_headless", lambda: False)
    monkeypatch.setattr(_layout, "can_arrange_windows", lambda: True)
    wins = []
    for key in keys:
        w = QWidget()
        fit_to_screen(w, 300, 200, key=key)
        w.show()
        wins.append(w)
    qt_app.processEvents()
    tile_windows(wins)
    qt_app.processEvents()
    return wins


def test_a_session_s_windows_reopen_as_they_were_left(qt_app, monkeypatch):
    first = _session(qt_app, monkeypatch, ["NF", "Raw"])
    # Moved by hand, away from the screen's top edge: offscreen windows have no
    # frame, so Qt would push one restored at the very top down by a title bar.
    first[0].setGeometry(60, 80, 300, 200)
    first[1].setGeometry(400, 90, 250, 150)
    left = [w.geometry() for w in first]
    for w in first:
        w.close()
    again = _session(qt_app, monkeypatch, ["NF", "Raw"])
    assert [w.geometry() for w in again] == left


def test_a_new_combination_is_tiled_afresh(qt_app, monkeypatch):
    first = _session(qt_app, monkeypatch, ["NF"])
    first[0].setGeometry(0, 0, 120, 90)
    first[0].close()
    calls = []
    monkeypatch.setattr(_layout, "_tile", lambda wins, geo, gap: calls.append(len(wins)))
    # NF alone was restored, but with Raw beside it the pair is new: both tiled,
    # rather than Raw tiled over the whole screen and so over NF.
    _session(qt_app, monkeypatch, ["NF", "Raw"])
    assert calls and calls[0] == 2


def test_two_windows_of_a_kind_keep_one_geometry_each(qt_app, monkeypatch):
    from qtpy.QtWidgets import QWidget

    monkeypatch.setattr(_layout, "_headless", lambda: False)
    a, b = QWidget(), QWidget()
    fit_to_screen(a, 300, 200, key="RawPlot")
    fit_to_screen(b, 300, 200, key="RawPlot")
    assert a.property(_layout._KEY) == "RawPlot"
    assert b.property(_layout._KEY) == "RawPlot#2"
    a.show(), b.show()
    a.setGeometry(10, 20, 310, 210)
    b.setGeometry(400, 20, 330, 230)
    qt_app.processEvents()
    a.close(), b.close()
    c, d = QWidget(), QWidget()
    fit_to_screen(c, 300, 200, key="RawPlot")
    fit_to_screen(d, 300, 200, key="RawPlot")
    assert (c.width(), d.width()) == (310, 330)  # each its own, not stacked


def test_a_size_asked_for_is_used_every_time(qt_app, monkeypatch):
    from qtpy.QtWidgets import QWidget

    monkeypatch.setattr(_layout, "_headless", lambda: False)
    kept = _shown_window(qt_app, 50, 60, 400, 300)
    _layout.save_geometry(kept, "Viewer")
    kept.close()
    win = QWidget()
    fit_to_screen(win, 640, 480, key="Viewer", remember=False)
    assert (win.width(), win.height()) == (640, 480)
    assert win.property(_layout._KEY) is None  # nor kept


def test_a_window_closed_later_writes_to_the_file_in_use_when_it_opened(
    qt_app, monkeypatch, _window_settings
):
    from qtpy.QtCore import QSettings
    from qtpy.QtWidgets import QWidget

    monkeypatch.setattr(_layout, "_headless", lambda: False)
    win = QWidget()
    fit_to_screen(win, 300, 200, key="Viewer")

    def _other():
        raise AssertionError("closed after the test: must not reach another file")

    monkeypatch.setattr(_layout, "_settings", _other)
    win.show()
    qt_app.processEvents()
    win.close()
    assert QSettings(_window_settings, QSettings.Format.IniFormat).value("Viewer/geometry")


@pytest.mark.parametrize("data", [None, b"", b"not a geometry", "text"])
def test_an_unreadable_geometry_falls_back_to_the_default(qt_app, monkeypatch, data):
    monkeypatch.setattr(_layout, "_headless", lambda: False)
    settings = _layout._settings()
    if data is not None:
        settings.setValue("Viewer/geometry", data)
        settings.sync()
    (win,) = _windows([(10, 10)])
    fit_to_screen(win, 300, 200, key="Viewer")
    assert not win.property(_layout._RESTORED)
    assert (win.width(), win.height()) == (300, 200)


def test_forgetting_opens_every_viewer_at_its_default_again(qt_app, monkeypatch):
    from mne_rt.viz import forget_window_positions

    monkeypatch.setattr(_layout, "_headless", lambda: False)
    kept = _shown_window(qt_app, 50, 60, 400, 300)
    _layout.save_geometry(kept, "Viewer")
    kept.close()
    forget_window_positions()
    (win,) = _windows([(10, 10)])
    fit_to_screen(win, 300, 200, key="Viewer")
    assert not win.property(_layout._RESTORED)
    assert (win.width(), win.height()) == (300, 200)
