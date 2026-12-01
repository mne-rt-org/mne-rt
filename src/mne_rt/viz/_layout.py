"""Window sizes and placement that fit the screen the viewers open on.

Where the viewers were is kept in ``mne-rt-windows.ini`` beside MNE's own
configuration (``~/.mne`` by default), at two levels:

- each viewer's own geometry (size, place, screen), for a viewer opened on its
  own: it reopens where it was last closed;
- each combination of windows a session tiled (:func:`tile_windows`): the same
  combination reopens as it was left, a new one is tiled afresh, rather than
  some windows restored and the others tiled over them.

Headless (tests, CI, the docs build) nothing is read or kept.
"""

from __future__ import annotations

import math
import os
import weakref

# A window opens at most this share of the screen's free area, so its title
# bar and edges stay reachable.
_MAX_SHARE = 0.92
# Frames are added by some window managers (X11) only after a window is shown,
# so the tiling is done again once they have had time to appear.
_RETILE_MS = 300


def _platform() -> str:
    from qtpy.QtGui import QGuiApplication

    return (QGuiApplication.platformName() or "").lower()


def _headless() -> bool:
    """No screen to fit: offscreen rendering (tests, CI, docs) and the like."""
    return _platform() in ("offscreen", "minimal", "vnc")


def available_geometry(widget=None):
    """The free area (no taskbar or menu bar) of the screen a window is on.

    For a window not shown yet, the screen under the mouse pointer, where new
    windows open on macOS and most window managers, rather than the primary
    one, which on a two-monitor setup may be the other screen. ``None`` with no
    screen to go by: before a QApplication exists, there is none.
    """
    from qtpy.QtGui import QCursor, QGuiApplication

    screen = None
    if widget is not None and widget.isVisible():
        screen = widget.screen()
    if screen is None:
        screen = QGuiApplication.screenAt(QCursor.pos())
    screen = screen or QGuiApplication.primaryScreen()
    return None if screen is None else screen.availableGeometry()


def fit_size(width: int, height: int, widget=None) -> tuple[int, int]:
    """``width`` x ``height``, capped to the free area of the screen."""
    if _headless():
        return int(width), int(height)
    geo = available_geometry(widget)
    if geo is None:  # no screen to measure: the size as asked
        return int(width), int(height)
    return (
        min(int(width), int(geo.width() * _MAX_SHARE)),
        min(int(height), int(geo.height() * _MAX_SHARE)),
    )


def fit_to_screen(
    window, width: int, height: int, key: str | None = None, remember: bool = True
) -> None:
    """Restore ``window``'s last geometry, else resize it to ``width`` x ``height``,
    no larger than its screen allows.

    The viewers have fixed default sizes (RawPlot's is 1500 x 720), wider than
    a 1366 x 768 laptop screen, where they opened partly off it. Headless, the
    size is kept as given, and no geometry is restored or kept.

    Parameters
    ----------
    window : QWidget
        A top-level window, not shown yet.
    width, height : int
        Its size the first time it opens.
    key : str | None
        Under what its geometry is kept; by default its class's name. A viewer
        whose layout varies (NFPlot's rows) keeps one per layout. A second
        window open under the same key gets its own (``RawPlot#2``).
    remember : bool
        Whether to restore and keep its geometry: ``False`` for a size the
        caller asked for, which is then used every time.
    """
    if not _headless() and remember:
        key = keep_geometry(window, key or type(window).__name__)
        if restore_geometry(window, key):
            return
    window.resize(*fit_size(width, height, window))


# Remembered geometries

_SETTINGS_FILE = "mne-rt-windows.ini"
# Dynamic properties of a kept window: under what its geometry is kept, whether
# it was restored, and the combination of windows a session tiled it in.
_KEY = "_mne_rt_key"
_RESTORED = "_mne_rt_restored"
_LAYOUT = "_mne_rt_layout"
# The keys of the windows open now, so that two of a kind keep one each.
_open: dict[str, weakref.ref] = {}


def _settings():
    """The file the geometries are kept in, beside MNE's configuration."""
    import mne
    from qtpy.QtCore import QSettings

    path = os.path.join(os.path.dirname(mne.get_config_path()), _SETTINGS_FILE)
    return QSettings(path, QSettings.Format.IniFormat)


def _free_key(key: str) -> str:
    """``key``, or ``key#2``, ``key#3``... if a window open now has it."""
    candidate, n = key, 1
    while (ref := _open.get(candidate)) is not None and ref() is not None:
        n += 1
        candidate = f"{key}#{n}"
    return candidate


def _restore(window, data) -> bool:
    """``window.restoreGeometry(data)``, made safe: an unreadable value is
    refused, a window closed full screen reopens as a normal one, and one kept
    on a screen since detached is no larger than the screen it lands on."""
    from qtpy.QtCore import Qt

    try:
        ok = bool(data) and bool(window.restoreGeometry(data))
    except (TypeError, ValueError):  # unreadable, e.g. edited by hand
        return False
    if not ok:
        return False
    if window.windowState() & Qt.WindowState.WindowFullScreen:
        window.setWindowState(Qt.WindowState.WindowNoState)
    from qtpy.QtGui import QGuiApplication

    screen = QGuiApplication.screenAt(window.geometry().center())
    screen = screen or QGuiApplication.primaryScreen()
    if screen is not None:
        geo = screen.availableGeometry()
        if window.width() > geo.width() or window.height() > geo.height():
            window.resize(*fit_size(window.width(), window.height(), window))
    return True


def restore_geometry(window, key: str, settings=None) -> bool:
    """Place ``window`` where it was when last closed; whether it was."""
    settings = settings if settings is not None else _settings()
    ok = _restore(window, settings.value(f"{key}/geometry"))
    window.setProperty(_RESTORED, ok)
    return ok


def save_geometry(window, key: str, settings=None) -> None:
    """Keep ``window``'s geometry under ``key``."""
    settings = settings if settings is not None else _settings()
    settings.setValue(f"{key}/geometry", window.saveGeometry())
    settings.sync()


def keep_geometry(window, key: str, settings=None) -> str:
    """Keep ``window``'s geometry each time it is closed; returns its key.

    ``key``, unless a window open now has it. The file is the one in use now,
    not when the window closes.
    """
    from qtpy.QtCore import QEvent, QObject

    settings = settings if settings is not None else _settings()
    key = _free_key(key)
    _open[key] = weakref.ref(window)
    window.setProperty(_KEY, key)

    class _Keeper(QObject):
        def eventFilter(self, obj, event):  # noqa: N802 (Qt's name)
            if event.type() == QEvent.Type.Close and obj.isVisible():
                try:
                    save_geometry(obj, key, settings)
                    layout = obj.property(_LAYOUT)
                    if layout:
                        save_geometry(obj, f"layouts/{layout}/{key}", settings)
                except Exception:  # never let it stop the window closing
                    pass
                if (ref := _open.get(key)) is not None and ref() is obj:
                    del _open[key]
            return False

    window.installEventFilter(_Keeper(window))  # parented: lives as long as the window
    return key


def _restore_layout(windows) -> bool:
    """Put ``windows`` back as they were left the last time a session opened
    this combination of them; whether it had."""
    keys = [w.property(_KEY) for w in windows]
    if not all(keys):  # one whose geometry is not kept: the layout cannot be
        return False
    layout = "+".join(sorted(keys))
    for w in windows:
        w.setProperty(_LAYOUT, layout)  # kept on close, under the layout too
    settings = _settings()
    saved = [settings.value(f"layouts/{layout}/{k}/geometry") for k in keys]
    if not all(saved):
        return False
    return all([_restore(w, data) for w, data in zip(windows, saved)])


def forget_window_positions() -> None:
    """Forget where the viewers were: each opens at its default size again,
    and a session tiles them all.
    """
    try:
        settings = _settings()
    except ImportError:  # no Qt: none was kept
        return
    settings.clear()
    settings.sync()


def _row_sizes(n: int) -> list[int]:
    """Windows per row, top first. From three windows up, the first has the top
    row to itself: in a session that is the participant's NF display."""
    if n <= 2:
        return [n]
    rest = n - 1
    rows = 1 if rest <= 3 else 2
    base, extra = divmod(rest, rows)
    return [1] + [base + (1 if r >= rows - extra else 0) for r in range(rows)]


def can_arrange_windows() -> bool:
    """Whether top-level windows can be placed: not headless, and not Wayland,
    where the compositor ignores ``move()`` and tiling would only shrink them."""
    return not _headless() and not _platform().startswith("wayland")


def tile_windows(windows, geometry=None, gap: int = 6) -> None:
    """Arrange ``windows`` over the screen in rows, in order.

    Each window is shrunk to its cell, frame included, but never made larger
    than it is. Where this combination of windows was tiled before, they are
    put back as they were left instead (see :func:`fit_to_screen`). On a screen too small for the windows' minimum sizes they can
    still overlap: Qt does not shrink a window below its minimum.

    Parameters
    ----------
    windows : list of QWidget | None
        Top-level windows, most important first; ``None`` entries are skipped.
    geometry : QRect | None
        The area to tile. By default the free area of the first window's
        screen, and only where windows can be placed (see
        :func:`can_arrange_windows`); there, tiling is repeated once the window
        manager has added the frames.
    gap : int
        Pixels between windows.
    """
    windows = [w for w in windows if w is not None]
    if not windows:
        return
    if geometry is None:
        if not can_arrange_windows():
            return
        if _restore_layout(windows):  # this combination, as it was left
            return
        from qtpy.QtCore import QTimer
        from qtpy.QtWidgets import QApplication

        QApplication.processEvents()  # so frames already added are measured
        _tile(windows, available_geometry(windows[0]), gap)
        QTimer.singleShot(_RETILE_MS, lambda: _retile(windows, gap))
        return
    _tile(windows, geometry, gap)


def _retile(windows, gap: int) -> None:
    try:
        alive = [w for w in windows if w.isVisible()]
    except RuntimeError:  # a window deleted in the meantime
        return
    if alive:
        _tile(alive, available_geometry(alive[0]), gap)


def _tile(windows, geo, gap: int) -> None:
    if geo is None:  # no screen to tile on
        return
    sizes = _row_sizes(len(windows))
    cell_h = (geo.height() - gap * (len(sizes) - 1)) // len(sizes)
    it = iter(windows)
    for r, n_in_row in enumerate(sizes):
        cell_w = (geo.width() - gap * (n_in_row - 1)) // n_in_row
        y = geo.y() + r * (cell_h + gap)
        for c in range(n_in_row):
            w = next(it)
            # The frame (title bar, borders) around the client area resize() sets.
            frame_w = max(0, w.frameGeometry().width() - w.width())
            frame_h = max(0, w.frameGeometry().height() - w.height())
            w.resize(
                max(1, min(w.width(), cell_w - frame_w)), max(1, min(w.height(), cell_h - frame_h))
            )
            w.move(geo.x() + c * (cell_w + gap), y)
