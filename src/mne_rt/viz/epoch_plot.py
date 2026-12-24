"""Real-time continuous M/EEG display with epoch/trigger markers.

Shows a scrolling multi-channel raw signal overlaid with event markers:

* Solid vertical line at each trigger (t = 0 of the epoch)
* Semi-transparent shaded region spanning [tmin, tmax] around each trigger
* Dashed boundary lines at the epoch edges (tmin, tmax)

tmin / tmax are adjustable live in the sidebar.  Different event codes
are assigned distinct colours via the ``event_id`` mapping.  Left-click a
shaded epoch span to interactively mark it bad (drawn in red), Ctrl+Z to
undo; see :attr:`EpochPlot.bad_epoch_ids` and :attr:`EpochPlot.bad_epochs_changed`.

Classes
-------
EpochPlot
    Scrolling raw viewer with epoch / trigger overlays.
"""

from __future__ import annotations

import datetime
from collections import deque
from pathlib import Path

import numpy as np
import pyqtgraph as pg
import pyqtgraph.exporters
from qtpy.QtCore import QEvent, QObject, Qt, QTimer, Signal
from qtpy.QtGui import QAction, QKeySequence
from qtpy.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QScrollBar,
    QVBoxLayout,
    QWidget,
)

from mne_rt.viz import _theme
from mne_rt.viz._decimate import peak_decimate
from mne_rt.viz._layout import fit_to_screen

# Colour palettes

_TRACE_COLORS = [
    "#4fc3f7",
    "#ef9a9a",
    "#a5d6a7",
    "#fff176",
    "#ffab91",
    "#ce93d8",
    "#80cbc4",
    "#ffcc80",
    "#80deea",
    "#b39ddb",
    "#f48fb1",
    "#c5e1a5",
    "#ffd54f",
    "#81d4fa",
    "#dce775",
    "#ff8a65",
    "#90caf9",
    "#e6ee9c",
    "#bcaaa4",
    "#ffe082",
]

# Trigger colours: red, green, cyan, yellow, magenta, orange
_EVENT_COLORS = [
    "#69f0ae",
    "#40c4ff",
    "#ffff00",
    "#ff9e80",
    "#ea80fc",
    "#80cbc4",
]

_TIME_WINDOW_OPTIONS = [2, 5, 10, 20]

_QSS = """
QMainWindow, QWidget {
    background-color: #1a1a2e;
    color: #e0e0e0;
    font-family: "Segoe UI", sans-serif;
}
QPushButton {
    background-color: #16213e;
    color: #d0d0e8;
    border: 1px solid #0f3460;
    border-radius: 5px;
    padding: 5px 10px;
    font-size: 12px;
}
QPushButton:hover  { background-color: #0f3460; }
QPushButton:pressed { background-color: #533483; }
QPushButton:checked {
    background-color: #533483;
    border-color: #a882dd;
    color: #ffffff;
}
QComboBox {
    background-color: #16213e;
    color: #d0d0e8;
    border: 1px solid #0f3460;
    border-radius: 4px;
    padding: 3px 6px;
}
QDoubleSpinBox, QSpinBox {
    background-color: #16213e;
    color: #d0d0e8;
    border: 1px solid #0f3460;
    border-radius: 4px;
    padding: 2px 4px;
}
QGroupBox {
    border: 1px solid #2a2a4a;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 6px;
    font-weight: bold;
    font-size: 11px;
    color: #8888aa;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 8px;
    padding: 0 4px;
}
QLabel  { color: #b0b0c8; font-size: 11px; }
QCheckBox { color: #b0b0c8; font-size: 11px; }
QScrollArea { border: none; }
QStatusBar { background-color: #0d0d1a; color: #606080; font-size: 10px; }
QScrollBar:vertical {
    background-color: #0d0d1a;
    width: 14px;
    border: none;
    margin: 0px;
}
QScrollBar::handle:vertical {
    background-color: #2a2a4a;
    border-radius: 4px;
    min-height: 24px;
}
QScrollBar::handle:vertical:hover { background-color: #404060; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {
    background-color: #0d0d1a;
}
"""


# Wheel-event filter (same as RawPlot)


class _WheelFilter(QObject):
    def __init__(self, callback, parent=None):
        super().__init__(parent)
        self._cb = callback

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Type.Wheel:
            self._cb(1 if event.angleDelta().y() > 0 else -1)
            return True
        return False


# Bad-epoch changes that can be undone.
_MAX_UNDO = 100


class EpochPlot(QMainWindow):
    """Real-time scrolling M/EEG viewer with epoch / trigger overlays.

    Displays all channels stacked vertically (identical layout to
    :class:`~mne_rt.viz.RawPlot`) with coloured event markers overlaid on
    the signal.  For each trigger event a solid vertical line marks t = 0,
    a semi-transparent shaded band spans the epoch window [tmin, tmax], and
    dashed boundary lines sit at the epoch edges.

    Parameters
    ----------
    ch_names : list of str
        Channel names.  One row per channel.
    sfreq : float
        Sampling frequency in Hz.
    tmin : float, default -0.1
        Epoch start in seconds relative to each trigger.
    tmax : float, default 0.5
        Epoch end in seconds relative to each trigger.
    n_shown : int, default 20
        Number of channels visible simultaneously.
    time_window : float, default 10.0
        Visible time range in seconds at startup.
    scale_uv : float, default 100.0
        Amplitude scale in µV (half of per-channel row height).
    event_id : dict[str, int] | None, default None
        Maps condition names to integer trigger codes.  Each code gets a
        distinct colour; unmapped codes use the first colour.
    info : mne.Info | None, default None
        If provided, used for channel-type detection and right-click sensor
        position.
    verbose : bool | str | None, default None
        Verbosity level. See :func:`~mne_rt.set_log_level`.

    See Also
    --------
    mne_rt.viz.RawPlot : Continuous raw viewer without epoch overlays.
    mne_rt.RTEpochs : Event-triggered epoch accumulator.

    Notes
    -----
    Feed data with :meth:`push` (shape ``(n_ch, n_times)``) and trigger
    events with :meth:`push_trigger`.  Both calls are safe to make from
    an acquisition thread.

    Left-click a shaded epoch span to mark it bad (rendered in red); click
    again to unmark it. "Undo" (or Ctrl+Z / Cmd+Z) takes back the last
    change, and "Clear bad-epoch marks" removes them all. Marked epochs are
    tracked by :attr:`bad_epoch_ids`, and each change is announced by
    :attr:`bad_epochs_changed`: connect it to
    :meth:`mne_rt.RTEpochs.set_bad_epochs` to leave them out of the epochs,
    the averages and the ERP viewers. Clearing the triggers or the display
    keeps the marks: they are about the epochs, which remain.

    Examples
    --------
    On its own:

    >>> from qtpy.QtWidgets import QApplication
    >>> app = QApplication.instance() or QApplication([])
    >>> info = mne.create_info(["Fz", "Cz", "Pz", "Oz"], 250.0, "eeg")
    >>> info.set_montage("standard_1020")
    >>> plot = EpochPlot(
    ...     info.ch_names, info["sfreq"], tmin=-0.1, tmax=0.5,
    ...     event_id={"tone": 1}, info=info,
    ... )
    >>> plot.show()
    >>> plot.push(chunk)  # (n_channels, n_samples), in volts
    >>> plot.push_trigger(1)  # a "tone" at the end of the data pushed so far
    >>> plot.bad_epoch_ids  # the epochs clicked bad
    []

    .. versionadded:: 1.1.0
    """

    #: Emitted with the sorted ids of the epochs marked bad, each time they change.
    #:
    #: .. versionadded:: 1.4.0
    bad_epochs_changed = Signal(list)

    def __init__(
        self,
        ch_names: list[str],
        sfreq: float,
        tmin: float = -0.1,
        tmax: float = 0.5,
        n_shown: int = 20,
        time_window: float = 10.0,
        scale_uv: float = 100.0,
        event_id: dict[str, int] | None = None,
        info=None,
        verbose=None,
    ) -> None:
        from mne_rt._logging import set_log_level

        set_log_level(verbose)
        super().__init__()

        self._ch_names = list(ch_names)
        self._n_ch = len(ch_names)
        self._sfreq = float(sfreq)
        self._tmin = float(tmin)
        self._tmax = float(tmax)
        self._n_shown = min(int(n_shown), self._n_ch)
        self._time_window = float(time_window)
        self._scale = float(scale_uv) * 1e-6
        self._event_id = dict(event_id) if event_id else {}
        self._info = info
        self._page_start = 0
        self._paused = False

        self._total_pushed: int = 0
        n_pts = max(int(sfreq * time_window), 30)
        self._time_axis = np.linspace(0.0, time_window, n_pts)
        self._buf = np.zeros((self._n_ch, n_pts))

        # Trigger history: (abs_sample_idx, event_code, epoch_id)
        self._triggers: deque[tuple[int, int, int]] = deque(maxlen=500)
        self._next_epoch_id: int = 0
        # Overlay items currently on the plot (cleared each redraw)
        self._epoch_overlay_items: list = []
        # Epoch ids marked bad by left-clicking their shaded span, and the
        # marks before each change, to undo it
        self._bad_epoch_ids: set[int] = set()
        self._bad_undo: deque[frozenset[int]] = deque(maxlen=_MAX_UNDO)
        # (epoch_id, x_lo, x_hi) for epochs drawn in the current redraw —
        # used to hit-test left-clicks against the visible epoch spans.
        self._visible_epoch_spans: list[tuple[int, float, float]] = []

        # Thread-safe: push() and push_trigger() add from any thread; _process_pending()
        # drains it on the Qt thread at 30 Hz.
        self._pending: deque = deque()

        # Build colour map: event_code → colour string
        self._code_colors: dict[int, str] = {}
        for i, (name, code) in enumerate(self._event_id.items()):
            self._code_colors[code] = _EVENT_COLORS[i % len(_EVENT_COLORS)]
        self._default_color = _EVENT_COLORS[0]

        self._ch_colors = [_TRACE_COLORS[i % len(_TRACE_COLORS)] for i in range(self._n_ch)]

        pg.setConfigOptions(antialias=True, foreground="#c0c0d8", background="#0d0d1a")
        self._build_ui()
        self.setWindowTitle("MNE-RT — Epoch Viewer")
        undo = QAction("Undo bad-epoch change", self)
        undo.setShortcut(QKeySequence(QKeySequence.StandardKey.Undo))  # Ctrl+Z / Cmd+Z
        undo.triggered.connect(self._undo_bad_epochs)
        self.addAction(undo)
        fit_to_screen(self, 1500, 720)

        # 30 Hz render timer — processes queued data in the main Qt thread.
        self._render_timer = QTimer(self)
        self._render_timer.setInterval(33)
        self._render_timer.timeout.connect(self._process_pending)
        self._render_timer.start()

    # UI construction

    def _build_ui(self) -> None:
        self.setStyleSheet(_QSS)
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 4, 8)
        root.setSpacing(0)

        root.addWidget(self._build_plot_widget(), stretch=5)

        self._ch_scroll = QScrollBar(Qt.Orientation.Vertical)
        self._ch_scroll.setRange(0, max(0, self._n_ch - self._n_shown))
        self._ch_scroll.setPageStep(self._n_shown)
        self._ch_scroll.setSingleStep(1)
        self._ch_scroll.setFixedWidth(14)
        self._ch_scroll.valueChanged.connect(lambda v: self._set_page_start(v, source="scrollbar"))
        root.addWidget(self._ch_scroll)

        root.addSpacing(4)
        root.addWidget(self._build_control_panel(), stretch=0)

        self._status = self.statusBar()
        self._status.showMessage("Waiting for data …")

    def _build_plot_widget(self) -> pg.GraphicsLayoutWidget:
        glw = pg.GraphicsLayoutWidget()
        glw.setBackground(_theme.BG)

        self._pi = glw.addPlot(row=0, col=0)
        self._pi.setMouseEnabled(x=False, y=False)
        vb = self._pi.getViewBox()
        vb.setMouseEnabled(x=False, y=False)
        vb.setMenuEnabled(False)
        self._grid = _theme.show_grid(self._pi, y=False, alpha=0.25)

        # The shared look; the traces keep their 1 px pens, as many channels
        # drawn at a wider width cost frame time.
        _theme.style_axes(self._pi, _theme.pixel_ratio(self))
        # Room for the longest name, marked bad ("✕ ") included.
        _theme.fit_left_axis(self._pi, [f"✕ {n}" for n in self._ch_names])
        _theme.axis_label(self._pi, "bottom", "Time", units="s")
        self._pi.setXRange(0.0, self._time_window, padding=0.01)
        self._pi.setYRange(-0.5, self._n_shown - 0.5, padding=0)

        self._curves: list[pg.PlotCurveItem] = [
            pg.PlotCurveItem(pen=pg.mkPen(color=_TRACE_COLORS[0], width=1))
            for _ in range(self._n_shown)
        ]
        for c in self._curves:
            self._pi.addItem(c)

        sep_pen = pg.mkPen(color=(70, 70, 110, 55), width=1, style=Qt.PenStyle.DotLine)
        for i in range(self._n_shown):
            self._pi.addItem(pg.InfiniteLine(pos=i, angle=0, pen=sep_pen))

        self._update_tick_labels()

        self._wheel_filter = _WheelFilter(self._on_plot_wheel, self)
        glw.viewport().installEventFilter(self._wheel_filter)

        glw.scene().sigMouseClicked.connect(self._on_scene_clicked)

        self._glw = glw
        self._pi.getViewBox().sigResized.connect(self._on_plot_resized)
        return glw

    def _build_control_panel(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(230)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(8)
        layout.setContentsMargins(6, 6, 6, 6)

        layout.addWidget(self._grp_playback())
        layout.addWidget(self._grp_amplitude())
        layout.addWidget(self._grp_display())
        layout.addWidget(self._grp_epoch())
        layout.addWidget(self._grp_events())
        layout.addStretch()

        scroll.setWidget(panel)
        return scroll

    # sidebar groups

    def _grp_playback(self) -> QGroupBox:
        grp = QGroupBox("Playback")
        lay = QVBoxLayout(grp)
        self._btn_pause = QPushButton("⏸  Pause")
        self._btn_pause.setCheckable(True)
        self._btn_pause.clicked.connect(self._toggle_pause)
        btn_clear = QPushButton("⟳  Clear")
        btn_clear.clicked.connect(self._clear)
        btn_shot = QPushButton("📷  Screenshot")
        btn_shot.clicked.connect(self._screenshot)
        for w in (self._btn_pause, btn_clear, btn_shot):
            lay.addWidget(w)
        return grp

    def _grp_amplitude(self) -> QGroupBox:
        grp = QGroupBox("Amplitude")
        lay = QVBoxLayout(grp)
        self._scale_lbl = QLabel(self._fmt_scale())
        self._scale_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._scale_lbl.setStyleSheet("color:#7ec8e3; font-size:12px; font-weight:bold;")
        row = QHBoxLayout()
        btn_dn = QPushButton("÷2")
        btn_up = QPushButton("×2")
        for b in (btn_dn, btn_up):
            b.setFixedSize(42, 26)
        btn_dn.clicked.connect(self._scale_down)
        btn_up.clicked.connect(self._scale_up)
        row.addStretch()
        row.addWidget(btn_dn)
        row.addWidget(btn_up)
        row.addStretch()
        lay.addWidget(self._scale_lbl)
        lay.addLayout(row)
        return grp

    def _grp_display(self) -> QGroupBox:
        grp = QGroupBox("Display")
        lay = QVBoxLayout(grp)
        row = QHBoxLayout()
        row.addWidget(QLabel("Time window:"))
        from qtpy.QtWidgets import QComboBox

        self._cmb_tw = QComboBox()
        for secs in _TIME_WINDOW_OPTIONS:
            self._cmb_tw.addItem(f"{secs} s", secs)
        best = min(_TIME_WINDOW_OPTIONS, key=lambda s: abs(s - self._time_window))
        self._cmb_tw.setCurrentIndex(_TIME_WINDOW_OPTIONS.index(best))
        self._cmb_tw.currentIndexChanged.connect(self._change_time_window)
        row.addWidget(self._cmb_tw)
        lay.addLayout(row)
        chk_grid = QCheckBox("Show grid")
        chk_grid.setChecked(True)
        chk_grid.toggled.connect(lambda on: self._grid.setVisible(on))
        lay.addWidget(chk_grid)
        return grp

    def _grp_epoch(self) -> QGroupBox:
        grp = QGroupBox("Epoch Window")
        lay = QVBoxLayout(grp)
        lay.setSpacing(5)

        tmin_row = QHBoxLayout()
        tmin_row.addWidget(QLabel("tmin:"))
        self._tmin_spin = QDoubleSpinBox()
        self._tmin_spin.setRange(-5.0, 0.0)
        self._tmin_spin.setValue(self._tmin)
        self._tmin_spin.setSuffix(" s")
        self._tmin_spin.setDecimals(2)
        self._tmin_spin.setSingleStep(0.05)
        tmin_row.addWidget(self._tmin_spin)
        lay.addLayout(tmin_row)

        tmax_row = QHBoxLayout()
        tmax_row.addWidget(QLabel("tmax:"))
        self._tmax_spin = QDoubleSpinBox()
        self._tmax_spin.setRange(0.0, 5.0)
        self._tmax_spin.setValue(self._tmax)
        self._tmax_spin.setSuffix(" s")
        self._tmax_spin.setDecimals(2)
        self._tmax_spin.setSingleStep(0.05)
        tmax_row.addWidget(self._tmax_spin)
        lay.addLayout(tmax_row)

        btn_apply = QPushButton("Apply")
        btn_apply.setStyleSheet(
            "background:#132744; color:#80d8ff; border:1px solid #2a6090;"
            "border-radius:4px; padding:4px; font-size:11px;"
        )
        btn_apply.clicked.connect(self._apply_epoch_window)
        lay.addWidget(btn_apply)

        self._epoch_lbl = QLabel(f"Window: {self._tmin:.2f} → {self._tmax:.2f} s")
        self._epoch_lbl.setStyleSheet("color:#80d8ff; font-size:10px;")
        self._epoch_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self._epoch_lbl)

        chk_region = QCheckBox("Show epoch region")
        chk_region.setChecked(True)
        chk_region.toggled.connect(self._set_show_epoch_region)
        lay.addWidget(chk_region)
        self._show_epoch_region: bool = True

        chk_bounds = QCheckBox("Show tmin/tmax lines")
        chk_bounds.setChecked(True)
        chk_bounds.toggled.connect(self._set_show_epoch_bounds)
        lay.addWidget(chk_bounds)
        self._show_epoch_bounds: bool = True

        return grp

    def _grp_events(self) -> QGroupBox:
        grp = QGroupBox("Events")
        lay = QVBoxLayout(grp)
        lay.setSpacing(4)

        self._event_count_lbl = QLabel("No triggers received")
        self._event_count_lbl.setStyleSheet("color:#505070; font-size:10px;")
        self._event_count_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self._event_count_lbl)

        btn_clear_trigs = QPushButton("Clear triggers")
        btn_clear_trigs.clicked.connect(self._clear_triggers)
        lay.addWidget(btn_clear_trigs)

        # Ctrl+Z, or ⌘Z on macOS
        undo_keys = QKeySequence(QKeySequence.StandardKey.Undo).toString(
            QKeySequence.SequenceFormat.NativeText
        )
        bad_hint = QLabel(f"Click an epoch's shaded span to mark it bad (red); {undo_keys} undoes")
        bad_hint.setWordWrap(True)
        bad_hint.setStyleSheet("color:#7a7a9a; font-size:9px;")
        lay.addWidget(bad_hint)

        bad_row = QHBoxLayout()
        self._btn_undo_bad = QPushButton("Undo")
        self._btn_undo_bad.setToolTip(f"Take back the last bad-epoch change ({undo_keys})")
        self._btn_undo_bad.setEnabled(False)
        self._btn_undo_bad.clicked.connect(self._undo_bad_epochs)
        btn_clear_bad = QPushButton("Clear marks")
        btn_clear_bad.setToolTip("Unmark every bad epoch")
        btn_clear_bad.clicked.connect(self._clear_bad_epochs)
        bad_row.addWidget(self._btn_undo_bad)
        bad_row.addWidget(btn_clear_bad)
        lay.addLayout(bad_row)

        # Legend: one colour swatch per event code
        if self._event_id:
            lay.addWidget(QLabel("─── Legend ───"))
            for name, code in self._event_id.items():
                color = self._code_colors.get(code, self._default_color)
                legend_row = QHBoxLayout()
                swatch = QLabel("■")
                swatch.setStyleSheet(f"color:{color}; font-size:14px;")
                legend_row.addWidget(swatch)
                legend_row.addWidget(QLabel(f"{name} (code {code})"))
                legend_row.addStretch()
                lay.addLayout(legend_row)

        return grp

    # Helpers

    def _fmt_scale(self) -> str:
        uv = self._scale * 1e6
        if uv >= 1000:
            return f"{uv / 1000:.4g} mV / row"
        if uv >= 1:
            return f"{uv:.4g} µV / row"
        return f"{uv * 1000:.4g} nV / row"

    def _update_tick_labels(self) -> None:
        end = min(self._page_start + self._n_shown, self._n_ch)
        n_actual = end - self._page_start
        ticks = [(n_actual - 1 - i, self._ch_names[self._page_start + i]) for i in range(n_actual)]
        self._pi.getAxis("left").setTicks([ticks, []])

    def _set_page_start(self, new_start: int, source: str = "other") -> None:
        new_start = max(0, min(new_start, max(0, self._n_ch - self._n_shown)))
        if new_start == self._page_start:
            return
        self._page_start = new_start
        self._update_tick_labels()
        if source != "scrollbar":
            self._ch_scroll.blockSignals(True)
            self._ch_scroll.setValue(new_start)
            self._ch_scroll.blockSignals(False)
        self._redraw()

    def _trigger_color(self, code: int) -> str:
        return self._code_colors.get(code, self._default_color)

    # Callbacks — scroll / wheel / click

    def _on_plot_wheel(self, direction: int) -> None:
        step = max(1, self._n_shown // 4)
        self._set_page_start(self._page_start - direction * step, source="wheel")

    def _on_scene_clicked(self, event) -> None:
        pos = event.scenePos()
        btn = event.button()
        vb = self._pi.getViewBox()

        if btn == Qt.MouseButton.RightButton:
            axis = self._pi.getAxis("left")
            if not axis.sceneBoundingRect().contains(pos):
                return
            y_val = vb.mapSceneToView(pos).y()
            end = min(self._page_start + self._n_shown, self._n_ch)
            n_actual = end - self._page_start
            vis_idx = int(round(n_actual - 1 - y_val))
            if 0 <= vis_idx < n_actual:
                ch_idx = self._page_start + vis_idx
                self._show_channel_location(self._ch_names[ch_idx])
            return

        if btn == Qt.MouseButton.LeftButton and not event.double():
            if vb.sceneBoundingRect().contains(pos):
                x_val = vb.mapSceneToView(pos).x()
                epoch_id = self._epoch_id_at(x_val)
                if epoch_id is not None:
                    # Defer to keep Qt widget calls in the main thread, same
                    # pattern as RawPlot._toggle_bad_channel.
                    QTimer.singleShot(0, lambda eid=epoch_id: self._toggle_bad_epoch(eid))

    def _epoch_id_at(self, x_val: float) -> int | None:
        """Return the epoch id whose span contains ``x_val``, if any."""
        for epoch_id, x_lo, x_hi in self._visible_epoch_spans:
            if x_lo <= x_val <= x_hi:
                return epoch_id
        return None

    def _toggle_bad_epoch(self, epoch_id: int) -> None:
        self._set_bad_epochs(self._bad_epoch_ids ^ {epoch_id})

    def _set_bad_epochs(self, bad, *, undoable: bool = True) -> None:
        """Replace the marks, keep the previous ones to undo, and say so."""
        bad = set(bad)
        if bad == self._bad_epoch_ids:
            return
        if undoable:
            self._bad_undo.append(frozenset(self._bad_epoch_ids))
        self._bad_epoch_ids = bad
        self._btn_undo_bad.setEnabled(bool(self._bad_undo))
        self._update_event_count_label()
        self._redraw()
        self.bad_epochs_changed.emit(sorted(bad))

    def _undo_bad_epochs(self) -> None:
        if self._bad_undo:
            self._set_bad_epochs(self._bad_undo.pop(), undoable=False)

    def reset_bad_epochs(self) -> None:
        """Forget the bad-epoch marks and what could be undone, e.g. when a
        new run of epochs starts. Not announced: the marks were on epochs
        that are gone.

        Thread-safe, like :meth:`push`: done in the main thread, in order
        with the data and triggers pushed before it.

        .. versionadded:: 1.4.0
        """
        self._pending.append(("reset_bad", None))

    def _show_channel_location(self, ch_name: str) -> None:
        if self._info is None:
            self._status.showMessage(f"No Info — cannot show position for {ch_name}")
            return
        try:
            import matplotlib.pyplot as plt
            import mne

            fig = mne.viz.plot_sensors(
                self._info,
                show_names=True,
                title=f"Sensor position — {ch_name}",
                show=False,
            )
            for ax in fig.axes:
                for txt in ax.texts:
                    if txt.get_text() == ch_name:
                        txt.set_color("#cc0000")
                        txt.set_fontsize(10)
                        txt.set_fontweight("bold")
            plt.show(block=False)
        except Exception as exc:
            self._status.showMessage(f"Could not show sensor position: {exc}")

    # Callbacks — playback / display

    def _toggle_pause(self, checked: bool) -> None:
        self._paused = checked
        self._btn_pause.setText("▶  Resume" if checked else "⏸  Pause")

    def _clear(self) -> None:
        self._pending.clear()
        self._buf[:] = 0.0
        self._triggers.clear()
        for item in self._epoch_overlay_items:  # forgetting them left them drawn
            self._pi.removeItem(item)
        self._epoch_overlay_items.clear()
        # The bad-epoch marks stay, and the epoch ids go on counting, so that
        # a later epoch is not taken for one marked before.
        self._visible_epoch_spans.clear()
        self._total_pushed = 0
        self._redraw()

    def _screenshot(self) -> None:
        from qtpy.QtWidgets import QFileDialog

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        default = str(Path.home() / f"epoch_plot_{ts}.png")
        path, _ = QFileDialog.getSaveFileName(self, "Save Screenshot", default, "PNG Image (*.png)")
        if not path:
            return
        exp = pg.exporters.ImageExporter(self._glw.scene())
        exp.parameters()["width"] = 1920
        exp.export(path)

    def _scale_up(self) -> None:
        self._scale *= 2.0
        self._scale_lbl.setText(self._fmt_scale())
        self._redraw()

    def _scale_down(self) -> None:
        self._scale /= 2.0
        self._scale_lbl.setText(self._fmt_scale())
        self._redraw()

    def _change_time_window(self, idx: int) -> None:
        secs = float(self._cmb_tw.itemData(idx))
        self._time_window = secs
        n_pts = max(int(self._sfreq * secs), 30)
        self._time_axis = np.linspace(0.0, secs, n_pts)
        self._buf = np.zeros((self._n_ch, n_pts))
        # _total_pushed intentionally kept — triggers remain valid relative to stream
        self._pi.setXRange(0.0, secs, padding=0.01)

    def _apply_epoch_window(self) -> None:
        self._tmin = self._tmin_spin.value()
        self._tmax = self._tmax_spin.value()
        self._epoch_lbl.setText(f"Window: {self._tmin:.2f} → {self._tmax:.2f} s")
        self._redraw()

    def _set_show_epoch_region(self, on: bool) -> None:
        self._show_epoch_region = on
        self._redraw()

    def _set_show_epoch_bounds(self, on: bool) -> None:
        self._show_epoch_bounds = on
        self._redraw()

    def _clear_triggers(self) -> None:
        self._triggers.clear()  # the bad-epoch marks stay: see _clear
        self._event_count_lbl.setText("No triggers received")
        self._event_count_lbl.setStyleSheet("color:#505070; font-size:10px;")
        self._redraw()

    def _clear_bad_epochs(self) -> None:
        self._set_bad_epochs(set())

    def _update_event_count_label(self) -> None:
        n_t = len(self._triggers)
        # Those of the triggers shown: marks outlive a cleared display.
        n_bad = sum(1 for _, _, eid in self._triggers if eid in self._bad_epoch_ids)
        if n_t == 0:
            self._event_count_lbl.setText("No triggers received")
            self._event_count_lbl.setStyleSheet("color:#505070; font-size:10px;")
            return
        text = f"{n_t} trigger{'s' if n_t != 1 else ''} received"
        if n_bad:
            text += f"  ✕ {n_bad} bad"
        self._event_count_lbl.setText(text)
        self._event_count_lbl.setStyleSheet("color:#80d8ff; font-size:10px;")

    # Epoch overlay rendering

    #: Bad-epoch overlay colour (red) — overrides the per-code colour so a
    #: rejected epoch is unmistakable regardless of its event code.
    _BAD_EPOCH_COLOR = "#ff5252"

    def _redraw_epoch_overlays(self) -> None:
        for item in self._epoch_overlay_items:
            self._pi.removeItem(item)
        self._epoch_overlay_items.clear()
        self._visible_epoch_spans.clear()

        if not self._triggers:
            return

        buf_size = self._buf.shape[1]
        buf_start = self._total_pushed - buf_size  # absolute sample of leftmost buf column
        dash_style = Qt.PenStyle.DashLine

        for trig_abs, code, epoch_id in self._triggers:
            # x coordinate of the trigger (t=0) in the current view
            x0 = (trig_abs - buf_start) / self._sfreq
            # Accept if the epoch window overlaps the visible range
            x_lo = x0 + self._tmin
            x_hi = x0 + self._tmax
            if x_hi < 0 or x_lo > self._time_window:
                continue

            is_bad = epoch_id in self._bad_epoch_ids
            color = self._BAD_EPOCH_COLOR if is_bad else self._trigger_color(code)
            self._visible_epoch_spans.append((epoch_id, x_lo, x_hi))

            trig_line = pg.InfiniteLine(
                pos=x0,
                angle=90,
                pen=pg.mkPen(color=color, width=3 if is_bad else 2),
            )
            self._pi.addItem(trig_line)
            self._epoch_overlay_items.append(trig_line)

            if self._show_epoch_region:
                r, g, b = self._hex_to_rgb(color)
                region = pg.LinearRegionItem(
                    values=(x_lo, x_hi),
                    brush=pg.mkBrush(r, g, b, 70 if is_bad else 30),
                    movable=False,
                    pen=pg.mkPen(color=color, width=1) if is_bad else pg.mkPen(None),
                )
                self._pi.addItem(region)
                self._epoch_overlay_items.append(region)

            if self._show_epoch_bounds:
                for x_bnd in (x_lo, x_hi):
                    if 0 <= x_bnd <= self._time_window:
                        bnd_line = pg.InfiniteLine(
                            pos=x_bnd,
                            angle=90,
                            pen=pg.mkPen(color=color, width=1, style=dash_style),
                        )
                        self._pi.addItem(bnd_line)
                        self._epoch_overlay_items.append(bnd_line)

    @staticmethod
    def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
        h = hex_color.lstrip("#")
        return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)

    def _plot_px(self) -> int:
        """The plot area's width in device pixels: one decimation bin each."""
        px = self._pi.getViewBox().width() * self._glw.devicePixelRatioF()
        return max(int(px), 100)  # before the first layout the width is 0

    def _on_plot_resized(self) -> None:
        # Redrawn at the new width now, not at the next push: a paused viewer
        # would otherwise stay at its old, coarser decimation.
        if self._plot_px() != getattr(self, "_drawn_px", None):
            self._redraw()

    def _redraw(self) -> None:
        end = min(self._page_start + self._n_shown, self._n_ch)
        visible = list(range(self._page_start, end))
        n_actual = len(visible)
        gain = 1.0 / (self._scale + 1e-300)

        # Two points per device pixel, as RawPlot does: every sample of the
        # scrolling buffer was stroked, several per pixel column.
        self._drawn_px = self._plot_px()
        x, block = peak_decimate(self._time_axis, self._buf[visible], self._drawn_px)
        for vis_idx, ch_idx in enumerate(visible):
            color = self._ch_colors[ch_idx]
            self._curves[vis_idx].setPen(pg.mkPen(color=color, width=1))
            offset = float(n_actual - 1 - vis_idx)
            self._curves[vis_idx].setData(x, offset + block[vis_idx] * gain)

        for vis_idx in range(n_actual, self._n_shown):
            self._curves[vis_idx].setData([], [])

        self._redraw_epoch_overlays()

    # Public interface

    @property
    def bad_epoch_ids(self) -> list[int]:
        """Sorted list of epoch ids marked bad by clicking their span."""
        return sorted(self._bad_epoch_ids)

    def is_epoch_bad(self, epoch_id: int) -> bool:
        """Whether ``epoch_id`` has been marked bad.

        Parameters
        ----------
        epoch_id : int
            Epoch id: the ``epoch_id`` given to :meth:`push_trigger`, or by
            default the one after the highest so far, from 0.
        """
        return epoch_id in self._bad_epoch_ids

    def push(self, data: np.ndarray) -> None:
        """Enqueue a raw data chunk for display.

        Thread-safe: may be called from any thread.  The data is written into
        the circular buffer and rendered by the main-thread timer at ~30 Hz.

        Parameters
        ----------
        data : ndarray, shape (n_channels, n_samples)
            New samples, a row per channel of ``ch_names``, in SI units
            (volts, teslas). Dropped while paused.
        """
        if self._paused:
            return
        self._pending.append(("data", data.copy()))

    def push_trigger(self, code: int = 1, epoch_id: int | None = None) -> None:
        """Enqueue a trigger event at the current stream position.

        Thread-safe: may be called from any thread.  The trigger is placed
        after all data chunks already in the queue, so the sample index is
        computed correctly in the main thread.

        Parameters
        ----------
        code : int, default 1
            Integer event code matched against :attr:`event_id`.  No-op when
            paused, like :meth:`push`: the data it marks is not kept either.
        epoch_id : int | None
            The id its epoch is marked bad under (:attr:`bad_epoch_ids`). By
            default the next in push order, from 0. Pass the epoch's index in
            an :class:`~mne_rt.RTEpochs` (``n_accepted - 1`` in its
            ``on_trial``), so that the ids match its
            :meth:`~mne_rt.RTEpochs.set_bad_epochs` even if some triggers
            were not pushed here, e.g. while paused.

            .. versionadded:: 1.4.0
        """
        if self._paused:
            return
        self._pending.append(("trigger", (code, epoch_id)))

    def _process_pending(self) -> None:
        """Drain the pending queue and redraw — called in the main thread at 30 Hz."""
        if not self._pending:
            return
        changed = False
        while self._pending:
            kind, payload = self._pending.popleft()
            if kind == "data":
                n = payload.shape[1]
                # Not `buf[:, -n:]` for these two: -0 selects the whole buffer,
                # and a chunk longer than the buffer does not fit in it.
                if n == 0:
                    continue
                if n >= self._buf.shape[1]:
                    self._buf[:] = payload[:, -self._buf.shape[1] :]
                else:
                    self._buf = np.roll(self._buf, -n, axis=1)
                    self._buf[:, -n:] = payload
                self._total_pushed += n
                changed = True
            elif kind == "reset_bad":
                self._bad_epoch_ids = set()
                self._bad_undo.clear()
                self._btn_undo_bad.setEnabled(False)
                self._update_event_count_label()
                changed = True
            else:  # trigger
                code, epoch_id = payload
                if epoch_id is None:
                    epoch_id = self._next_epoch_id
                self._next_epoch_id = max(self._next_epoch_id, epoch_id + 1)
                self._triggers.append((self._total_pushed, code, epoch_id))
                self._update_event_count_label()
                changed = True
        if changed:
            end = min(self._page_start + self._n_shown, self._n_ch)
            self._status.showMessage(
                f"Streaming  —  ch {self._page_start + 1}–{end} of {self._n_ch}"
                f"  |  triggers: {len(self._triggers)}"
            )
            self._redraw()

    def closeEvent(self, event) -> None:
        self._render_timer.stop()
        super().closeEvent(event)
