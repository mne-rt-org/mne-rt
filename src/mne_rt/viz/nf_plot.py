"""Real-time neurofeedback signal monitor.

Dark-themed scrolling window built on Qt (via qtpy) + pyqtgraph.

Classes
-------
NFPlot
    Scrolling multi-channel real-time NF signal monitor.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pyqtgraph as pg
import pyqtgraph.exporters
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from mne_rt._logging import logger
from mne_rt._naming import split_modality
from mne_rt.viz import _panel, _theme
from mne_rt.viz._labels import _LABELS, _UNITS, _label_for, _unit_for  # noqa: F401
from mne_rt.viz._layout import fit_to_screen

# Constants

_COLORS = [
    "#5DA5A4",  # teal
    "#FF6B6B",  # coral
    "#FFD93D",  # yellow
    "#6BCB77",  # green
    "#4D96FF",  # blue
    "#FF922B",  # orange
    "#CC5DE8",  # purple
    "#F8BBD9",  # pink
]


def _scale_for(scales: dict, mod: str) -> float:
    """Display scale for a modality, falling back to its base modality.

    Membership is tested rather than using ``.get(...) or``, so a deliberate
    ``0.0`` is not silently replaced by the fallback.
    """
    if mod in scales:
        return scales[mod]
    base = split_modality(mod)[0]
    return scales[base] if base in scales else 1.0


_TIME_WINDOW_OPTIONS = [5, 10, 20, 30, 60]

_THRESHOLD_COLOR = "#FFB454"  # warm gold, distinct from the _COLORS trace palette

_REWARD_COLOR = (40, 235, 100)  # vivid, high-visibility green -- unmistakable at a glance
_REWARD_ALPHA = 31  # 0-255 (~0.12 opacity); light wash, trace/grid read clearly through it
_RATE_SPAN = 30.0  # seconds: the history's rolling reward rate
_PAST_RUN_COLOR = "#5a5a80"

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
QComboBox QAbstractItemView {
    background-color: #16213e;
    color: #d0d0e8;
    selection-background-color: #0f3460;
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
"""


class NFPlot(QMainWindow):
    """Scrolling real-time neurofeedback signal monitor.

    Displays one colour-coded trace per active NF modality in a dark-themed
    :class:`pyqtgraph.PlotWidget`.  Designed to be driven by
    :meth:`~mne_rt.RTStream.record_main` via :meth:`push`.

    Parameters
    ----------
    modalities : list of str
        Names of the active NF modalities, one scrolling trace each. A
        modality MNE-RT knows is labelled by its readable name, any other by
        the name given.
    scales_dict : dict[str, float]
        Mapping from modality name to its physical display scale.  The raw
        NF value is divided by this scale before plotting so that all
        traces occupy a similar vertical range.
    sfreq : float
        Nominal update rate in Hz.  Used to size the ring buffer.
    time_window : float, default 30.0
        Visible time range in seconds at startup (can be changed at runtime
        from the control panel).
    display_smoothing : float, default 0.3
        How much of each new value the traces take, from 0 to 1: each trace
        is a moving average, ``a * new + (1 - a) * previous``. 1 draws the
        values as they come; smaller is smoother. Only the traces are
        smoothed, not the values, thresholds or rewards.
    verbose : bool | str | None, default None
        Verbosity level. See :func:`~mne_rt.set_log_level`.
    combined : str | None, default None
        The modality that combines the others (``record_main``'s
        ``combined_name``). Its row then shows, behind its trace, each other
        modality's part of it, passed to :meth:`push` as ``parts``: stacked
        bands in that modality's colour, positive parts up from zero and
        negative ones down, so that the trace is their net. A part no
        modality accounts for (a linear model's intercept) is grey.

        .. versionadded:: 1.4.0
    units : dict | None, default None
        Unit shown after each modality's value, by name, for units that
        depend on the modality's parameters; others use the modality's own.
    past_runs : list of dict | None, default None
        Earlier runs for the history's runs plot, oldest first, each
        ``{"label": str, "reward_rate": {modality: float}}`` with rates from
        0 to 1, as in :attr:`mne_rt.RTStream.run_history`.

        .. versionadded:: 1.4.0

    See Also
    --------
    mne_rt.viz.BrainPlot : 3D brain activation display.
    mne_rt.viz.RawPlot : Scrolling raw M/EEG channel viewer.
    mne_rt.RTStream.record_main : Drives both plots from the NF loop.

    Notes
    -----
    The control panel (right sidebar) provides:

    * **Playback** — pause/resume, clear buffer, screenshot.
    * **Display** — time-window selector, grid toggle, threshold-line
      toggle, reward-zone toggle, the combiner's parts (with
      ``combined``), the history and its modality, auto-range.
    * **Channel Scales** — per-modality amplitude scaling with ``+`` / ``−``
      buttons and a live ``×N`` readout.

    Each subplot can show a dashed horizontal **threshold line** marking the
    reward boundary of the protocol driving that modality (fixed or
    adaptive), passed per-update via the ``thresholds`` argument of
    :meth:`push`.  A modality with no associated protocol, or one whose
    protocol has no single-level threshold (e.g.
    :class:`~mne_rt.protocols.LinearTrendProtocol`), simply shows no line.

    Each subplot can also show a translucent green **reward span** behind
    the trace, scrolling in lock-step with it, marking windows where the
    driving protocol currently rewards the subject — passed per-update via
    the ``rewards`` argument of :meth:`push`. A modality with no driving
    protocol simply shows no span.

    Status bar shows the latest value — and, when available, the current
    threshold — for every active modality, prefixed with 🟢 during reward.

    Under the traces, the **history** of one modality with a protocol (chosen
    in the panel) over the whole session, from :meth:`add_window`: its reward
    rate over the last 30 s and since the start, its threshold, and the
    reward rate of this run next to the earlier ones (``past_runs``). It
    shows once a window has been evaluated by a protocol; windows that were
    not (feedback paused, outside the gate) do not count.

    Examples
    --------
    Minimal offline usage:

    >>> app = QApplication([])
    >>> plot = NFPlot(["sensor_power"], {"sensor_power": 1e-12}, sfreq=100)
    >>> plot.show()
    >>> plot.push([3.2e-13], thresholds=[2.0e-13], rewards=[True])
    >>> app.exec()

    .. versionadded:: 1.0.0
    """

    #: Emitted when the window is closed, *before* Qt tears down the widget.
    #: :meth:`~mne_rt.RTStream.record_main` connects this to stop pumping
    #: new data into a closed window while other plot windows stay open.
    closed = Signal()

    def __init__(
        self,
        modalities: list[str],
        scales_dict: dict[str, float],
        sfreq: float,
        time_window: float = 30.0,
        display_smoothing: float = 0.3,
        verbose=None,
        combined: Optional[str] = None,
        units: Optional[dict[str, str]] = None,
        past_runs: Optional[list[dict]] = None,
    ) -> None:
        from mne_rt._logging import set_log_level

        set_log_level(verbose)
        super().__init__()
        if combined is not None and combined not in modalities:
            raise ValueError(f"combined={combined!r} is not one of the modalities {modalities}")
        self._mods = modalities
        self._units = [(units or {}).get(m, _unit_for(m)) for m in modalities]
        self._scales = scales_dict
        self._sfreq = sfreq
        self._time_window = time_window
        self._n = len(modalities)
        self._channel_scales = [1.0] * self._n
        self._manual_y = [False] * self._n  # set by a ×/÷ scale click
        self._paused = False
        self._display_alpha = float(np.clip(display_smoothing, 0.0, 1.0))
        self._ema = np.zeros(self._n)
        self._ema_started = np.zeros(self._n, dtype=bool)
        self._show_threshold = True
        self._threshold_active = [False] * self._n
        self._show_reward = True
        self._reward_active = [False] * self._n

        # The session's history, one entry per window from add_window().
        self._past_runs = list(past_runs or [])
        self._hist_t: list[float] = []
        self._hist_rwd: list[list[float]] = [[] for _ in modalities]  # 1, 0, or NaN
        self._hist_thr: list[list[float]] = [[] for _ in modalities]
        self._hist_idx: Optional[int] = None  # the modality shown
        self._hist_t0: Optional[float] = None

        # Data buffers — 30 fps × time_window gives real-time resolution
        n_pts = max(int(sfreq * time_window), 30)
        self._time_axis = np.linspace(0.0, time_window, n_pts)
        self._buf = np.zeros((self._n, n_pts))
        self._reward_buf = np.zeros((self._n, n_pts), dtype=np.uint8)

        # The combined row's parts: one per other modality, and what none of
        # them accounts for, last. Scaled and smoothed as the trace is.
        self._combined_idx = None if combined is None else modalities.index(combined)
        self._part_idx = [i for i, m in enumerate(modalities) if m != combined]
        self._show_parts = True
        self._parts_buf = np.full((len(self._part_idx) + 1, n_pts), np.nan)
        self._parts_ema = np.zeros(len(self._part_idx) + 1)  # the parts, then "other"
        self._parts_started = False
        self._parts_seen = False  # none yet: nothing to draw (a geometric mean)
        self._stacks = None  # _part_stacks(), once per push
        self._other_shown = False

        pg.setConfigOptions(antialias=True, foreground="#c0c0d8", background="#0d0d1a")
        self._build_ui()
        self.setWindowTitle("MNE-RT — NF Signal")
        # One geometry per number of rows: the height grows with them.
        fit_to_screen(self, 1440, max(500, 200 + self._n * 150), key=f"NFPlot/{self._n}")

    # UI construction

    def _build_ui(self) -> None:
        self.setStyleSheet(_QSS)

        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 4, 8)
        root.setSpacing(6)

        self._glw = self._build_plot_widget()
        left = QVBoxLayout()
        left.setSpacing(4)
        left.addWidget(self._glw, stretch=1)
        self._hist_w = self._build_history()
        left.addWidget(self._hist_w)
        root.addLayout(left, stretch=5)
        # Shown over the traces while the operator has paused the feedback.
        self._pause_banner = QLabel("Feedback paused", self._glw)
        self._pause_banner.setStyleSheet(
            "background-color: rgba(26, 26, 46, 220); color: #ffb74d; font-size: 22px;"
            "font-weight: bold; padding: 10px 24px; border: 1px solid #ffb74d;"
            "border-radius: 8px;"
        )
        self._pause_banner.hide()
        root.addWidget(self._build_control_panel(), stretch=0)

        self._status = self.statusBar()
        self._status.showMessage("Waiting for data …")

    def _build_plot_widget(self) -> pg.GraphicsLayoutWidget:
        glw = pg.GraphicsLayoutWidget()
        glw.setBackground(_theme.BG)
        # Pens sized for the screen: a 2 px trace kept its weight on HiDPI.
        px = _theme.pixel_ratio(self)

        self._plots: list[pg.PlotItem] = []
        self._curves: list[pg.PlotDataItem] = []
        self._threshold_lines: list[pg.InfiniteLine] = []
        # Per-modality pool of reusable reward-span regions (grown lazily
        # in _update_reward_regions as concurrent on-segments require).
        self._reward_regions: list[list[pg.LinearRegionItem]] = []

        for i, mod in enumerate(self._mods):
            color = _COLORS[i % len(_COLORS)]
            is_bottom = i == self._n - 1

            pi = glw.addPlot(row=i, col=0)
            self._apply_grid_style(pi)
            pi.setMouseEnabled(x=False, y=False)

            self._reward_regions.append([])

            # Label the left axis with the modality name in its colour
            _theme.axis_label(pi, "left", _label_for(mod), color=color)
            pi.getAxis("left").setWidth(110)

            # Only the bottom plot shows the time axis label and tick values
            _theme.style_axes(pi, px, values=is_bottom)
            if is_bottom:
                _theme.axis_label(pi, "bottom", "Time", units="s")
            else:
                pi.getAxis("bottom").setHeight(0)

            # Fine time-axis ticks so minor grid lines appear
            self._apply_x_tick_spacing(pi, self._time_window)

            pi.addItem(pg.InfiniteLine(pos=0, angle=0, pen=pg.mkPen("#252545", width=1)))

            # Threshold line, hidden until push() gives a value. push() sets the label:
            # InfiniteLine's "{value}" would show the normalised position.
            thr_pen = pg.mkPen(_THRESHOLD_COLOR, width=2 * px)
            # Explicit dashes: Qt's default DashLine can look solid when thin.
            thr_pen.setDashPattern([8, 6])
            thr_line = pg.InfiniteLine(
                pos=0,
                angle=0,
                movable=False,
                pen=thr_pen,
                label="thr",
                labelOpts={
                    "color": _THRESHOLD_COLOR,
                    "position": 0.97,
                    "fill": (13, 13, 26, 180),
                },
            )
            thr_line.setVisible(False)
            pi.addItem(thr_line)
            self._threshold_lines.append(thr_line)

            if i == self._combined_idx:
                self._build_part_bands(pi)

            curve = pi.plot(
                self._time_axis,
                self._buf[i],
                pen=pg.mkPen(color=color, width=2 * px),
                antialias=True,
            )
            self._curves.append(curve)

            pi.setXRange(0.0, self._time_window, padding=0.01)
            pi.setYRange(-0.1, 0.1, padding=0)  # followed by _follow_y from the first push

            if i > 0:
                pi.setXLink(self._plots[0])

            self._plots.append(pi)

        self._glw = glw
        return glw

    def _build_history(self) -> pg.GraphicsLayoutWidget:
        """Three plots under the traces: reward rate, threshold and runs.
        Hidden until a window has been evaluated by a protocol."""
        w = pg.GraphicsLayoutWidget()
        w.setBackground(_theme.BG)
        w.setFixedHeight(190)
        px = _theme.pixel_ratio(self)
        r, g, b = _REWARD_COLOR

        self._rate_plot = w.addPlot(row=0, col=0)
        self._thr_plot = w.addPlot(row=0, col=1)
        self._runs_plot = w.addPlot(row=0, col=2)
        for pi in (self._rate_plot, self._thr_plot, self._runs_plot):
            _theme.style_axes(pi, px)
            self._apply_grid_style(pi)
            pi.setMouseEnabled(x=False, y=False)
            pi.hideButtons()
            pi.getAxis("left").setWidth(70 if pi is self._thr_plot else 44)
        for pi in (self._rate_plot, self._thr_plot):
            _theme.axis_label(pi, "bottom", "Session", units="min")
        # Titles, not axis labels: a 190 px strip is too short for a label with
        # its unit along the axis.
        self._set_title(self._rate_plot, "Reward rate (%)")
        self._set_title(self._runs_plot, "Reward rate per run (%)")
        self._rate_plot.setYRange(0, 100, padding=0.05)
        self._rate_curve = self._rate_plot.plot(pen=pg.mkPen((r, g, b), width=2 * px))
        total_pen = pg.mkPen((r, g, b, 150), width=1.5 * px)
        total_pen.setDashPattern([6, 4])
        self._rate_total = pg.InfiniteLine(
            angle=0,
            pen=total_pen,
            label="session {value:.0f} %",
            labelOpts={"color": (r, g, b), "position": 0.18, "fill": (13, 13, 26, 180)},
        )
        self._rate_plot.addItem(self._rate_total)
        self._thr_curve = self._thr_plot.plot(
            pen=pg.mkPen(_THRESHOLD_COLOR, width=2 * px), connect="finite"
        )
        self._runs_plot.setYRange(0, 100, padding=0.05)
        self._runs_bars = pg.BarGraphItem(x=[], height=[], width=0.6)
        self._runs_plot.addItem(self._runs_bars)
        w.ci.layout.setColumnStretchFactor(0, 3)
        w.ci.layout.setColumnStretchFactor(1, 3)
        w.ci.layout.setColumnStretchFactor(2, 2)
        w.setVisible(False)
        return w

    def add_window(
        self,
        rewards: list[Optional[bool]],
        thresholds: Optional[list[Optional[float]]] = None,
        t: Optional[float] = None,
    ) -> None:
        """Add one analysed window to the session's history.

        Called once per window, unlike :meth:`push`, which redraws the traces
        many times per window. Recorded while the display is paused, too.

        .. versionadded:: 1.4.0

        Parameters
        ----------
        rewards : list of (bool or None)
            Whether each modality's protocol rewarded this window, in the
            order of ``modalities``; ``None`` where it was not evaluated (no
            protocol, feedback paused, outside the gate).
        thresholds : list of (float or None) | None
            Each modality's threshold for this window, in its units.
        t : float | None
            The window's time in seconds on any clock; ``None`` uses the
            time of the call.
        """
        import time

        if t is None:
            t = time.monotonic()
        if self._hist_t0 is None:
            self._hist_t0 = float(t)
        self._hist_t.append(float(t) - self._hist_t0)
        thresholds = thresholds if thresholds is not None else [None] * self._n
        for i in range(self._n):
            rwd = rewards[i] if i < len(rewards) else None
            self._hist_rwd[i].append(np.nan if rwd is None else float(bool(rwd)))
            thr = thresholds[i] if i < len(thresholds) else None
            self._hist_thr[i].append(np.nan if thr is None else float(thr))
            if self._hist_idx is None and rwd is not None:
                self._cmb_hist.setCurrentIndex(i)  # the first modality a protocol drives
        if self._hist_idx is not None:
            if not self._hist_w.isVisible() and self._chk_hist.isChecked():
                self._hist_w.setVisible(True)
            self._update_history()

    def history(self, modality: Optional[str] = None) -> dict:
        """The session's history of a modality, as drawn.

        .. versionadded:: 1.4.0

        Parameters
        ----------
        modality : str | None
            One of ``modalities``; ``None`` for the one shown.

        Returns
        -------
        history : dict
            ``"t"`` (minutes from the first window), ``"rate"`` (percent of
            rewarded windows over the last 30 s, NaN before any was
            evaluated), ``"session_rate"`` (percent, since the start) and
            ``"threshold"`` (per window, NaN where none).
        """
        i = self._hist_idx if modality is None else self._mods.index(modality)
        t = np.asarray(self._hist_t, dtype=float)
        if i is None or not t.size:
            return {
                "t": t / 60.0,
                "rate": t * np.nan,
                "session_rate": np.nan,
                "threshold": t * np.nan,
            }
        rwd = np.asarray(self._hist_rwd[i], dtype=float)
        seen = np.isfinite(rwd)
        n_seen = np.cumsum(seen)
        n_won = np.cumsum(np.where(seen, rwd, 0.0))
        start = np.searchsorted(t, t - _RATE_SPAN, side="right") - 1  # last one before the span
        before_seen = np.where(start >= 0, n_seen[np.maximum(start, 0)], 0)
        before_won = np.where(start >= 0, n_won[np.maximum(start, 0)], 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            rate = 100.0 * (n_won - before_won) / (n_seen - before_seen)
        total = 100.0 * n_won[-1] / n_seen[-1] if n_seen[-1] else np.nan
        return {
            "t": t / 60.0,
            "rate": rate,
            "session_rate": total,
            "threshold": np.asarray(self._hist_thr[i], dtype=float),
        }

    def _update_history(self) -> None:
        if self._hist_idx is None or not self._hist_w.isVisible():
            return
        h = self.history()
        self._rate_curve.setData(h["t"], h["rate"], connect="finite")
        if np.isfinite(h["session_rate"]):
            self._rate_total.setPos(h["session_rate"])
        self._rate_total.setVisible(bool(np.isfinite(h["session_rate"])))
        self._thr_curve.setData(h["t"], h["threshold"])
        t_max = max(1.0, float(h["t"][-1]) if h["t"].size else 1.0)
        for pi in (self._rate_plot, self._thr_plot):
            pi.setXRange(0, t_max, padding=0.02)
        unit = self._units[self._hist_idx]
        self._set_title(self._thr_plot, f"Threshold ({unit})" if unit else "Threshold")
        # This run beside the earlier ones of this modality.
        mod = self._mods[self._hist_idx]
        runs = [
            (str(run.get("label", k + 1)), 100.0 * run["reward_rate"][mod])
            for k, run in enumerate(self._past_runs)
            if mod in run.get("reward_rate", {}) and np.isfinite(run["reward_rate"][mod])
        ]
        runs.append(("this run", h["session_rate"]))
        heights = [0.0 if not np.isfinite(v) else v for _, v in runs]
        r, g, b = _REWARD_COLOR
        brushes = [pg.mkBrush(_PAST_RUN_COLOR)] * (len(runs) - 1) + [pg.mkBrush(r, g, b, 200)]
        self._runs_bars.setOpts(
            x=np.arange(len(runs)),
            height=heights,
            width=0.6,
            brushes=brushes,
            pens=[None] * len(runs),
        )
        self._runs_plot.getAxis("bottom").setTicks(
            [[(k, label) for k, (label, _) in enumerate(runs)]]
        )
        self._runs_plot.setXRange(-0.6, len(runs) - 0.4, padding=0)

    @staticmethod
    def _set_title(pi: pg.PlotItem, text: str) -> None:
        pi.setTitle(text, color=_theme.LABEL_TEXT, size=f"{_theme.LABEL_PT}pt")

    def _set_history_modality(self, index: int) -> None:
        self._hist_idx = index if index >= 0 else None
        self._update_history()

    def _set_history_visible(self, on: bool) -> None:
        self._hist_w.setVisible(bool(on) and self._hist_idx is not None)
        self._update_history()

    def _build_part_bands(self, pi: pg.PlotItem) -> None:
        """Stacked bands behind the combined trace, one pair (above and below
        zero) per part, each between two invisible curves."""
        self._part_curves: list[list[pg.PlotCurveItem]] = []
        self._part_fills: list[pg.FillBetweenItem] = []
        colors = [_COLORS[i % len(_COLORS)] for i in self._part_idx] + [_theme.PART_OTHER]
        # No legend: it covered the data, and the colours are those of the
        # modalities' rows and labels above.
        for color in colors:
            curves = [pg.PlotCurveItem(pen=pg.mkPen(None)) for _ in range(4)]
            brush = pg.mkBrush(
                pg.mkColor(color).red(),
                pg.mkColor(color).green(),
                pg.mkColor(color).blue(),
                _theme.PART_ALPHA,
            )
            for lo, hi in ((curves[0], curves[1]), (curves[2], curves[3])):
                fill = pg.FillBetweenItem(lo, hi, brush=brush)
                fill.setZValue(-5)  # behind the trace and the threshold line
                pi.addItem(fill)
                self._part_fills.append(fill)
            self._part_curves.append(curves)

    def _set_parts_visible(self, visible: bool) -> None:
        self._show_parts = visible
        if self._combined_idx is None:
            return
        for fill in self._part_fills:
            fill.setVisible(visible)
        self._update_parts()  # as they are now, not as when they were hidden
        self._follow_y(self._combined_idx, force=not self._manual_y[self._combined_idx])

    def _part_stacks(self) -> tuple[np.ndarray, np.ndarray]:
        """Each part's band bounds: positive parts stacked up from zero,
        negative ones down. Shape (n_parts, 4, n_pts): lo, hi above zero, then
        lo, hi below. A window without parts is drawn as none."""
        parts = np.nan_to_num(self._parts_buf, nan=0.0)
        pos = np.clip(parts, 0.0, None)
        neg = np.clip(parts, None, 0.0)
        pos_hi = np.cumsum(pos, axis=0)
        neg_lo = np.cumsum(neg, axis=0)
        return np.stack([pos_hi - pos, pos_hi, neg_lo, neg_lo - neg], axis=1), parts

    def _update_parts(self) -> None:
        """Recompute the stacks, once, and redraw the bands if shown."""
        if self._combined_idx is None:
            return
        self._stacks = self._part_stacks()[0] if self._parts_seen else None
        if not self._show_parts or self._stacks is None:
            return
        for curves, band in zip(self._part_curves, self._stacks):
            for k, (curve, y) in enumerate(zip(curves, band)):
                # Each fill follows both its curves: the first of a pair set
                # silently, the fill's path is rebuilt once, on the second.
                curve.blockSignals(k % 2 == 0)
                curve.setData(self._time_axis, y)
                curve.blockSignals(False)

    def showEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        # Measured once shown: before, the stylesheet's fonts are not applied
        # to the panel yet, and its rows measure narrower than they are.
        self._fit_panel()
        super().showEvent(event)

    def _fit_panel(self) -> None:
        """Wide enough for the panel's widest row in this platform's fonts and
        style: on Windows it needs 260 px where macOS needs 230."""
        scroll = self._panel_scroll
        need = (
            scroll.widget().minimumSizeHint().width()
            + scroll.verticalScrollBar().sizeHint().width()  # shown on a short window
            + 2 * scroll.frameWidth()
        )
        scroll.setFixedWidth(max(230, need))  # 230 as RawPlot's, at least

    def _build_control_panel(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(230)  # widened when shown, if its rows need more
        self._panel_scroll = scroll
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(8)
        layout.setContentsMargins(6, 6, 6, 6)

        layout.addWidget(self._grp_playback())
        layout.addWidget(self._grp_display())
        layout.addWidget(self._grp_channels())
        layout.addStretch()

        scroll.setWidget(panel)
        return scroll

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

    def _grp_display(self) -> QGroupBox:
        grp = QGroupBox("Display")
        lay = QVBoxLayout(grp)

        row = QHBoxLayout()
        row.addWidget(QLabel("Time window:"))
        self._cmb_tw = QComboBox()
        for secs in _TIME_WINDOW_OPTIONS:
            self._cmb_tw.addItem(f"{secs} s", secs)
        best = min(_TIME_WINDOW_OPTIONS, key=lambda s: abs(s - self._time_window))
        self._cmb_tw.setCurrentIndex(_TIME_WINDOW_OPTIONS.index(best))
        self._cmb_tw.currentIndexChanged.connect(self._change_time_window)
        row.addWidget(self._cmb_tw)
        lay.addLayout(row)

        chk = QCheckBox("Show grid")
        chk.setChecked(True)
        chk.toggled.connect(self._set_grid)
        lay.addWidget(chk)

        chk_thr = QCheckBox("Show threshold")
        chk_thr.setChecked(True)
        chk_thr.setToolTip(
            "Dashed line marking the reward threshold of the protocol\n"
            "driving each modality (fixed or adaptive)."
        )
        chk_thr.toggled.connect(self._set_threshold_visible)
        lay.addWidget(chk_thr)

        # Reward-span toggle, with a small colour-swatch legend
        rwd_row = QHBoxLayout()
        rwd_row.setSpacing(4)
        chk_rwd = QCheckBox("Show reward zones")
        chk_rwd.setChecked(True)
        chk_rwd.setToolTip(
            "Translucent green span marking windows where the subject\n"
            "is currently being rewarded by the driving protocol."
        )
        chk_rwd.toggled.connect(self._set_reward_visible)
        rwd_row.addWidget(chk_rwd)
        swatch = QLabel("●")
        r, g, b = _REWARD_COLOR
        swatch.setStyleSheet(f"color: rgb({r},{g},{b}); font-size: 13px;")
        swatch.setToolTip("Reward-on colour")
        rwd_row.addWidget(swatch)
        lay.addLayout(rwd_row)

        if self._combined_idx is not None:
            chk_parts = QCheckBox("Show combiner parts")
            chk_parts.setChecked(True)
            chk_parts.setToolTip(
                "Behind the combined trace, each modality's part of it, in that\n"
                "modality's colour (its row's), positive parts stacked up from\n"
                "zero and negative ones down: the trace is their net. Grey: a\n"
                "part no modality accounts for, such as a model's intercept."
            )
            chk_parts.toggled.connect(self._set_parts_visible)
            lay.addWidget(chk_parts)

        self._chk_hist = QCheckBox("Show history")
        self._chk_hist.setChecked(True)
        self._chk_hist.setToolTip(
            "Under the traces, for one modality: its reward rate over the last\n"
            "30 s and since the start, its threshold over the session, and\n"
            "this run's reward rate next to the earlier runs'."
        )
        self._chk_hist.toggled.connect(self._set_history_visible)
        lay.addWidget(self._chk_hist)
        row = QHBoxLayout()
        row.addWidget(QLabel("History of:"))
        self._cmb_hist = QComboBox()
        for mod in self._mods:
            self._cmb_hist.addItem(_label_for(mod))
        self._cmb_hist.setCurrentIndex(-1)
        self._cmb_hist.currentIndexChanged.connect(self._set_history_modality)
        row.addWidget(self._cmb_hist)
        lay.addLayout(row)

        btn_ar = QPushButton("⤢  Auto-range")
        btn_ar.clicked.connect(self._auto_range)
        lay.addWidget(btn_ar)

        return grp

    def _grp_channels(self) -> QGroupBox:
        grp = QGroupBox("Channel Scales")
        lay = QVBoxLayout(grp)
        lay.setSpacing(4)
        self._scale_labels: list[QLabel] = []

        for i, mod in enumerate(self._mods):
            color = _COLORS[i % len(_COLORS)]
            row = QHBoxLayout()
            row.setSpacing(3)

            lbl = _panel.elided_label(_label_for(mod))
            lbl.setStyleSheet(f"color: {color}; font-weight: bold;")

            scale_lbl = QLabel("×1.0")
            scale_lbl.setFixedWidth(38)
            scale_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
            scale_lbl.setStyleSheet("color: #707090; font-size: 10px;")
            self._scale_labels.append(scale_lbl)

            btn_up = QPushButton("+")
            btn_dn = QPushButton("−")
            for btn in (btn_up, btn_dn):
                btn.setFixedSize(22, 22)
                # The panel's 10 px padding left no room for the glyph.
                btn.setStyleSheet("padding: 0px;")

            btn_up.clicked.connect(lambda _, idx=i: self._scale_up(idx))
            btn_dn.clicked.connect(lambda _, idx=i: self._scale_down(idx))

            row.addWidget(lbl)
            row.addWidget(scale_lbl)
            row.addWidget(btn_up)
            row.addWidget(btn_dn)
            lay.addLayout(row)

        return grp

    # Callbacks

    @staticmethod
    def _apply_x_tick_spacing(pi: pg.PlotItem, secs: float) -> None:
        """Set major/minor X tick spacing so the grid is dense but readable."""
        if secs <= 5:
            major, minor = 1.0, 0.25
        elif secs <= 10:
            major, minor = 2.0, 0.5
        elif secs <= 20:
            major, minor = 5.0, 1.0
        elif secs <= 30:
            major, minor = 5.0, 1.0
        else:
            major, minor = 10.0, 2.0
        pi.getAxis("bottom").setTickSpacing(major=major, minor=minor)

    def _apply_grid_style(self, pi: pg.PlotItem) -> None:
        """The grid, in the axes' tick pen (the theme's)."""
        self.__dict__.setdefault("_grids", {})[pi] = _theme.show_grid(pi, alpha=0.3)

    def _set_grid(self, checked: bool) -> None:
        for pi in self._plots:
            self._grids[pi].setVisible(checked)

    def _set_threshold_visible(self, checked: bool) -> None:
        """Toggle threshold-line visibility (only shown for active modalities)."""
        self._show_threshold = checked
        for i, line in enumerate(self._threshold_lines):
            line.setVisible(checked and self._threshold_active[i])

    def _set_reward_visible(self, checked: bool) -> None:
        """Toggle reward-span visibility (only shown for active modalities)."""
        self._show_reward = checked
        for i in range(self._n):
            self._update_reward_regions(i)

    def _toggle_pause(self, checked: bool) -> None:
        self._paused = checked
        self._btn_pause.setText("▶  Resume" if checked else "⏸  Pause")

    def _update_reward_regions(self, i: int) -> None:
        """Sync modality ``i``'s reward-span :class:`pyqtgraph.LinearRegionItem`
        pool to the contiguous "on" runs currently in ``self._reward_buf``.

        Reuses existing pooled regions (repositioning them) rather than
        recreating items every push, and hides any pooled regions beyond
        the number of runs currently needed.
        """
        buf = self._reward_buf[i]
        padded = np.concatenate(([0], buf.astype(int), [0]))
        edges = np.diff(padded)
        starts = np.flatnonzero(edges == 1)
        ends = np.flatnonzero(edges == -1)  # exclusive end index

        pool = self._reward_regions[i]
        show = self._show_reward and self._reward_active[i]
        for k, (s, e) in enumerate(zip(starts, ends)):
            t0 = self._time_axis[s]
            t1 = self._time_axis[min(e, len(self._time_axis) - 1)]
            if k < len(pool):
                region = pool[k]
            else:
                region = pg.LinearRegionItem(
                    brush=pg.mkBrush(*_REWARD_COLOR, _REWARD_ALPHA),
                    pen=pg.mkPen(None),
                    movable=False,
                )
                region.setZValue(-20)
                region.setAcceptHoverEvents(False)
                self._plots[i].addItem(region, ignoreBounds=True)
                pool.append(region)
            region.setRegion((t0, t1))
            region.setVisible(show)
        for k in range(len(starts), len(pool)):
            pool[k].setVisible(False)

    def _clear(self) -> None:
        self._buf[:] = 0.0
        self._reward_buf[:] = 0
        self._ema_started[:] = False
        self._parts_buf[:] = np.nan
        self._parts_started = False
        for i, curve in enumerate(self._curves):
            curve.setData(self._time_axis, self._buf[i])
            self._update_reward_regions(i)
        self._update_parts()

    def _screenshot(self) -> None:
        from qtpy.QtWidgets import QFileDialog

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        default = str(Path.home() / f"nf_plot_{ts}.png")
        path, _ = QFileDialog.getSaveFileName(self, "Save Screenshot", default, "PNG Image (*.png)")
        if not path:
            return
        exp = pg.exporters.ImageExporter(self._glw.scene())
        exp.parameters()["width"] = 1920
        exp.export(path)

    def _change_time_window(self, idx: int) -> None:
        secs = float(self._cmb_tw.itemData(idx))
        self._time_window = secs
        n_pts = max(int(self._sfreq * secs), 30)
        self._time_axis = np.linspace(0.0, secs, n_pts)
        self._buf = np.zeros((self._n, n_pts))
        self._reward_buf = np.zeros((self._n, n_pts), dtype=np.uint8)
        self._parts_buf = np.full((self._parts_buf.shape[0], n_pts), np.nan)
        self._update_parts()
        for i, pi in enumerate(self._plots):
            pi.setXRange(0.0, secs, padding=0.01)
            self._apply_x_tick_spacing(pi, secs)
            self._update_reward_regions(i)

    def _auto_range(self) -> None:
        """Fit every plot's y-range to its data now; they keep following it."""
        for i in range(self._n):
            self._manual_y[i] = False
            self._follow_y(i, force=True)

    def _y_bounds(self, i: int) -> tuple[float, float]:
        """What the y-range must show: the trace, the zero line and a shown threshold."""
        row = self._buf[i][np.isfinite(self._buf[i])]
        vals = [0.0, *((row.min(), row.max()) if row.size else ())]
        # So the threshold is not scrolled out of view when it sits outside the
        # trace's current span.
        if self._threshold_active[i] and self._show_threshold:
            vals.append(self._threshold_lines[i].value())
        if i == self._combined_idx and self._show_parts and self._stacks is not None:
            # The stacked parts too: the positive stack's top, the negative one's bottom.
            vals += [float(self._stacks[:, 1].max()), float(self._stacks[:, 2].min())]
        return float(min(vals)), float(max(vals))

    def _follow_y(self, i: int, force: bool = False) -> None:
        """Keep plot ``i``'s y-range on its data, rescaling only when needed.

        Not pyqtgraph's continuous auto-range: that moved the range on every
        frame, and each move rebuilt the axis ticks, labels and grid, half of a
        frame's cost. Here the range moves when the data leaves it or fills
        less than 1/2.5 of it, which also keeps the axis still to read.
        """
        if self._manual_y[i] and not force:
            return
        lo, hi = self._y_bounds(i)
        span = (hi - lo) or 1.0
        cur_lo, cur_hi = self._plots[i].viewRange()[1]
        if not force and cur_lo <= lo and hi <= cur_hi and (cur_hi - cur_lo) <= 2.5 * span:
            return
        pad = 0.1 * span
        self._plots[i].setYRange(lo - pad, hi + pad, padding=0)

    def _scale_up(self, idx: int) -> None:
        self._rescale(idx, 2.0)

    def _scale_down(self, idx: int) -> None:
        self._rescale(idx, 0.5)

    def _rescale(self, idx: int, factor: float) -> None:
        # The history and the threshold too, not only what arrives next: the
        # trace would otherwise jump by `factor` at the point of the click.
        self._channel_scales[idx] *= factor
        # The range stays put so the trace visibly grows or shrinks; following
        # would refit it to the same height. Auto-range resumes following.
        self._manual_y[idx] = True
        self._buf[idx] *= factor
        self._ema[idx] *= factor
        if idx == self._combined_idx:
            self._parts_buf *= factor
            self._parts_ema *= factor
            self._update_parts()
        if self._threshold_active[idx]:
            line = self._threshold_lines[idx]
            text = line.label.textItem.toPlainText()  # setPos resets it to "thr"
            line.setPos(line.value() * factor)
            line.label.setText(text)
        self._curves[idx].setData(self._time_axis, self._buf[idx])
        self._scale_labels[idx].setText(f"×{self._channel_scales[idx]:.3g}")

    # Public interface

    def push(
        self,
        new_vals: list[float],
        thresholds: Optional[list[Optional[float]]] = None,
        rewards: Optional[list[Optional[bool]]] = None,
        parts: Optional[list[float]] = None,
    ) -> None:
        """Append one new sample per modality and refresh all traces.

        This is the main update entry point, called at ~30 fps by the
        Qt pump timer inside :meth:`~mne_rt.RTStream.record_main`.

        Parameters
        ----------
        new_vals : list of float
            Latest NF value for each active modality, in the same order as
            the ``modalities`` list passed to :meth:`__init__`.
        thresholds : list of (float or None), optional
            Current reward-threshold value for each modality, in the same
            raw units as ``new_vals`` (i.e. **not** pre-normalised).  Omit
            entirely to leave threshold lines untouched; use ``None`` or
            ``nan`` for an individual entry to hide that modality's line
            (e.g. a modality with no protocol, or a protocol with no
            single-level threshold such as
            :class:`~mne_rt.protocols.LinearTrendProtocol`).  Typically
            sourced from a protocol's ``current_threshold`` property — see
            :meth:`~mne_rt.RTStream.record_main`.
        rewards : list of (bool or None), optional
            Whether the driving protocol is currently rewarding the subject
            for each modality, i.e. the ``crossed`` half of that protocol's
            ``evaluate()`` return value.  Rendered as a translucent green
            span behind the trace, scrolling in lock-step with it. Omit
            entirely to leave reward spans untouched; use ``None`` for an
            individual entry when the modality has no driving protocol.
        parts : list of float, optional
            With ``combined``: each other modality's part of the combined
            value, in the order of ``modalities`` (without the combined one),
            in the combined value's units, e.g. from
            :meth:`~mne_rt.combiners.FeatureCombiner.contributions`. ``None``
            (or a non-finite entry) when there are none for this sample.

            .. versionadded:: 1.4.0

        Notes
        -----
        The call is a no-op when the plot is paused (⏸ button pressed).
        Each value is normalised by its entry in ``scales_dict`` before
        being written into the ring buffer, so all traces share a common
        vertical scale.  Threshold values are normalised the same way so
        the dashed threshold line stays aligned with its trace, including
        after per-channel ``+`` / ``−`` scale adjustments.
        """
        if self._paused:
            return

        arr = np.asarray(new_vals, dtype=float)
        norm = np.array(
            [
                (arr[i] / (_scale_for(self._scales, self._mods[i]) + 1e-300))
                * self._channel_scales[i]
                for i in range(self._n)
            ]
        )

        raw_norm = norm.copy()  # before smoothing
        if self._display_alpha < 1.0:
            # A non-finite value is drawn as a gap and kept out of the average:
            # once in it, NaN stays there and the trace never comes back.
            a = self._display_alpha
            finite = np.isfinite(norm)
            first = finite & ~self._ema_started
            more = finite & self._ema_started
            self._ema[first] = norm[first]
            self._ema[more] = a * norm[more] + (1.0 - a) * self._ema[more]
            self._ema_started |= finite
            norm = np.where(finite, self._ema, np.nan)

        self._buf = np.roll(self._buf, -1, axis=1)
        self._buf[:, -1] = norm
        if self._combined_idx is not None:
            ci = self._combined_idx
            self._push_parts(parts, raw_norm[ci])

        self._reward_buf = np.roll(self._reward_buf, -1, axis=1)
        self._reward_buf[:, -1] = 0

        status_parts: list[str] = []
        for i, curve in enumerate(self._curves):
            curve.setData(self._time_axis, self._buf[i])
            val = arr[i]
            unit = self._units[i]
            part = f"{_label_for(self._mods[i])}: {val:.4g}" + (f" {unit}" if unit else "")

            if thresholds is not None:
                thr = thresholds[i]
                thr_f = None if thr is None else float(thr)
                line = self._threshold_lines[i]
                if thr_f is None or not np.isfinite(thr_f):
                    self._threshold_active[i] = False
                    line.setVisible(False)
                else:
                    thr_norm = (
                        thr_f / (_scale_for(self._scales, self._mods[i]) + 1e-300)
                    ) * self._channel_scales[i]
                    line.setPos(thr_norm)
                    # Overwrite the label: "{value}" would show the normalised position.
                    line.label.setText(f"thr {thr_f:.3g}{f' {unit}' if unit else ''}")
                    self._threshold_active[i] = True
                    line.setVisible(self._show_threshold)
                    part += f"  (thr {thr_f:.4g}{f' {unit}' if unit else ''})"

            if rewards is not None:
                rwd = rewards[i]
                if rwd is None:
                    self._reward_active[i] = False
                    self._update_reward_regions(i)
                else:
                    self._reward_buf[i, -1] = 1 if rwd else 0
                    self._reward_active[i] = True
                    self._update_reward_regions(i)
                    if rwd:
                        part = "🟢 " + part

            self._follow_y(i)
            status_parts.append(part)

        self._status.showMessage("  |  ".join(status_parts))

    def _push_parts(self, parts, combined_raw: float) -> None:
        """One sample of the combined row's parts, scaled and smoothed as its
        trace. What no modality accounts for ("other", an intercept) is taken
        before smoothing and smoothed with the parts: the trace starts
        smoothing before the parts arrive, so their remainder after smoothing
        would show that start as a part. Once smoothed in step, they add up to
        the trace again."""
        ci = self._combined_idx
        col = np.full(self._parts_buf.shape[0], np.nan)
        p = None if parts is None else np.asarray(parts, dtype=float)
        if p is None or p.shape != (len(self._part_idx),) or not np.all(np.isfinite(p)):
            self._parts_started = False  # after a gap, start afresh
        else:
            p = p / (_scale_for(self._scales, self._mods[ci]) + 1e-300) * self._channel_scales[ci]
            raw = np.append(p, combined_raw - p.sum())
            if not self._other_shown and abs(raw[-1]) > 1e-6 * (abs(combined_raw) + 1e-12):
                self._other_shown = True
                logger.debug("NFPlot: the combiner's parts leave a remainder, drawn grey.")
            if self._display_alpha < 1.0 and self._parts_started:
                a = self._display_alpha
                raw = a * raw + (1 - a) * self._parts_ema
            self._parts_ema = raw
            self._parts_started = True
            self._parts_seen = True
            col = raw
        self._parts_buf = np.roll(self._parts_buf, -1, axis=1)
        self._parts_buf[:, -1] = col
        self._update_parts()

    def set_feedback_paused(self, paused: bool) -> None:
        """Show, over the traces, that the feedback is paused, or hide it.

        :meth:`~mne_rt.RTStream.record_main` calls it when the
        :class:`~mne_rt.viz.OperatorPanel` pauses or resumes the feedback; the
        traces show a gap meanwhile.

        Parameters
        ----------
        paused : bool
            Whether the feedback is paused.

        Notes
        -----
        .. versionadded:: 1.4.0
        """
        self._pause_banner.setVisible(bool(paused))
        self._place_banner()

    def _place_banner(self) -> None:
        self._pause_banner.adjustSize()
        g = self._glw.geometry()
        self._pause_banner.move(
            (g.width() - self._pause_banner.width()) // 2,
            (g.height() - self._pause_banner.height()) // 2,
        )
        self._pause_banner.raise_()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        super().resizeEvent(event)
        if self._pause_banner.isVisible():
            self._place_banner()

    def closeEvent(self, event) -> None:
        self.closed.emit()
        super().closeEvent(event)
