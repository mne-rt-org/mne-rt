"""Several runs of a session side by side, on one time axis."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np
import pyqtgraph as pg
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QMainWindow,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from mne_rt._logging import logger, set_log_level
from mne_rt.viz import _panel, _theme
from mne_rt.viz._labels import _label_for
from mne_rt.viz._layout import fit_to_screen
from mne_rt.viz.nf_plot import _COLORS
from mne_rt.viz.session_replay import (
    _STRIP_PX,
    SessionReplay,
    _condition_bars,
    _judged,
    _paused_spans,
    _reward_spans,
    _threshold_steps,
    _window_at,
)

_ALL = "all windows"


def _run_label(path: Optional[Path], k: int) -> str:
    """``run 2`` from ``..._run-02_beh.json``; else the file's stem, or ``#k``."""
    if path is None:
        return f"#{k + 1}"
    found = re.search(r"_run-(\d+)", path.name)
    if found:
        return f"run {int(found.group(1))}"
    return path.name[: -len("_beh.json")] if path.name.endswith("_beh.json") else path.stem


def _unique_labels(runs) -> None:
    """``run 1`` twice (two sessions' first runs) becomes their file names."""
    names = [r.label for r in runs]
    for r in runs:
        if names.count(r.label) > 1 and r._path is not None:
            r.label = (
                r._path.name[: -len("_beh.json")]
                if r._path.name.endswith("_beh.json")
                else r._path.stem
            )
    seen: dict[str, int] = {}
    for r in runs:  # the same file twice: numbered
        seen[r.label] = seen.get(r.label, 0) + 1
        if seen[r.label] > 1 or [x.label for x in runs].count(r.label) > 1:
            r.label = f"{r.label} ({seen[r.label]})"


class RunComparison(QMainWindow):
    """Several saved runs of a session, stacked on one time axis.

    Each run is a row: the chosen feature over the run's time, with the
    threshold each window was judged against, the rewarded windows and the
    conditions below it. The rows share the time axis (seconds from each run's
    start) and the feature's scale, and one cursor runs through all of them.
    Beside them, the reward rate of each run, over all its judged windows and
    in each condition.

    A click moves the cursor, the wheel zooms in time, and a double click on
    a run opens it in :class:`~mne_rt.viz.SessionReplay` at the cursor.

    Parameters
    ----------
    fnames : list of (path-like | dict)
        At least two sessions saved by :meth:`~mne_rt.RTStream.record_main`
        (their ``beh/<stem>_beh.json``), or their contents, in the order to
        compare them.
    labels : list of str | None
        Each run's name; ``None`` for ``run <n>`` from the file names.
    modality : str | None
        The feature shown; ``None`` for the first one the runs share.
    verbose : bool | str | int | None
        Control verbosity of the logging output.

    See Also
    --------
    mne_rt.viz.SessionReplay : One session, with its raw signal and notes.

    Notes
    -----
    .. versionadded:: 1.4.0
    """

    def __init__(
        self,
        fnames,
        *,
        labels: Optional[list[str]] = None,
        modality: Optional[str] = None,
        verbose=None,
    ) -> None:
        set_log_level(verbose)
        fnames = [fnames] if isinstance(fnames, (str, Path, dict)) else list(fnames)
        if len(fnames) < 2:
            raise ValueError(
                f"RunComparison compares at least two runs, got {len(fnames)}; "
                "SessionReplay replays one."
            )
        if labels is not None and len(labels) != len(fnames):
            raise ValueError(f"{len(labels)} labels for {len(fnames)} runs.")
        if labels is not None and len(set(map(str, labels))) != len(labels):
            raise ValueError(f"Each run needs its own label, got {list(labels)}.")
        runs = []
        for k, f in enumerate(fnames):
            path: Optional[Path] = None
            if isinstance(f, dict):
                payload = f
            else:
                path = Path(f)
                payload = json.loads(path.read_text())
            ns = SimpleNamespace()
            try:
                SessionReplay._load_session(ns, payload)
            except ValueError as err:
                raise ValueError(f"{path.name if path else f'Run {k + 1}'}: {err}") from None
            ns._path = path
            ns.label = str(labels[k]) if labels is not None else _run_label(path, k)
            runs.append(ns)
        if labels is None:
            _unique_labels(runs)
        mods = list(dict.fromkeys(m for r in runs for m in r._mods))
        shared = [m for m in mods if all(m in r._mods for r in runs)]
        modality = modality if modality is not None else (shared or mods)[0]
        if modality not in mods:
            raise ValueError(f"No run has the modality {modality!r}; they have {mods}.")
        super().__init__()
        self._runs = runs
        self._mods = mods
        self._modality = modality
        names = [c for r in runs for c in r._conditions if c is not None]
        conds = list(dict.fromkeys(names))
        self._cond_colors = {c: _theme.SERIES[k % len(_theme.SERIES)] for k, c in enumerate(conds)}
        self._t_min = min(r._t_min for r in runs)
        self._t_max = max(r._t_max for r in runs)
        self._t = self._t_min
        self._replays: list[SessionReplay] = []
        self._build_ui()
        self.setWindowTitle(f"MNE-RT — Runs compared ({len(runs)})")
        fit_to_screen(self, 1400, 860)
        self._draw()

    # What is compared

    @property
    def labels(self) -> list[str]:
        """The runs' names, in order."""
        return [r.label for r in self._runs]

    @property
    def modality(self) -> str:
        """The feature shown."""
        return self._modality

    def set_modality(self, modality: str) -> None:
        """Show ``modality`` in every run that has it."""
        if modality not in self._mods:
            raise ValueError(f"No run has the modality {modality!r}; they have {self._mods}.")
        self._modality = modality
        self._mod_box.blockSignals(True)
        self._mod_box.setCurrentIndex(self._mods.index(modality))
        self._mod_box.blockSignals(False)
        self._draw()

    def reward_rates(self, modality: Optional[str] = None) -> dict[str, dict[str, float]]:
        """Each run's reward rate, over its judged windows and in each condition.

        Parameters
        ----------
        modality : str | None
            The feature; ``None`` for the one shown.

        Returns
        -------
        rates : dict
            ``{label: {"all windows": rate, condition: rate, ...}}``, each from
            0 to 1 over the windows its protocol judged; NaN where a run has
            none (no protocol for the modality, or the condition not in it).
        """
        m = self._modality if modality is None else modality
        out = {}
        for run in self._runs:
            judged = _judged(run, m)
            rewarded = run._rewarded.get(m, np.zeros(judged.size, dtype=bool))
            conds = np.array(
                run._conditions[: judged.size] + [None] * (judged.size - len(run._conditions)),
                dtype=object,
            )
            rates = {_ALL: float(rewarded[judged].mean()) if judged.any() else np.nan}
            for cond in self._cond_colors:
                mask = judged & (conds == cond)
                rates[cond] = float(rewarded[mask].mean()) if mask.any() else np.nan
            out[run.label] = rates
        return out

    # Navigation

    @property
    def time(self) -> float:
        """The cursor's time, in seconds from each run's start."""
        return self._t

    def seek(self, t: float) -> None:
        """Move the cursor to ``t`` seconds in every run."""
        self._t = float(np.clip(t, self._t_min, self._t_max))
        for line in self._cursors:
            line.blockSignals(True)
            line.setPos(self._t)
            line.blockSignals(False)
        self._readout()

    def show_all(self) -> None:
        """Show the runs whole, after zooming in."""
        if self._rows:
            self._rows[0].setXRange(self._t_min, self._t_max, padding=0.01)

    def open_run(self, index: int) -> SessionReplay:
        """Open run ``index`` in :class:`~mne_rt.viz.SessionReplay`, at the cursor."""
        run = self._runs[index]
        if run._path is None:
            raise ValueError(f"{run.label} was given as a dict: open it with SessionReplay.")
        replay = SessionReplay(run._path)
        replay.seek(self._t)
        replay.show()
        self._replays.append(replay)  # kept: a window nobody holds is collected
        return replay

    # Drawing

    def _build_ui(self) -> None:
        self.setStyleSheet(_panel.QSS)
        central = QWidget(self)
        self.setCentralWidget(central)
        lay = QVBoxLayout(central)
        lay.setContentsMargins(6, 6, 6, 6)

        bar = QWidget(central)
        controls = QHBoxLayout(bar)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addWidget(_panel.key_label("Feature", bar))
        self._mod_box = QComboBox(bar)
        self._mod_box.addItems([_label_for(m) for m in self._mods])
        self._mod_box.setCurrentIndex(self._mods.index(self._modality))
        self._mod_box.currentIndexChanged.connect(lambda i: self.set_modality(self._mods[i]))
        self._mod_box.setEnabled(len(self._mods) > 1)
        controls.addWidget(self._mod_box)
        whole = QPushButton("Whole runs", bar)
        whole.clicked.connect(self.show_all)
        controls.addWidget(whole)
        controls.addStretch(1)
        lay.addWidget(bar)

        middle = QWidget(central)
        side_by_side = QHBoxLayout(middle)
        side_by_side.setContentsMargins(0, 0, 0, 0)
        self._view = pg.GraphicsLayoutWidget(middle)
        self._view.setBackground(_theme.BG)
        self._view.scene().sigMouseClicked.connect(self._clicked)
        side_by_side.addWidget(self._view, stretch=1)
        self._rates_view = pg.GraphicsLayoutWidget(middle)
        self._rates_view.setBackground(_theme.BG)
        self._rates_view.setFixedWidth(max(320, 90 + 60 * len(self._runs)))
        side_by_side.addWidget(self._rates_view)
        lay.addWidget(middle, stretch=1)
        self._rows: list = []
        self._cursors: list = []

    def _draw(self) -> None:
        self._view.clear()
        self._rows, self._cursors, self._run_of = [], [], {}
        px = _theme.pixel_ratio(self)
        m = self._modality
        color = _COLORS[self._mods.index(m) % len(_COLORS)]
        row = 0
        for k, run in enumerate(self._runs):
            last = k == len(self._runs) - 1
            if self._cond_colors:  # above its run: the last row keeps the time axis
                strip = self._view.addPlot(row=row, col=0)
                strip.hideAxis("bottom")
                left = strip.getAxis("left")
                left.setWidth(90)
                left.setStyle(showValues=False)
                left.setPen(pg.mkPen(None))
                strip.setYRange(0, 1, padding=0)
                self._view.ci.layout.setRowFixedHeight(row, _STRIP_PX * px)
                _condition_bars(strip, run, self._cond_colors)
                self._axis(strip, k)
                row += 1
            pi = self._view.addPlot(row=row, col=0)
            _theme.style_axes(pi, px, values=last)
            _theme.axis_label(pi, "left", run.label, color=_theme.LABEL_TEXT)
            pi.getAxis("left").setWidth(90)
            if last:
                _theme.axis_label(pi, "bottom", "Time in the run", units="s")
            else:
                pi.getAxis("bottom").setHeight(0)
            if m in run._values:
                _reward_spans(pi, run, m)
                _paused_spans(pi, run)
                _threshold_steps(pi, run, m, px)
                pi.plot(
                    run._win_t1, run._values[m], pen=pg.mkPen(color, width=2 * px), connect="finite"
                )
            else:
                text = pg.TextItem(
                    f"no {_label_for(m)} in this run", color=_theme.FG, anchor=(0.5, 0.5)
                )
                text.setPos(0.5 * (self._t_min + self._t_max), 0)
                pi.addItem(text)
            # One scale over every run's values and thresholds: the runs compare.
            pi.setYRange(*self._value_range(m), padding=0)
            self._axis(pi, k)
            row += 1
        self._draw_rates()
        self.seek(self._t)

    def _value_range(self, m: str) -> tuple[float, float]:
        parts = [r._values[m] for r in self._runs if m in r._values]
        parts += [r._thresholds[m] for r in self._runs if m in r._thresholds]
        v = np.concatenate(parts) if parts else np.zeros(0)
        v = v[np.isfinite(v)]
        if not v.size:
            return (-1.0, 1.0)
        lo, hi = float(v.min()), float(v.max())
        pad = 0.05 * (hi - lo) if hi > lo else max(abs(hi), 1.0) * 0.05
        return (lo - pad, hi + pad)

    def _axis(self, plot, run: int) -> None:
        """Time only, within the runs, all rows together; with the cursor."""
        plot.setMouseEnabled(x=True, y=False)
        plot.hideButtons()
        plot.getViewBox().setMenuEnabled(False)
        pad = 0.01 * (self._t_max - self._t_min)
        plot.setLimits(xMin=self._t_min - pad, xMax=self._t_max + pad, minXRange=1.0)
        plot.setXRange(self._t_min, self._t_max, padding=0.01)
        if self._rows:
            plot.setXLink(self._rows[0])
        self._rows.append(plot)
        self._run_of[plot] = run
        cursor = pg.InfiniteLine(self._t, movable=True, pen=pg.mkPen("#ffffff", width=2))
        cursor.sigPositionChanged.connect(lambda line: self.seek(line.value()))
        plot.addItem(cursor)
        self._cursors.append(cursor)

    def _draw_rates(self) -> None:
        """Each run's reward rate, overall and in each condition, as grouped bars."""
        self._rates_view.clear()
        px = _theme.pixel_ratio(self)
        pi = self._rates_view.addPlot(row=0, col=0)
        _theme.style_axes(pi, px)
        pi.setTitle("Reward rate (%)", color=_theme.LABEL_TEXT, size=f"{_theme.LABEL_PT}pt")
        pi.setMouseEnabled(x=False, y=False)
        pi.hideButtons()
        rates = self.reward_rates()
        groups = [_ALL, *self._cond_colors]
        colors = {
            _ALL: pg.mkColor(_theme.FG),
            **{c: pg.mkColor(v) for c, v in self._cond_colors.items()},
        }
        width = 0.8 / len(groups)
        if len(groups) > 1:  # bars named by condition
            pi.addLegend(offset=(5, 5), labelTextColor=_theme.TICK_TEXT)
        for g, group in enumerate(groups):
            x = np.arange(len(self._runs)) - 0.4 + width * (g + 0.5)
            h = np.array([100.0 * rates[r.label][group] for r in self._runs])
            if not np.isfinite(h).any():
                continue
            bars = pg.BarGraphItem(
                x=x[np.isfinite(h)],
                height=h[np.isfinite(h)],
                width=0.9 * width,
                brush=colors[group],
                pen=None,
                name=str(group),
            )
            pi.addItem(bars)
        pi.getAxis("bottom").setTicks([[(k, r.label) for k, r in enumerate(self._runs)]])
        pi.setXRange(-0.6, len(self._runs) - 0.4, padding=0)
        pi.setYRange(0, 100, padding=0.02)
        if self._modality not in {m for r in self._runs for m in r._rewarded}:
            text = pg.TextItem(
                "no protocol judged this feature", color=_theme.FG, anchor=(0.5, 0.5)
            )
            text.setPos(0.5 * (len(self._runs) - 1), 50)
            pi.addItem(text)

    def _readout(self) -> None:
        m = self._modality
        parts = [f"{self._t:.1f} s"]
        for run in self._runs:
            w = _window_at(run, self._t) if self._t <= run._t_max else None  # ended
            if w is None or m not in w["values"] or not np.isfinite(w["values"][m]):
                parts.append(f"{run.label}: —")
                continue
            text = f"{run.label}: {w['values'][m]:.4g}"
            if w["rewarded"].get(m):
                text += " rewarded"
            if w["condition"] is not None:
                text += f" ({w['condition']})"
            parts.append(text)
        self.statusBar().showMessage("  |  ".join(parts))

    def _clicked(self, event) -> None:
        """A click moves the cursor; a double click opens that run."""
        if event.button() != Qt.MouseButton.LeftButton:
            return
        pos = event.scenePos()
        for plot in self._rows:
            vb = plot.getViewBox()
            if not vb.sceneBoundingRect().contains(pos):
                continue
            self.seek(vb.mapSceneToView(pos).x())
            if event.double():
                k = self._run_of[plot]
                try:
                    self.open_run(k)
                except (OSError, ValueError) as err:
                    logger.warning("Could not open %s: %s", self._runs[k].label, err)
                    self.statusBar().showMessage(
                        f"Could not open {self._runs[k].label}: {err}", 10000
                    )
            return
