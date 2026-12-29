"""The experimenter's window during a session.

Classes
-------
OperatorPanel
    Session state and clock, feedback and reward rate, markers, each channel's
    signal quality, and the controls: pause feedback, mark an event, add a
    note, end the session.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np
from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtGui import QKeySequence, QShortcut
from qtpy.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from mne_rt._logging import set_log_level
from mne_rt.viz import _panel, _theme
from mne_rt.viz._layout import fit_to_screen
from mne_rt.viz._sensor_selector import SensorSelector, sensor_positions

#: Signal quality per channel, as :meth:`OperatorPanel.update` takes it.
GOOD, FLAT, NOISY = 0, 1, 2
_QUALITY_COLORS = {GOOD: _panel.GOOD, FLAT: _panel.FLAT, NOISY: _panel.NOISY}
_RECENT = 30  # windows the reward rate and the bad channels are taken over


def _clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


class OperatorPanel(QMainWindow):
    """The experimenter's window during a session, beside the viewers.

    It shows the session's clock and state, each feedback signal with its
    threshold and recent reward rate, the markers received, and each channel's
    signal quality on a scalp map; its controls pause and resume the feedback,
    mark an event, add a note and end the session. It only reports what is
    asked through its signals: :meth:`~mne_rt.RTStream.record_main` acts on
    them and saves the marks and notes.

    Parameters
    ----------
    ch_names : list of str
        The analysed channels, in the order of the quality :meth:`update` gets.
    info : mne.Info | None
        Their positions for the scalp map; ``None`` places 10-20 names on a
        standard montage.
    duration : float
        The session's planned length in seconds.
    modalities : list of str
        The feedback signals, in the order :meth:`update` gets their values.
    marks : sequence of str
        Labels for one-click marks, also on the keys ``1`` to ``9``.
    verbose : bool | str | int | None, default None
        Verbosity level. See :func:`~mne_rt.set_log_level`.

    See Also
    --------
    mne_rt.RTStream.operator_events : What a session saves from it.
    mne_rt.viz.NFPlot : The feedback values, for the participant's display.

    Notes
    -----
    Shortcuts: ``P`` pauses or resumes the feedback, ``M`` marks an event with
    the label typed, ``1`` to ``9`` with the preset labels. Ending the session
    takes a second click within three seconds.

    Examples
    --------
    A session opens it with ``viewers=["operator"]`` and saves what is done
    in it in :attr:`~mne_rt.RTStream.operator_events`:

    >>> nf.record_main(
    ...     duration=300, modality="sensor_power", viewers=["nf", "operator"],
    ...     viewer_options={"operator": {"marks": ["blink", "movement"]}},
    ... )
    >>> nf.operator_events  # [(time, kind, text), ...]

    On its own, its signals tell what the operator did:

    >>> from qtpy.QtWidgets import QApplication
    >>> app = QApplication.instance() or QApplication([])
    >>> info = mne.create_info(["Fz", "Cz", "Pz", "Oz"], 250.0, "eeg")
    >>> info.set_montage("standard_1020")
    >>> panel = OperatorPanel(
    ...     info.ch_names, info, duration=300.0, modalities=["sensor_power"]
    ... )
    >>> panel.show()
    >>> panel.markRequested.connect(print)  # "blink", ...
    >>> panel.update(elapsed=12.0, n_windows=120, values=[2.1e-12], thresholds=[1.8e-12])

    .. versionadded:: 1.4.0
    """

    #: Emitted when the window is closed, *before* Qt tears down the widget.
    closed = Signal()
    #: Emitted with ``True`` to pause the feedback, ``False`` to resume it.
    pauseToggled = Signal(bool)
    #: Emitted with the mark's label.
    markRequested = Signal(str)
    #: Emitted with a note's text.
    noteAdded = Signal(str)
    #: Emitted when the session is to end now.
    endRequested = Signal()

    def __init__(
        self,
        ch_names: list[str],
        info=None,
        *,
        duration: float,
        modalities: list[str],
        marks: tuple = ("blink", "movement", "talking"),
        verbose=None,
    ) -> None:
        set_log_level(verbose)
        super().__init__()
        self._ch_names = list(ch_names)
        self._duration = float(duration)
        self._modalities = list(modalities)
        self._marks = [str(m) for m in marks][:9]
        self._paused = False
        self._ended = False
        self._elapsed = 0.0
        self._paused_for = 0.0
        self._paused_since: Optional[float] = None
        self._recent_quality: deque = deque(maxlen=_RECENT)
        self._build_ui(info)
        self.setWindowTitle("MNE-RT — Operator")
        fit_to_screen(self, 940, 640)

    # What the session reports

    def update(
        self,
        *,
        elapsed: float,
        n_windows: int,
        values: Optional[list] = None,
        thresholds: Optional[list] = None,
        rewards: Optional[dict] = None,
        n_markers: int = 0,
        condition: Optional[str] = None,
        quality: Optional[np.ndarray] = None,
    ) -> None:
        """Show the session's state.

        Parameters
        ----------
        elapsed : float
            Seconds since the session started.
        n_windows : int
            Windows analysed so far.
        values, thresholds : list | None
            Each modality's latest value and its protocol's threshold (``None``
            without a protocol), in the order of ``modalities``.
        rewards : dict | None
            Each modality's reward per window its protocol judged (``> 0``
            rewarded): a window it did not judge is left out, not 0.
        n_markers : int
            Markers received so far.
        condition : str | None
            The condition of the latest window.
        quality : ndarray of int | None
            Each channel's quality in the latest window: ``GOOD``, ``FLAT`` or
            ``NOISY``.
        """
        self._elapsed = float(elapsed)
        self._clock.setText(_clock(elapsed))
        self._remaining.setText(
            f"of {_clock(self._duration)} · {_clock(self._duration - elapsed)} left"
        )
        self._progress.setValue(int(min(1.0, elapsed / max(self._duration, 1e-9)) * 1000))
        paused_for = self._paused_for + (
            elapsed - self._paused_since if self._paused_since is not None else 0.0
        )
        self._paused_total.setText(_clock(paused_for))
        self._windows.setText(str(n_windows))
        for k, m in enumerate(self._modalities):
            val_lbl, thr_lbl, rate_lbl = self._rows[m]
            v = values[k] if values is not None and k < len(values) else None
            val_lbl.setText("—" if v is None or not np.isfinite(v) else f"{v:.3g}")
            t = thresholds[k] if thresholds is not None and k < len(thresholds) else None
            thr_lbl.setText("—" if t is None else f"{t:.3g}")
            r = (rewards or {}).get(m)
            if r:
                rate = 100 * np.mean(np.asarray(r[-_RECENT:], dtype=float) > 0)
                rate_lbl.setText(f"{rate:.0f} %")
                self._rate_bars[m].setValue(int(rate))
            else:
                rate_lbl.setText("—")
                self._rate_bars[m].setValue(0)
        self._markers.setText(str(n_markers))
        self._condition.setText(condition if condition is not None else "—")
        if quality is not None and len(quality) == len(self._ch_names):
            self._show_quality(np.asarray(quality, dtype=int))

    def _show_quality(self, q: np.ndarray) -> None:
        self._recent_quality.append(q)
        self._quality.set_colors(
            {ch: _QUALITY_COLORS.get(int(v), _panel.DIM) for ch, v in zip(self._ch_names, q)}
        )
        self._quality_text.setText(
            " · ".join(
                f"<span style='color:{_QUALITY_COLORS[k]}'>{name} {int(np.sum(q == k))}</span>"
                for k, name in ((GOOD, "good"), (FLAT, "flat"), (NOISY, "noisy"))
            )
        )
        # The channels to fix: bad in most of the recent windows, not in one.
        bad = np.mean(np.stack(self._recent_quality) != GOOD, axis=0)
        worst = [(self._ch_names[i], bad[i]) for i in np.argsort(-bad) if bad[i] >= 0.5]
        self._often_bad.setText(
            ", ".join(f"{ch} {100 * f:.0f} %" for ch, f in worst[:8])
            + (f" and {len(worst) - 8} more" if len(worst) > 8 else "")
            if worst
            else "none"
        )

    def set_ended(self) -> None:
        """Show the session as over and disable the controls."""
        self._ended = True
        self._set_state("Ended", _panel.DIM)
        self._end_btn.setText("Session ended")
        for w in (
            self._pause_btn,
            self._mark_btn,
            self._note_btn,
            self._end_btn,
            *self._preset_btns,
        ):
            w.setEnabled(False)

    # Controls

    def _set_state(self, text: str, color: str) -> None:
        self._state.setText(text)
        self._state.setStyleSheet(
            f"color:{_panel.BG}; background-color:{color}; border-radius:10px;"
            "padding:2px 12px; font-weight:bold;"
        )

    def _log(self, text: str) -> None:
        self._history.addItem(f"{_clock(self._elapsed)}  {text}")
        self._history.scrollToBottom()

    def _toggle_pause(self) -> None:
        if self._ended:
            return
        self._paused = not self._paused
        if self._paused:
            self._paused_since = self._elapsed
        elif self._paused_since is not None:
            self._paused_for += self._elapsed - self._paused_since
            self._paused_since = None
        self._pause_btn.setText("Resume feedback  (P)" if self._paused else "Pause feedback  (P)")
        self._pause_btn.setStyleSheet(
            f"color:{_QUALITY_COLORS[FLAT]}; border:1px solid {_QUALITY_COLORS[FLAT]};"
            if self._paused
            else ""
        )
        if self._paused:
            self._set_state("Paused", _QUALITY_COLORS[FLAT])
        else:
            self._set_state("Running", _QUALITY_COLORS[GOOD])
        self._log("Feedback paused" if self._paused else "Feedback resumed")
        self.pauseToggled.emit(self._paused)

    def _mark(self, label: Optional[str] = None) -> None:
        if self._ended:
            return
        label = (label if isinstance(label, str) else self._mark_label.text()).strip() or "mark"
        self._log(f"Mark: {label}")
        self.markRequested.emit(label)

    def _note(self) -> None:
        text = self._note_edit.text().strip()
        if self._ended or not text:
            return
        self._note_edit.clear()
        self._log(f"Note: {text}")
        self.noteAdded.emit(text)

    def _end(self) -> None:
        if self._ended:
            return
        if not self._end_armed:
            # A second click to end: one by mistake would cut a session short.
            self._end_armed = True
            self._end_btn.setText("Click again to end")
            QTimer.singleShot(3000, self._disarm_end)
            return
        self._log("Session ended by the operator")
        self.endRequested.emit()
        self.set_ended()

    def _disarm_end(self) -> None:
        self._end_armed = False
        if not self._ended:
            self._end_btn.setText("End session")

    def _set_on_top(self, on: bool) -> None:
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, bool(on))
        self.show()

    # Layout

    def _tile(self, parent, key: str, value: str):
        """A small card: a value over its name."""
        w = QFrame(parent)
        w.setObjectName("tile")
        lay = QVBoxLayout(w)
        lay.setContentsMargins(10, 6, 10, 6)
        lay.setSpacing(0)
        val = QLabel(value, w)
        val.setStyleSheet(
            f"color:{_panel.VALUE}; font-size:17px; font-weight:bold; border:none;"
            "background:transparent;"
        )
        lay.addWidget(val)
        name = QLabel(key, w)
        name.setStyleSheet(
            f"color:{_panel.HINT}; font-size:10px; border:none; background:transparent;"
        )
        lay.addWidget(name)
        return w, val

    def _build_ui(self, info) -> None:
        self.setStyleSheet(
            _panel.QSS
            + f"""
            QFrame#tile {{ background-color: #16213e; border: 1px solid {_panel.BORDER};
                           border-radius: 6px; }}
            QProgressBar {{ background-color: #16213e; border: none; border-radius: 3px; }}
            QProgressBar::chunk {{ background-color: {_panel.ACCENT}; border-radius: 3px; }}
            QListWidget {{ background-color: #12122a; border: 1px solid {_panel.BORDER};
                           border-radius: 4px; color: {_panel.TEXT}; font-size: 11px; }}
            """
        )
        central = QWidget(self)
        cols = QHBoxLayout(central)
        cols.setContentsMargins(10, 10, 10, 10)
        cols.setSpacing(10)
        self.setCentralWidget(central)
        left, right = QVBoxLayout(), QVBoxLayout()
        cols.addLayout(left, stretch=3)
        cols.addLayout(right, stretch=2)

        # Session: state, clock, progress, counts
        box = _panel.group(left, "Session")
        r = QHBoxLayout()
        self._clock = QLabel("00:00", central)
        self._clock.setStyleSheet(f"color:{_panel.VALUE}; font-size:30px; font-weight:bold;")
        r.addWidget(self._clock)
        self._remaining = QLabel(f"of {_clock(self._duration)}", central)
        self._remaining.setStyleSheet(f"color:{_panel.HINT}; font-size:11px;")
        r.addWidget(self._remaining, alignment=Qt.AlignmentFlag.AlignBottom)
        r.addStretch(1)
        self._state = QLabel(central)
        self._set_state("Running", _QUALITY_COLORS[GOOD])
        r.addWidget(self._state, alignment=Qt.AlignmentFlag.AlignVCenter)
        box.addLayout(r)
        self._progress = QProgressBar(central)
        self._progress.setRange(0, 1000)
        self._progress.setTextVisible(False)
        self._progress.setFixedHeight(6)
        box.addWidget(self._progress)
        tiles = QHBoxLayout()
        tiles.setSpacing(6)
        for key, attr, start in (
            ("windows", "_windows", "0"),
            ("markers", "_markers", "0"),
            ("condition", "_condition", "—"),
            ("paused for", "_paused_total", "00:00"),
        ):
            w, val = self._tile(central, key, start)
            setattr(self, attr, val)
            tiles.addWidget(w)
        box.addLayout(tiles)

        # Feedback: one row per signal
        box = _panel.group(left, "Feedback")
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        for j, head in enumerate(("", "value", "threshold", f"rewarded, last {_RECENT}", "")):
            h = QLabel(head, central)
            h.setStyleSheet(f"color:{_panel.HINT}; font-size:10px;")
            grid.addWidget(h, 0, j)
        self._rows: dict[str, tuple] = {}
        self._rate_bars: dict[str, QProgressBar] = {}
        for i, m in enumerate(self._modalities, start=1):
            grid.addWidget(_panel.elided_label(m, central), i, 0)
            labels = tuple(_panel.value_label("—", central) for _ in range(3))
            for j, lbl in enumerate(labels, start=1):
                grid.addWidget(lbl, i, j)
            bar = QProgressBar(central)
            bar.setRange(0, 100)
            bar.setTextVisible(False)
            bar.setFixedSize(80, 6)
            grid.addWidget(bar, i, 4)
            self._rows[m] = labels
            self._rate_bars[m] = bar
        grid.setColumnStretch(0, 1)
        box.addLayout(grid)

        box = _panel.group(left, "Controls")
        self._pause_btn = QPushButton("Pause feedback  (P)", central)
        self._pause_btn.setMinimumHeight(30)
        self._pause_btn.setToolTip("Withhold the feedback; windows are still recorded.")
        self._pause_btn.clicked.connect(self._toggle_pause)
        box.addWidget(self._pause_btn)
        row = QHBoxLayout()
        self._preset_btns: list[QPushButton] = []
        for k, label in enumerate(self._marks, start=1):
            b = QPushButton(f"{label}  ({k})", central)
            b.setToolTip(f"{k}: mark '{label}' now.")
            b.clicked.connect(lambda _=False, lab=label: self._mark(lab))
            row.addWidget(b)
            self._preset_btns.append(b)
        box.addLayout(row)
        row = QHBoxLayout()
        self._mark_label = QLineEdit("mark", central)
        self._mark_label.setToolTip("The label of a mark made with M or Mark event.")
        self._mark_label.returnPressed.connect(self._mark)
        self._mark_btn = QPushButton("Mark event  (M)", central)
        self._mark_btn.clicked.connect(lambda: self._mark())
        row.addWidget(self._mark_label, stretch=1)
        row.addWidget(self._mark_btn)
        box.addLayout(row)
        row = QHBoxLayout()
        self._note_edit = QLineEdit(central)
        self._note_edit.setPlaceholderText("Note, e.g. participant moved")
        self._note_edit.returnPressed.connect(self._note)
        self._note_btn = QPushButton("Add note", central)
        self._note_btn.clicked.connect(self._note)
        row.addWidget(self._note_edit, stretch=1)
        row.addWidget(self._note_btn)
        box.addLayout(row)
        row = QHBoxLayout()
        self._on_top = QCheckBox("Keep this window on top", central)
        self._on_top.toggled.connect(self._set_on_top)
        row.addWidget(self._on_top)
        row.addStretch(1)
        self._end_armed = False
        self._end_btn = QPushButton("End session", central)
        self._end_btn.setStyleSheet(
            f"color:{_QUALITY_COLORS[NOISY]}; border:1px solid {_QUALITY_COLORS[NOISY]};"
        )
        self._end_btn.setToolTip("Stops the session now and saves it; click twice.")
        self._end_btn.clicked.connect(self._end)
        row.addWidget(self._end_btn)
        box.addLayout(row)

        box = _panel.group(left, "Log")
        self._history = QListWidget(central)
        self._history.setMinimumHeight(90)
        box.addWidget(self._history)

        # Signal quality, on the panel's background
        box = _panel.group(right, "Signal quality")
        n = len(self._ch_names)
        self._quality = SensorSelector(
            self._ch_names,
            sensor_positions(self._ch_names, info),
            self._ch_names,
            max_selected=n,
            min_selected=n,  # all dots stay coloured: clicks change nothing
            size=300,
            background=_panel.BG,
            outline=_panel.BORDER,
            accent=_panel.DIM,
            hint="latest window · hover for the name",
            hint_color=_panel.HINT,
        )
        box.addWidget(self._quality, alignment=Qt.AlignmentFlag.AlignHCenter)
        self._quality_text = QLabel("—", central)
        self._quality_text.setTextFormat(Qt.TextFormat.RichText)
        self._quality_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        box.addWidget(self._quality_text)
        key = QLabel(f"Bad in most of the last {_RECENT} windows", central)
        key.setStyleSheet(f"color:{_panel.HINT}; font-size:10px;")
        box.addWidget(key)
        self._often_bad = QLabel("none", central)
        self._often_bad.setWordWrap(True)
        self._often_bad.setStyleSheet(f"color:{_QUALITY_COLORS[NOISY]};")
        box.addWidget(self._often_bad)
        right.addStretch(1)

        shortcuts = [("P", self._toggle_pause), ("M", lambda: self._mark())]
        shortcuts += [
            (str(k), lambda lab=label: self._mark(lab))
            for k, label in enumerate(self._marks, start=1)
        ]
        for key, slot in shortcuts:
            sc = QShortcut(QKeySequence(key), self)
            # Not while typing a note or a label.
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(slot)

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self.closed.emit()
        super().closeEvent(event)
