"""The evoked responses of :class:`~mne_rt.RTEpochs` on the cortex, per condition.

Classes
-------
EvokedBrainPlot
    :class:`~mne_rt.viz.BrainPlot` for epochs: each condition's average, through
    an inverse operator, on fsaverage, at a time of the epoch chosen with a
    slider, and the time courses of the parcels clicked.
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional, Union

import numpy as np

from mne_rt._logging import logger, verbose
from mne_rt.viz import _panel, _theme
from mne_rt.viz._brain_data import N_ICO5, source_kernel
from mne_rt.viz.brain_plot import BrainPlot, _brighter

# How often the epochs given to update() are taken in, in the GUI thread.
_REFRESH_MS = 100
# Playing: this much of the epoch per frame, one frame every _PLAY_MS.
_PLAY_STEP_S = 0.005
_PLAY_MS = 40
# The colours' scale: this percentile of the vertices' values at the peak, so
# that a few vertices at the peak saturate rather than set it alone.
_SCALE_PERCENTILE = 99.5


class EvokedBrainPlot(BrainPlot):
    """The evoked response of each condition, on the cortex, as epochs arrive.

    Each condition's average over its epochs goes through an inverse operator,
    as :func:`mne.minimum_norm.apply_inverse` would take it (``pick_ori="normal"``),
    and is drawn on fsaverage at one time of the epoch, chosen with the panel's
    slider or played through. A parcel clicked on the brain shows its time
    course over the epoch, below it, for the condition shown or for all of
    them. It takes what the other epoch viewers take, so
    :class:`~mne_rt.RTEpochs` feeds it in the same way (see :meth:`update`).

    The inverse is turned into one matrix, from the channels to fsaverage's
    vertices, when the viewer opens (morphed there if the inverse is on another
    subject): each new epoch then costs one product with the condition's
    average. The values are exact, not approximated.

    Parameters
    ----------
    inverse_operator : mne.minimum_norm.InverseOperator
        On a surface source space, for the channels in ``ch_names`` (those it
        leaves out, e.g. bad ones, are ignored).
    ch_names : list of str
        The channels of the epochs, in their order.
    sfreq : float
        Their sampling rate, in Hz.
    tmin, tmax : float
        The epochs' start and end, in seconds from the event.
    event_id : dict of str to int
        The conditions, as :class:`~mne_rt.RTEpochs` has them.
    subjects_fs_dir : path-like
        A FreeSurfer subjects directory: its ``fsaverage`` is drawn, as by
        :class:`~mne_rt.viz.BrainPlot` (MNE's without one). With
        ``subjects_dir=None``, it must also hold the inverse's subject, to morph
        from.
    info : mne.Info | None, default None
        Not needed; taken, as the other epoch viewers take it.
    baseline : tuple | None, default (None, 0)
        The baseline the epochs were corrected with; not applied again.
    lambda2 : float, default 1/9
        The regularisation, as for :func:`~mne.minimum_norm.apply_inverse`.
    method : {"dSPM", "sLORETA", "eLORETA", "MNE"}, default "dSPM"
        The inverse method, applied to each condition's average.
    subjects_dir : path-like | None, default None
        Where the inverse's subject and ``fsaverage`` are, to morph from one to
        the other: ``subjects_fs_dir`` when ``None``. Not used for an inverse on
        fsaverage's ico-5 vertices.
    surf, cmap, window_size
        As for :class:`~mne_rt.viz.BrainPlot`.
    clim : tuple of float, default (0.3, 1.0)
        The colour range, as a fraction of the scale: the largest response
        across the conditions (see :attr:`scale`). Below the first value
        nothing is drawn.
    opacity : float, default 0.9
        Of the activity over the cortex.
    verbose : bool | str | None, default None
        Verbosity level. See :func:`~mne_rt.set_log_level`.

    See Also
    --------
    mne_rt.viz.BrainPlot : The live brain, from a continuous stream.
    mne_rt.viz.CompareEvoked : The conditions compared at a few channels.

    Notes
    -----
    The brain shows each vertex's magnitude, ``|value|``; with dSPM and
    sLORETA, it is the value for the condition's number of epochs (a sum of
    ``n`` epochs' noise shrinks as ``sqrt(n)``, as in MNE). The panel's colour
    scale is shared by the conditions, so that they compare.

    Examples
    --------
    Fed from an :class:`~mne_rt.RTEpochs`'s ``on_trial``, as the other
    epoch viewers are:

    >>> inv = mne.minimum_norm.read_inverse_operator("sub-01-inv.fif")
    >>> brain = EvokedBrainPlot(
    ...     inv, ch_names=ch_names, sfreq=1000, tmin=-0.1, tmax=0.5,
    ...     event_id={"left": 1, "right": 2},
    ...     subjects_fs_dir="/path/to/subjects",  # with fsaverage and sub-01
    ... )
    >>> rt.on_trial = lambda *_: brain.update(*rt.get_trials())  # less the bad ones
    >>> brain.set_condition("right")
    >>> brain.set_time(0.1)

    .. versionadded:: 1.4.0
    """

    _TITLE = "MNE-RT — Evoked Brain"
    _GEOMETRY_KEY = "EvokedBrainPlot"
    _KEYS_HINT = "Keys: 1-5 views · i/p/w/h/f surface · s screenshot · space play"

    def __init__(
        self,
        inverse_operator,
        *,
        ch_names: list[str],
        sfreq: float,
        tmin: float,
        tmax: float,
        event_id: dict[str, int],
        subjects_fs_dir: Union[str, Path],
        info=None,
        baseline: Optional[tuple] = (None, 0),
        lambda2: float = 1.0 / 9.0,
        method: str = "dSPM",
        subjects_dir: Union[str, Path, None] = None,
        surf: str = "inflated",
        cmap: str = "hot",
        clim: tuple[float, float] = (0.3, 1.0),
        opacity: float = 0.9,
        window_size: tuple[int, int] = (1600, 1000),
        verbose: Union[bool, str, None] = None,
    ) -> None:
        if not event_id:
            raise ValueError("event_id names no condition.")
        if tmax <= tmin:
            raise ValueError(f"tmax ({tmax}) must be after tmin ({tmin}).")
        self._ch_names = list(ch_names)
        self._sfreq = float(sfreq)
        self._tmin, self._tmax = float(tmin), float(tmax)
        self._conditions = list(event_id)
        self._method = method
        self.baseline = baseline

        logger.info("EvokedBrainPlot: the inverse as one matrix …")
        kernel, noise_normalized = source_kernel(
            inverse_operator,
            self._ch_names,
            lambda2=lambda2,
            method=method,
            subjects_dir=subjects_fs_dir if subjects_dir is None else subjects_dir,
        )
        # Only the vertices with a source: those without stay blank.
        self._valid = np.flatnonzero(~np.isnan(kernel).all(axis=1))
        self._kernel = kernel[self._valid]
        self._row = np.full(2 * N_ICO5, -1)  # display vertex → kernel row
        self._row[self._valid] = np.arange(len(self._valid))
        self._noise_normalized = noise_normalized
        # The response's power over the vertices at each time is ev' K'K ev:
        # with K'K once, finding a condition's peak costs no source estimate.
        self._gram = self._kernel.T @ self._kernel

        # Each condition's average and how many epochs went into it.
        self._evoked: dict[str, np.ndarray] = {}
        self._n: dict[str, int] = {}
        self._peak: dict[str, int] = {}
        self._cond_scale: dict[str, float] = {}
        self._condition = self._conditions[0]
        self._times: Optional[np.ndarray] = None
        self._t_idx = 0
        self._compare = False
        self._extra_curves: dict[tuple[int, str], object] = {}
        self._pending = None
        self._lock = threading.Lock()

        super().__init__(
            subjects_fs_dir,
            clim=clim,
            surf=surf,
            cmap=cmap,
            opacity=opacity,
            window_size=window_size,
            display_smoothing=1.0,  # a time of the epoch, not a stream to smooth
            threshold=clim[0],
            verbose=verbose,
        )
        self._band_box.hide()  # bands are the live view's
        self._reset_btn.hide()
        self._add_cursor()
        self._plotter.add_key_event("space", lambda: self.set_playing(not self.playing))

        from qtpy.QtCore import QTimer

        win = self._plotter.app_window
        self._refresh_timer = QTimer(win)  # stops with the window
        self._refresh_timer.setInterval(_REFRESH_MS)
        self._refresh_timer.timeout.connect(self._take_pending)
        self._refresh_timer.start()
        self._play_timer = QTimer(win)
        self._play_timer.setInterval(_PLAY_MS)
        self._play_timer.timeout.connect(self._play_step)
        self._show_frame()

    # The panel

    def _add_panel_groups(self, root, panel) -> None:
        from qtpy.QtWidgets import QCheckBox, QComboBox, QLabel, QPushButton

        def hint(text: str) -> QLabel:
            lbl = QLabel(text, panel)
            lbl.setWordWrap(True)
            lbl.setStyleSheet(f"color:{_panel.HINT}; font-size:10px;")
            return lbl

        lay = _panel.group(root, "Epochs")
        combo = self._cond_combo = QComboBox(panel)
        combo.addItems(self._conditions)
        combo.currentTextChanged.connect(self.set_condition)
        r, rl = _panel.row(panel)
        rl.addWidget(_panel.key_label("Condition", r))
        rl.addWidget(combo, 1)
        lay.addWidget(r)

        r, rl = _panel.row(panel)
        rl.addWidget(_panel.key_label("Time", r))
        self._time_lbl = _panel.value_label("–", r)
        rl.addWidget(self._time_lbl)
        lay.addWidget(r)
        self._time_slider = _panel.slider(panel, 0, 0, 0)
        self._time_slider.setEnabled(False)  # until the first epoch gives the times
        self._time_slider.valueChanged.connect(self._on_slider)
        lay.addWidget(self._time_slider)

        r, rl = _panel.row(panel)
        self._play_btn = QPushButton("Play", r)
        self._play_btn.setCheckable(True)
        self._play_btn.toggled.connect(self.set_playing)
        peak = QPushButton("Peak", r)
        peak.setToolTip("The time of the condition's largest response")
        peak.clicked.connect(self._go_to_peak)
        rl.addWidget(self._play_btn, 1)
        rl.addWidget(peak, 1)
        lay.addWidget(r)

        compare = QCheckBox("Compare conditions", panel)
        compare.setToolTip(
            "Every condition in the time courses: solid, the one shown; dashed and"
            " dotted, the others"
        )
        compare.toggled.connect(self.set_compare_conditions)
        lay.addWidget(compare)
        self._compare_box = compare
        self._epochs_lbl = hint("Waiting for epochs …")
        lay.addWidget(self._epochs_lbl)

    def _add_cursor(self) -> None:
        """The time shown, on the time courses: drag it to choose another."""
        import pyqtgraph as pg

        px = _theme.pixel_ratio(self._trace_plot.getViewWidget())
        self._cursor = pg.InfiniteLine(
            pos=0.0,
            angle=90,
            movable=True,
            pen=pg.mkPen(_panel.ACCENT, width=1.5 * px),
            hoverPen=pg.mkPen(_panel.VALUE, width=2.5 * px),
        )
        self._cursor.sigPositionChanged.connect(
            lambda line: self.set_time(line.value()) if self._times is not None else None
        )
        self._trace_plot.addItem(self._cursor)
        zero = pg.InfiniteLine(pos=0.0, angle=90, pen=pg.mkPen(_theme.DIM, width=px))
        self._trace_plot.addItem(zero)

    def _trace_x_range(self) -> tuple[float, float]:
        return self._tmin, self._tmax

    def _label_traces(self) -> None:
        if self._trace_plot is not None:
            _theme.axis_label(self._trace_plot, "left", f"|{self._method}|")

    # Epochs in

    @verbose
    def update(self, data: np.ndarray, conditions: list[str], keep=None, verbose=None) -> None:
        """Take every epoch so far; drawn within a tenth of a second.

        Thread-safe: may be called from the acquisition thread. Each
        condition's average is taken again: a cost of milliseconds, and
        epochs at the same places as before need not be the same epochs (a
        new run of :class:`~mne_rt.RTEpochs`).

        Parameters
        ----------
        data : ndarray, shape (n_epochs, n_channels, n_times)
            All accepted epochs so far, the channels as ``ch_names``.
        conditions : list of str
            Each epoch's condition.
        keep : ndarray of bool, shape (n_epochs,) | None
            The epochs to average, e.g. all but those marked bad (see
            :meth:`mne_rt.RTEpochs.set_bad_epochs`). By default all.
        verbose : bool | str | None, default None
            Verbosity level. See :func:`~mne_rt.set_log_level`.
        """
        data = np.asarray(data)
        if data.ndim != 3 or data.shape[1] != len(self._ch_names):
            raise ValueError(
                f"data must be (n_epochs, {len(self._ch_names)}, n_times), got {data.shape}."
            )
        if len(conditions) != len(data):
            raise ValueError(f"{len(conditions)} conditions for {len(data)} epochs.")
        keep = np.ones(len(data), bool) if keep is None else np.asarray(keep, dtype=bool)
        if keep.shape != (len(data),):
            raise ValueError(f"keep must have one value per epoch ({len(data)}), not {keep.shape}.")
        # Checked here, in the caller's thread: raised in the GUI timer's slot,
        # it would end the session under PyQt.
        times = self._times
        if times is not None and data.shape[-1] != len(times):
            raise ValueError(
                f"The epochs have {data.shape[-1]} samples; the first had {len(times)}. "
                "Open a new viewer for epochs of another length."
            )
        with self._lock:
            self._pending = (data, np.asarray(conditions), keep)

    def _take_pending(self) -> None:
        """The epochs last given to :meth:`update`, in the GUI thread."""
        with self._lock:
            pending, self._pending = self._pending, None
        if pending is None:
            return
        data, conditions, keep = pending
        first = self._times is None
        if first:
            self._times = self._tmin + np.arange(data.shape[-1]) / self._sfreq
            self._time_slider.setRange(0, len(self._times) - 1)
            self._time_slider.setEnabled(True)
            if self._play_btn.isChecked():  # Play pressed before there was anything
                self._play_timer.start()
        for d in (self._evoked, self._n, self._peak, self._cond_scale):
            d.clear()
        for cond in self._conditions:
            which = np.flatnonzero((conditions == cond) & keep)
            if not len(which):
                continue
            ev = data[which].mean(axis=0, dtype=float)
            self._evoked[cond], self._n[cond] = ev, len(which)
            power = np.einsum("ct,ct->t", self._gram @ ev, ev)
            self._peak[cond] = int(np.argmax(power))
            at_peak = np.abs(self._kernel @ ev[:, self._peak[cond]]) * self._gain(cond)
            self._cond_scale[cond] = float(np.percentile(at_peak, _SCALE_PERCENTILE))
        if first and self._condition in self._peak:  # at the response, not at tmin
            self._set_index(self._peak[self._condition])
        self._show_frame()
        self._draw_traces()
        self._show_epochs_status()

    def _gain(self, cond: str) -> float:
        """dSPM and sLORETA for an average of n epochs: its noise is sqrt(n) less."""
        return float(np.sqrt(self._n[cond])) if self._noise_normalized else 1.0

    # What is shown

    def _show_frame(self) -> None:
        values = np.full(2 * N_ICO5, np.nan)
        cond = self._condition
        if cond in self._evoked and self.scale:
            ev = self._evoked[cond][:, self._t_idx]
            values[self._valid] = np.abs(self._kernel @ ev) * self._gain(cond) / self.scale
        self.update_from_arrays(values[:N_ICO5], values[N_ICO5:])
        if self._times is not None:
            t = self._times[self._t_idx]
            self._time_lbl.setText(f"{t * 1000:.0f} ms")
            self._cursor.blockSignals(True)  # set from here: not a drag
            self._cursor.setValue(t)
            self._cursor.blockSignals(False)
        self.write_frame_if_recording()

    def _record_parcels(self, lh, rh, scale) -> None:
        """The time courses are the epoch's, not the frames shown."""

    def _condition_parcels(self, cond: str) -> dict[int, np.ndarray]:
        """The selected parcels' magnitudes over the epoch, for one condition."""
        out = {}
        for i in self._selected:
            rows = self._row[self._parc.vertex_parcel == i]
            rows = rows[rows >= 0]
            if not len(rows):
                out[i] = np.full(len(self._times), np.nan)
                continue
            mag = np.abs(self._kernel[rows] @ self._evoked[cond]) * self._gain(cond)
            out[i] = mag.mean(axis=0) if self._extract_mode == "mean" else mag.max(axis=0)
        return out

    def parcel_time_courses(
        self, condition: Optional[str] = None
    ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """The selected parcels' values over the epoch.

        Parameters
        ----------
        condition : str | None
            The condition shown when ``None``.

        Returns
        -------
        times : ndarray, shape (n_times,)
            Seconds from the event; empty before the first epoch.
        values : dict of str to ndarray, shape (n_times,)
            Each selected parcel's magnitude, the mean or largest of its
            vertices' (see :meth:`set_extract_mode`), in the method's units.
            Empty for a condition without an epoch.
        """
        cond = self._condition if condition is None else condition
        if cond not in self._conditions:
            raise ValueError(f"condition must be one of {self._conditions}, got {cond!r}.")
        names = self.selected_parcels
        if self._times is None or cond not in self._evoked or self._parc is None:
            return np.empty(0) if self._times is None else self._times, {
                n: np.empty(0) for n in names
            }
        values = self._condition_parcels(cond)
        return self._times, {self._parc.names[i]: v for i, v in values.items()}

    def _draw_traces(self) -> None:
        if self._trace_plot is None:
            return
        import pyqtgraph as pg
        from qtpy.QtCore import Qt

        plot = self._trace_plot
        others = [c for c in self._conditions if c != self._condition and c in self._evoked]
        if self._parc is None or not self._compare:
            others = []
        wanted = {(i, c) for i in self._selected for c in others}
        for key in set(self._extra_curves) - wanted:
            curve = self._extra_curves.pop(key)
            plot.removeItem(curve)
            self._trace_legend.removeItem(curve)
        styles = (Qt.PenStyle.DashLine, Qt.PenStyle.DotLine, Qt.PenStyle.DashDotLine)
        px = _theme.pixel_ratio(plot.getViewWidget())
        for i, cond in sorted(wanted - set(self._extra_curves)):
            color = tuple(int(c) for c in _brighter(self._parc.colors[i]) * 255)
            style = styles[self._conditions.index(cond) % len(styles)]
            self._extra_curves[i, cond] = plot.plot(
                pen=pg.mkPen(color=color, width=1.5 * px, style=style),
                name=f"{self._parc.names[i]} · {cond}",
            )
        shown = self._condition_parcels(self._condition) if self._condition in self._evoked else {}
        for i, curve in self._trace_curves.items():
            if i in shown:
                curve.setData(self._times, shown[i])
            else:
                curve.setData([], [])
        for cond in {c for _, c in self._extra_curves}:
            values = self._condition_parcels(cond)
            for (i, c), curve in self._extra_curves.items():
                if c == cond:
                    curve.setData(self._times, values[i])

    def _show_epochs_status(self) -> None:
        if not self._n:
            self._epochs_lbl.setText("Waiting for epochs …")
            return
        counts = " · ".join(f"{c}: {self._n.get(c, 0)}" for c in self._conditions)
        self._epochs_lbl.setText(
            f"Epochs averaged: {counts}. Colour scale 1.00 = {self.scale:.3g} {self._method}."
        )

    def reset_activity(self) -> None:
        """Draw the time shown again (the epochs are what :meth:`update` gives)."""
        self._show_frame()

    # Public interface

    @verbose
    def set_condition(self, condition: str, verbose=None) -> None:
        """Show one condition's evoked response.

        Parameters
        ----------
        condition : str
            One of ``event_id``'s.
        verbose : bool | str | None, default None
            Verbosity level. See :func:`~mne_rt.set_log_level`.
        """
        if condition not in self._conditions:
            raise ValueError(f"condition must be one of {self._conditions}, got {condition!r}.")
        self._set_menu(self._cond_combo, condition)
        if condition == self._condition:
            return
        self._condition = condition
        self._show_frame()
        self._draw_traces()
        logger.info("EvokedBrainPlot: showing %r", condition)

    @property
    def condition(self) -> str:
        """The condition shown."""
        return self._condition

    @property
    def times(self) -> Optional[np.ndarray]:
        """The epoch's times, in seconds; ``None`` before the first epoch."""
        return None if self._times is None else self._times.copy()

    @property
    def time(self) -> Optional[float]:
        """The time shown, in seconds; ``None`` before the first epoch."""
        return None if self._times is None else float(self._times[self._t_idx])

    @property
    def scale(self) -> float:
        """What the colours' 1.0 stands for, in the method's units.

        The larger, across the conditions, of each one's
        99.5th percentile of the vertices' magnitudes at its peak; 0 before
        the first epoch.
        """
        return max(self._cond_scale.values(), default=0.0)

    @verbose
    def set_time(self, time: float, verbose=None) -> None:
        """Show the time of the epoch nearest ``time``.

        Parameters
        ----------
        time : float
            Seconds from the event, within the epoch.
        verbose : bool | str | None, default None
            Verbosity level. See :func:`~mne_rt.set_log_level`.
        """
        if self._times is None:
            raise RuntimeError("No epoch yet: the times are those of the epochs.")
        self._set_index(int(np.argmin(np.abs(self._times - time))))

    def _set_index(self, idx: int) -> None:
        idx = int(np.clip(idx, 0, len(self._times) - 1))
        if self._time_slider.value() != idx:
            self._time_slider.setValue(idx)  # shows it, through _on_slider
        elif idx != self._t_idx:
            self._on_slider(idx)

    def _on_slider(self, idx: int) -> None:
        self._t_idx = int(idx)
        self._show_frame()

    def _go_to_peak(self) -> None:
        if self._condition in self._peak:
            self._set_index(self._peak[self._condition])

    @property
    def playing(self) -> bool:
        """Whether the epoch is played through (once there is one, if not yet)."""
        return self._play_btn.isChecked()

    @verbose
    def set_playing(self, playing: bool, verbose=None) -> None:
        """Play through the epoch, from the time shown, round and round; or stop.

        Parameters
        ----------
        playing : bool
            ``True`` plays through the epoch from the time shown, round and
            round; ``False`` stops at the time reached.
        verbose : bool | str | None, default None
            Verbosity level. See :func:`~mne_rt.set_log_level`.
        """
        btn = self._play_btn
        if btn.isChecked() != playing:
            btn.blockSignals(True)
            btn.setChecked(playing)
            btn.blockSignals(False)
        btn.setText("Pause" if playing else "Play")
        if playing and self._times is not None:
            self._play_timer.start()
        else:
            self._play_timer.stop()

    def _play_step(self) -> None:
        if self._times is None:
            return
        step = max(1, int(round(_PLAY_STEP_S * self._sfreq)))
        self._set_index((self._t_idx + step) % len(self._times))

    @verbose
    def set_compare_conditions(self, compare: bool, verbose=None) -> None:
        """Draw every condition in the parcels' time courses, or the one shown.

        Parameters
        ----------
        compare : bool
            The others dashed and dotted, in the parcel's colour, if ``True``.
        verbose : bool | str | None, default None
            Verbosity level. See :func:`~mne_rt.set_log_level`.
        """
        self._compare = bool(compare)
        if self._compare_box.isChecked() != self._compare:
            self._compare_box.blockSignals(True)
            self._compare_box.setChecked(self._compare)
            self._compare_box.blockSignals(False)
        self._draw_traces()
