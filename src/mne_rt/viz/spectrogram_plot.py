"""Live spectrogram: a scrolling time-frequency view of the continuous signal.

Classes
-------
SpectrogramPlot
    Each window's spectrum as a column, scrolling, averaged over all channels,
    a 10-20 region or the channels chosen on a scalp map; power in dB or
    relative to the baseline's.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import mne
import numpy as np
import pyqtgraph as pg
from mne.defaults import _handle_default
from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)
from scipy.signal import welch

from mne_rt._logging import logger, set_log_level
from mne_rt.viz import _panel, _theme
from mne_rt.viz._layout import fit_to_screen
from mne_rt.viz._sensor_selector import SensorSelector, sensor_positions
from mne_rt.viz.psd_plot import _DATA_TYPES, _REGIONS, _region

#: The time spans the panel offers, in seconds; the history kept covers the longest.
SPANS = (30.0, 60.0, 120.0, 300.0)
_F_KEEP = 100.0  # spectra are kept up to this frequency (or Nyquist), so fmax can move
_RAW_BYTES = 64e6  # per-channel spectra kept, to re-average when the channels change


def _colormap(relative: bool) -> pg.ColorMap:
    """Sequential (one hue, dark to light) for power, diverging through the
    plot's background for a change from baseline: blue lower, red higher."""
    if relative:
        return pg.ColorMap([0.0, 0.5, 1.0], ["#338ced", _theme.BG, "#eb6263"])
    return pg.ColorMap([0.0, 0.35, 0.7, 1.0], [_theme.BG, "#1f4e79", "#338ced", "#e8f4fd"])


class SpectrogramPlot(QMainWindow):
    """Live spectrogram: each window's spectrum as a column, scrolling.

    Power over time and frequency, newest on the right, averaged over all
    channels, a 10-20 region, or the channels chosen on the side panel's scalp
    map; in dB, or in dB relative to the baseline's spectrum, where a burst or a
    desynchronisation shows as red or blue. The feedback band is marked.

    Parameters
    ----------
    info : mne.Info
        The channels of the windows to be pushed, in their order. The channel
        type most of them have is used (EEG, MEG magnetometers or gradiometers,
        sEEG, ECoG or DBS); the others are left out.
    sfreq : float | None
        Sampling frequency in Hz; ``None`` reads it from ``info``.
    step : float
        Seconds between pushed windows: the width of a column. A longer gap
        between two windows is drawn empty.
    fmin, fmax : float
        The frequency range drawn, in Hz. ``fmax`` is clipped to Nyquist and
        to 100 Hz.
    span : float
        Seconds shown, one of 30, 60, 120 or 300.
    band : tuple of float | None
        The feedback band ``(f_low, f_high)`` in Hz, marked by two lines.
    relative : bool
        Start with power relative to the baseline's (needs
        :meth:`set_baseline`), else in dB.
    channels : list of str | None
        Channels to average at start instead of all of them.
    verbose : bool | str | int | None, default None
        Verbosity level. See :func:`~mne_rt.set_log_level`.

    See Also
    --------
    mne_rt.viz.PSDPlot : The latest window's spectrum, against the baseline's.

    Notes
    -----
    Each column is one window's Welch spectrum, with segments of up to one
    second (1 Hz resolution); windows overlapping by half give a column every
    half window. The colour range follows the visible data unless locked in the
    side panel. Each channel's spectra are kept for up to 64 MB (minutes with
    64 channels); choosing other channels redraws the columns from those, so
    older ones can go blank with many channels or short windows.

    Examples
    --------
    In a session, ``nf.record_main(..., viewers=["spectrogram"])`` opens it
    (``viewer_options={"spectrogram": {...}}`` sets its options). On its
    own, a window every 0.1 s:

    >>> from qtpy.QtWidgets import QApplication
    >>> app = QApplication.instance() or QApplication([])
    >>> info = mne.create_info(["Fz", "Cz", "Pz", "Oz"], 250.0, "eeg")
    >>> info.set_montage("standard_1020")
    >>> plot = SpectrogramPlot(info, step=0.1, fmin=1.0, fmax=40.0)
    >>> plot.show()
    >>> plot.push(window, t=12.3)  # (n_channels, n_times); t in seconds

    .. versionadded:: 1.4.0
    """

    #: Emitted when the window is closed, *before* Qt tears down the widget.
    closed = Signal()

    def __init__(
        self,
        info: mne.Info,
        sfreq: Optional[float] = None,
        *,
        step: float,
        fmin: float = 1.0,
        fmax: float = 45.0,
        span: float = 60.0,
        band: Optional[tuple[float, float]] = None,
        relative: bool = False,
        channels: Optional[list[str]] = None,
        verbose=None,
    ) -> None:
        set_log_level(verbose)
        super().__init__()
        self._sfreq = float(info["sfreq"] if sfreq is None else sfreq)
        if not step > 0:
            raise ValueError(f"step must be positive, got {step}.")
        fmax = min(float(fmax), self._sfreq / 2.0, _F_KEEP)
        if not 0.0 <= fmin < fmax:
            raise ValueError(f"fmin must be at least 0 and below fmax, got {fmin} and {fmax}.")
        if float(span) not in SPANS:
            raise ValueError(f"span must be one of {SPANS}, got {span}.")
        if band is not None:
            band = (float(band[0]), float(band[1]))
            if not band[0] < band[1]:
                raise ValueError(f"band must be (f_low, f_high) with f_low < f_high, got {band}.")
        self._step = float(step)
        self._fmin, self._fmax, self._band = float(fmin), fmax, band
        self._span = float(span)
        self._relative = bool(relative)
        self._paused = False
        self._locked = False

        n_rows = len(info["ch_names"])
        types = [mne.channel_type(info, i) for i in range(n_rows)]
        present = [t for t in _DATA_TYPES if t in types]
        if not present:
            raise ValueError("SpectrogramPlot needs EEG, MEG, sEEG, ECoG or DBS channels.")
        self._n_rows = n_rows
        self._ch_type = max(present, key=types.count)
        self._rows = np.array([i for i, t in enumerate(types) if t == self._ch_type], dtype=int)
        self._names = [info["ch_names"][i] for i in self._rows]
        if len(self._rows) < n_rows:
            logger.info(
                "SpectrogramPlot: using the %d %s channels; %d of another type left out.",
                len(self._rows),
                self._ch_type,
                n_rows - len(self._rows),
            )
        self._scale2 = float(_handle_default("scalings").get(self._ch_type, 1.0)) ** 2
        self._unit = _handle_default("units").get(self._ch_type, "")
        self._info = mne.pick_info(info, self._rows)

        self._choices: list[tuple[str, np.ndarray]] = [
            (f"All channels ({len(self._rows)})", np.arange(len(self._rows)))
        ]
        regions = [_region(n) for n in self._names]
        for region in _REGIONS:
            idx = np.array([k for k, r in enumerate(regions) if r == region], dtype=int)
            if len(idx):
                self._choices.append((f"{region} ({len(idx)})", idx))
        self._region_idx = self._choices[0][1]
        self._chosen: list[str] = [c for c in (channels or []) if c in self._names]

        self._nper: Optional[int] = None
        self._freqs: Optional[np.ndarray] = None  # kept, up to _F_KEEP
        self._keep: Optional[np.ndarray] = None  # mask of Welch's bins kept
        self._base_data: Optional[np.ndarray] = None
        self._base: Optional[np.ndarray] = None  # (channels, kept freqs)
        # Per column, (time, the averaged channels' spectrum): enough for the longest span.
        self._n_cols_max = int(np.ceil(max(SPANS) / self._step)) + 2
        self._history: deque = deque(maxlen=self._n_cols_max)
        # (time, each channel's spectrum), within _RAW_BYTES: sized at the first window.
        self._raw: deque = deque(maxlen=1)
        # One redraw however many windows arrive at once.
        self._redraw_timer = QTimer(self)
        self._redraw_timer.setSingleShot(True)
        self._redraw_timer.setInterval(0)
        self._redraw_timer.timeout.connect(self._redraw)

        self._build_ui()
        self.setWindowTitle("MNE-RT — Spectrogram")
        fit_to_screen(self, 1000, 560)

    # Spectra

    def _segment(self, n_times: int) -> int:
        return max(8, min(int(n_times), int(round(self._sfreq))))

    def _spectrum(self, data: np.ndarray, nper: int) -> np.ndarray:
        x = np.asarray(data, dtype=float)[self._rows]
        # A shorter window is zero-padded to the same frequencies, not a new grid.
        seg = min(nper, x.shape[1])
        freqs, psd = welch(x, self._sfreq, nperseg=seg, noverlap=seg // 2, nfft=nper, axis=-1)
        if self._freqs is None:
            self._keep = freqs <= min(_F_KEEP, self._sfreq / 2.0) + 1e-9
            self._freqs = freqs[self._keep]
        return (psd[:, self._keep] * self._scale2).astype(np.float32)

    def _use_segment(self, nper: int) -> None:
        """Columns use ``nper``-sample segments: a history and a baseline's
        spectrum at another resolution no longer match."""
        if nper != self._nper:
            self._nper = nper
            self._history.clear()
            self._raw.clear()
            self._freqs = None
        self._base = None
        if self._base_data is None:
            return
        if self._base_data.shape[1] < nper:
            logger.warning(
                "SpectrogramPlot: the baseline (%d samples) is shorter than a window's "
                "segment (%d); no relative power.",
                self._base_data.shape[1],
                nper,
            )
            return
        self._base = self._spectrum(self._base_data, nper)

    def set_baseline(self, data: np.ndarray, n_times: Optional[int] = None) -> None:
        """Use the spectrum of ``data`` as the reference for relative power.

        Parameters
        ----------
        data : ndarray, shape (n_channels, n_times)
            The baseline, with the same channels as the pushed windows and
            filtered as they are.
        n_times : int | None
            The windows' length in samples, so the baseline's spectrum has their
            resolution. ``None`` waits for the first window.
        """
        if np.shape(data)[0] != self._n_rows:
            raise ValueError(f"The baseline has {np.shape(data)[0]} rows; expected {self._n_rows}.")
        self._base_data = np.asarray(data, dtype=float)
        if n_times is not None:
            self._use_segment(self._segment(n_times))
        elif self._nper is not None:
            self._use_segment(self._nper)
        self._redraw()

    def push(self, data: np.ndarray, t: Optional[float] = None) -> None:
        """Add a window as the newest column.

        Parameters
        ----------
        data : ndarray, shape (n_channels, n_times)
            One window, a row per channel of ``info``.
        t : float | None
            The window's time in seconds, on any clock: a gap of more than one
            and a half ``step`` since the last is drawn empty. ``None`` places
            it one ``step`` after the last.
        """
        if self._paused:
            return
        if np.shape(data)[0] != self._n_rows:
            raise ValueError(f"The window has {np.shape(data)[0]} rows; expected {self._n_rows}.")
        if self._nper is None:
            self._use_segment(self._segment(np.shape(data)[1]))
        if t is None:
            t = self._history[-1][0] + self._step if self._history else 0.0
        elif self._history and t < self._history[-1][0]:
            logger.debug("SpectrogramPlot: a window older than the last one left out.")
            return
        spectra = self._spectrum(data, self._nper)
        if not self._history:
            self._status.showMessage("Hover over the plot for a value.")
            self._raw = deque(
                maxlen=max(1, min(self._n_cols_max, int(_RAW_BYTES // spectra.nbytes)))
            )
        self._raw.append((float(t), spectra))
        self._history.append((float(t), spectra[self._averaged()].mean(0)))
        self._redraw_timer.start()

    # Drawing

    def _averaged(self) -> np.ndarray:
        if self._chosen:
            return np.array([self._names.index(c) for c in self._chosen], dtype=int)
        return self._region_idx

    def _reaverage(self) -> None:
        """The columns for other channels, from the per-channel spectra kept."""
        idx = self._averaged()
        self._history = deque(((t, s[idx].mean(0)) for t, s in self._raw), maxlen=self._n_cols_max)
        self._redraw()

    def image(self) -> Optional[np.ndarray]:
        """The drawn values, shape (n_columns, n_freqs): the span's columns,
        oldest first, NaN where no window fell, in dB (relative or not).

        Returns
        -------
        image : ndarray | None
            ``None`` before the first window.
        """
        if not self._history or self._freqs is None:
            return None
        n_cols = int(round(self._span / self._step))
        shown = (self._freqs >= self._fmin) & (self._freqs <= self._fmax)
        img = np.full((n_cols, int(shown.sum())), np.nan, dtype=np.float32)
        if self._relative and self._base is None:
            return img
        times = np.fromiter((t for t, _ in self._history), float, len(self._history))
        cols = n_cols - 1 - np.round((times[-1] - times) / self._step).astype(int)
        keep = cols >= 0
        power = np.stack([s for (_, s), k in zip(self._history, keep) if k])[:, shown]
        if self._relative:
            power = power / self._base[self._averaged()].mean(0)[shown]
        with np.errstate(divide="ignore", invalid="ignore"):
            img[cols[keep]] = 10.0 * np.log10(power)
        return img

    def _redraw(self, new_levels: bool = False) -> None:
        img = self.image()
        if img is None:
            return
        f = self._freqs[(self._freqs >= self._fmin) & (self._freqs <= self._fmax)]
        if not f.size:
            return
        df = f[1] - f[0] if f.size > 1 else 1.0
        self._img.setImage(img, autoLevels=False)
        self._img.setRect(-self._span, f[0] - df / 2, self._span, f[-1] - f[0] + df)
        finite = img[np.isfinite(img)]
        if (new_levels or not self._locked) and finite.size:
            lo, hi = np.percentile(finite, [2, 98])
            if self._relative:
                m = max(abs(lo), abs(hi), 0.5)
                lo, hi = -m, m
            elif hi - lo < 1e-3:
                lo, hi = lo - 1, hi + 1
            self._levels = (float(lo), float(hi))
        if self._levels is not None:
            self._img.setLevels(self._levels)
            self._bar.setLevels(self._levels)
        label = (
            "Change from baseline (dB)"
            if self._relative
            else f"Power (dB re 1 {self._unit or 'unit'}²/Hz)"
        )
        self._bar.setLabel("right", label)

    # Controls

    def _set_relative(self, index: int) -> None:
        self._relative = index == 1
        self._levels = None
        self._bar.setColorMap(_colormap(self._relative))
        if self._relative and self._base is None:
            self._status.showMessage("No baseline to compare with.")
        self._redraw(new_levels=True)  # dB and change from baseline share no range

    def _set_span(self, index: int) -> None:
        self._span = SPANS[index]
        self._plot.setXRange(-self._span, 0, padding=0)
        self._redraw()

    def _set_range(self) -> None:
        lo, hi = self._fmin_box.value(), self._fmax_box.value()
        if lo >= hi:
            return
        self._fmin, self._fmax = lo, hi
        self._plot.setYRange(lo, hi, padding=0)
        self._redraw()

    def _set_band(self) -> None:
        on = self._band_on.isChecked()
        lo, hi = self._band_lo.value(), self._band_hi.value()
        if on and lo >= hi:
            return
        self._band = (lo, hi) if on else None
        for line, value in zip(self._band_lines, (lo, hi)):
            line.setPos(value)
            line.setVisible(on)

    def _set_region(self, index: int) -> None:
        self._region_idx = self._choices[index][1]
        self._reaverage()

    def _set_chosen(self, channels: list[str]) -> None:
        self._chosen = list(channels)
        self._avg.setEnabled(not self._chosen)
        self._reaverage()

    def _set_locked(self, on: bool) -> None:
        self._locked = bool(on)
        if not on:
            self._redraw()

    def _toggle_pause(self, paused: bool) -> None:
        self._paused = paused
        self._pause.setText("Resume" if paused else "Pause")

    def _hover(self, pos) -> None:
        img = self.image()
        if img is None or not self._plot.sceneBoundingRect().contains(pos):
            return
        p = self._plot.vb.mapSceneToView(pos)
        f = self._freqs[(self._freqs >= self._fmin) & (self._freqs <= self._fmax)]
        col = int(np.floor((p.x() + self._span) / self._step))
        row = int(np.argmin(np.abs(f - p.y()))) if f.size else -1
        if 0 <= col < img.shape[0] and 0 <= row < img.shape[1] and -self._span <= p.x() <= 0:
            v = img[col, row]
            unit = "dB from baseline" if self._relative else "dB"
            value = "—" if not np.isfinite(v) else f"{v:.1f} {unit}"
            self._status.showMessage(f"{p.x():.1f} s, {f[row]:.1f} Hz: {value}")

    def _build_ui(self) -> None:
        self.setStyleSheet(_panel.QSS)
        central = QWidget(self)
        lay = QHBoxLayout(central)
        lay.setContentsMargins(6, 6, 6, 6)
        self.setCentralWidget(central)

        view = pg.GraphicsLayoutWidget()
        view.setBackground(_theme.BG)
        px = _theme.pixel_ratio(self)
        self._plot = view.addPlot()
        _theme.style_axes(self._plot, px)
        self._plot.setMouseEnabled(x=False, y=False)
        self._plot.setXRange(-self._span, 0, padding=0)
        self._plot.setYRange(self._fmin, self._fmax, padding=0)
        _theme.axis_label(self._plot, "bottom", "Time", "s, 0 = now")
        _theme.axis_label(self._plot, "left", "Frequency", "Hz")
        self._img = pg.ImageItem(axisOrder="col-major")
        self._plot.addItem(self._img)
        self._levels: Optional[tuple[float, float]] = None
        self._bar = pg.ColorBarItem(
            values=(0, 1), colorMap=_colormap(self._relative), interactive=False, width=12
        )
        self._bar.setImageItem(self._img, insert_in=self._plot)
        self._band_lines = []
        for value in self._band or (8.0, 13.0):
            line = pg.InfiniteLine(
                value,
                angle=0,
                pen=pg.mkPen(_panel.TEXT, width=1, style=Qt.PenStyle.DashLine),
            )
            line.setVisible(self._band is not None)
            self._plot.addItem(line)
            self._band_lines.append(line)
        view.scene().sigMouseMoved.connect(self._hover)
        lay.addWidget(view, stretch=1)

        panel = QWidget(self)
        panel.setFixedWidth(230)
        side = QVBoxLayout(panel)
        side.setContentsMargins(4, 0, 0, 0)

        box = _panel.group(side, "Channels averaged")
        self._selector = SensorSelector(
            self._names,
            sensor_positions(self._names, self._info),
            self._chosen,
            min_selected=0,
            size=196,
            background=_panel.BG,
            outline=_panel.BORDER,
            accent=_panel.ACCENT,
            hint="click to average chosen channels",
            hint_color=_panel.HINT,
        )
        self._selector.selectionChanged.connect(self._set_chosen)
        box.addWidget(self._selector, alignment=Qt.AlignmentFlag.AlignHCenter)
        self._avg = QComboBox(panel)
        self._avg.addItems([label for label, _ in self._choices])
        self._avg.setToolTip("Averaged when no channel is chosen on the map.")
        self._avg.currentIndexChanged.connect(self._set_region)
        self._avg.setEnabled(not self._chosen)
        box.addWidget(self._avg)
        clear = QPushButton("Clear chosen", panel)
        clear.clicked.connect(lambda: (self._selector.set_selected([]), self._set_chosen([])))
        box.addWidget(clear)

        box = _panel.group(side, "Display")
        self._mode = QComboBox(panel)
        self._mode.addItems(["Power (dB)", "Change from baseline (dB)"])
        self._mode.setCurrentIndex(1 if self._relative else 0)
        self._mode.currentIndexChanged.connect(self._set_relative)
        box.addWidget(self._mode)
        w, r = _panel.row(panel)
        r.addWidget(_panel.key_label("Time span", w))
        self._span_box = QComboBox(w)
        self._span_box.addItems([f"{s:g} s" for s in SPANS])
        self._span_box.setCurrentIndex(SPANS.index(self._span))
        self._span_box.currentIndexChanged.connect(self._set_span)
        r.addWidget(self._span_box)
        box.addWidget(w)
        self._lock = QCheckBox("Lock the colour range", panel)
        self._lock.toggled.connect(self._set_locked)
        box.addWidget(self._lock)

        box = _panel.group(side, "Frequencies (Hz)")
        nyq = self._sfreq / 2.0

        def _spin(value, slot, top=nyq):
            spin = QDoubleSpinBox(panel)
            spin.setRange(0.0, top)
            spin.setDecimals(1)
            spin.setSingleStep(1.0)
            spin.setValue(value)
            spin.valueChanged.connect(slot)
            return spin

        w, r = _panel.row(panel)
        r.addWidget(_panel.key_label("Range", w))
        self._fmin_box = _spin(self._fmin, lambda _: self._set_range())
        self._fmax_box = _spin(self._fmax, lambda _: self._set_range(), min(nyq, _F_KEEP))
        r.addWidget(self._fmin_box)
        r.addWidget(self._fmax_box)
        box.addWidget(w)
        w, r = _panel.row(panel)
        self._band_on = QCheckBox("Band", w)
        self._band_on.setChecked(self._band is not None)
        self._band_on.toggled.connect(lambda _: self._set_band())
        r.addWidget(self._band_on)
        lo, hi = self._band or (8.0, 13.0)
        self._band_lo = _spin(lo, lambda _: self._set_band())
        self._band_hi = _spin(hi, lambda _: self._set_band())
        r.addWidget(self._band_lo)
        r.addWidget(self._band_hi)
        box.addWidget(w)

        self._pause = QPushButton("Pause", panel)
        self._pause.setCheckable(True)
        self._pause.toggled.connect(self._toggle_pause)
        side.addWidget(self._pause)
        side.addStretch(1)
        scroll = QScrollArea(self)
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(panel.width() + 14)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        lay.addWidget(scroll)

        self._status = QStatusBar(self)
        self.setStatusBar(self._status)
        self._status.showMessage("Waiting for data …")

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self.closed.emit()
        super().closeEvent(event)
