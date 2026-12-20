"""Live power spectrum of the session's windows.

Classes
-------
PSDPlot
    Each window's power spectrum, averaged over all channels, a region or one
    channel, over the baseline's, with the feedback band shaded and its peak
    frequency read out.
"""

from __future__ import annotations

import datetime
import re
import time
from typing import Optional

import mne
import numpy as np
import pyqtgraph as pg
from mne.defaults import _handle_default
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)
from scipy.fft import rfft, rfftfreq
from scipy.signal import get_window

from mne_rt._logging import logger, set_log_level
from mne_rt.viz import _panel, _theme
from mne_rt.viz._layout import fit_to_screen
from mne_rt.viz._pacing import FrameClock
from mne_rt.viz._sensor_selector import SensorSelector, sensor_positions
from mne_rt.viz._smoothing import check_smoothing, ema_step

_MAX_SHOWN = len(_theme.SERIES)
_DATA_TYPES = ("eeg", "mag", "grad", "seeg", "ecog", "dbs")
# Channels x samples of a segment from which the FFT runs in single precision:
# 306 channels at 4 kHz take about half the time, for physiological signals
# whose displayed dB values differ from scipy.signal.welch's by well under
# 0.1 dB. Below it double precision matches to roundoff.
_SINGLE_SAMPLES = 400_000
# 10-20 name prefixes (letters before the number or z) of each region.
_REGIONS = {
    "Frontal": ("FP", "AF", "F"),
    "Central": ("FC", "C"),
    "Parietal": ("CP", "P"),
    "Occipital": ("PO", "O", "OI", "I"),
    "Temporal": ("FT", "T", "TP"),
}


def _region(name: str) -> Optional[str]:
    """The 10-20 region of a channel name, or ``None``."""
    m = re.match(r"([A-Za-z]+)(\d+|z|Z)$", name.strip())
    if m is None:
        return None
    prefix = m.group(1).upper()
    for region, prefixes in _REGIONS.items():
        if prefix in prefixes:
            return region
    return None


def _peak(freqs: np.ndarray, power: np.ndarray) -> Optional[float]:
    """The frequency of the highest local maximum of ``power``, refined between
    bins by a parabola through its log power, or ``None`` when the highest value
    is at either edge (a slope, not a peak)."""
    if power.size < 3 or not np.all(np.isfinite(power)) or np.any(power <= 0):
        return None
    i = int(np.argmax(power))
    if i == 0 or i == power.size - 1:
        return None
    a, b, c = np.log(power[i - 1 : i + 2])
    denom = a - 2 * b + c
    shift = 0.5 * (a - c) / denom if denom != 0 else 0.0
    return float(freqs[i] + shift * (freqs[1] - freqs[0]))


def _welch_psd(x, nper, window, scale, scratch):
    """Welch's power spectrum of each row of ``x``, as scipy.signal.welch computes it.

    Segments of ``nper`` samples overlapping by half, Hann-windowed (periodic)
    with each segment's mean removed, averaged, scaled as a density, and
    doubled in every bin but DC and Nyquist. A threaded rFFT transforms every
    channel of a segment in one call: scipy's welch spends most of its time
    copying and detrending segments one by one, 75 ms a window for 306 channels
    at 4 kHz.

    Parameters
    ----------
    x : ndarray, shape (n_channels, n_times)
        The signals; n_times is at least ``nper``.
    nper : int
        Samples per segment.
    window : ndarray, shape (nper,)
        The periodic Hann window, float64.
    scale : float
        Density and unit scaling: ``1 / (sfreq * sum(window ** 2))`` times the
        squared channel scaling.
    scratch : dict
        Work arrays reused across frames, keyed by shape: allocating and
        faulting in a few megabytes each frame costs more than the FFT saves.

    Returns
    -------
    psd : ndarray, shape (n_channels, nper // 2 + 1)
        Float64, or float32 when a segment has more than ``_SINGLE_SAMPLES``
        samples across channels (single precision matches double-precision dB
        values to display accuracy at physiological signal levels).
    """
    n_ch, n_times = x.shape
    hop = nper - nper // 2
    n_seg = 1 + (n_times - nper) // hop
    dtype = np.float64 if n_ch * nper <= _SINGLE_SAMPLES else np.float32
    win = window.astype(dtype, copy=False)
    shape = (n_ch, nper)
    buf = scratch.get(shape)
    if buf is None or buf.dtype != dtype:
        buf = scratch[shape] = np.empty(shape, dtype=dtype)
    total = None if n_seg == 1 else np.zeros((n_ch, nper // 2 + 1), dtype=dtype)
    for k in range(n_seg):
        start = k * hop
        seg = x[:, start : start + nper]
        if dtype is np.float32:
            # Detrend before the cast: subtracting the mean after rounding the
            # segment to float32 would quantize a DC offset into the signal.
            np.subtract(seg, seg.mean(axis=-1, keepdims=True), out=buf, casting="unsafe")
        else:
            np.copyto(buf, seg, casting="unsafe")
            buf -= buf.mean(axis=-1, keepdims=True)
        buf *= win
        power = np.abs(rfft(buf, axis=-1, workers=-1))
        power *= power
        if total is None:
            psd = power
        else:
            total += power
    if total is not None:
        psd = total
        psd /= n_seg
    psd *= scale
    if nper % 2 == 0:
        psd[:, 1:-1] *= 2
    else:
        psd[:, 1:] *= 2
    return psd


class PSDPlot(QMainWindow):
    """Live power spectrum of each window.

    Each pushed window's Welch spectrum, smoothed across windows: averaged over
    all channels or a 10-20 region, and for each channel clicked on the side
    panel's scalp map, a curve of its own in the colour its dot takes. Each is
    drawn over the baseline's spectrum (dashed), with the feedback band shaded
    and each curve's peak frequency read out.

    Parameters
    ----------
    info : mne.Info
        The channels of the windows to be pushed, in their order. Spectra are
        drawn for the channel type most of them have (EEG, MEG magnetometers or
        gradiometers, sEEG, ECoG or DBS); the others are left out.
    sfreq : float | None
        Sampling frequency in Hz; ``None`` reads it from ``info``.
    fmin, fmax : float
        The frequency range drawn, in Hz. ``fmax`` is clipped to Nyquist.
    band : tuple of float | None
        The feedback band ``(f_low, f_high)`` in Hz, shaded, and where the peak
        is looked for. ``None`` shades nothing and looks over the whole range.
    log : bool
        Power in dB (``True``) or linear units. The side panel switches between
        these and power relative to the baseline's, in dB.
    display_smoothing : float
        Weight of each new window in the drawn spectrum, in (0, 1]: ``1.0``
        draws each window's own.
    channels : list of str | None
        Channels drawn on their own at start (up to eight).
    verbose : bool | str | int | None
        Control verbosity of the logging output.

    Notes
    -----
    Spectra use segments of up to one second (1 Hz resolution), for the windows
    and the baseline alike, so the two can be compared. The side panel also
    sets the range drawn, the band (or drag its edges on the plot) and the
    smoothing while the session runs.

    .. versionadded:: 1.4.0
    """

    #: Emitted when the window is closed, *before* Qt tears down the widget.
    closed = Signal()

    def __init__(
        self,
        info: mne.Info,
        sfreq: Optional[float] = None,
        *,
        fmin: float = 1.0,
        fmax: float = 45.0,
        band: Optional[tuple[float, float]] = None,
        log: bool = True,
        display_smoothing: float = 0.5,
        channels: Optional[list[str]] = None,
        verbose=None,
    ) -> None:
        set_log_level(verbose)
        super().__init__()
        self._sfreq = float(info["sfreq"] if sfreq is None else sfreq)
        fmax = min(float(fmax), self._sfreq / 2.0)
        if not 0.0 <= fmin < fmax:
            raise ValueError(f"fmin must be at least 0 and below fmax, got {fmin} and {fmax}.")
        if band is not None:
            band = (float(band[0]), float(band[1]))
            if not band[0] < band[1]:
                raise ValueError(f"band must be (f_low, f_high) with f_low < f_high, got {band}.")
        self._fmin, self._fmax, self._band = float(fmin), fmax, band
        self._mode = "log" if log else "linear"
        self._alpha = check_smoothing(display_smoothing)
        self._paused = False

        self._n_rows = len(info["ch_names"])
        types = [mne.channel_type(info, i) for i in range(self._n_rows)]
        present = [t for t in _DATA_TYPES if t in types]
        if not present:
            raise ValueError("PSDPlot needs EEG, MEG, sEEG, ECoG or DBS channels.")
        self._ch_type = max(present, key=types.count)
        self._rows = np.array([i for i, t in enumerate(types) if t == self._ch_type], dtype=int)
        self._names = [info["ch_names"][i] for i in self._rows]
        if len(self._rows) < self._n_rows:
            logger.info(
                "PSDPlot: drawing the %d %s channels; %d of another type left out.",
                len(self._rows),
                self._ch_type,
                self._n_rows - len(self._rows),
            )
        scale = _handle_default("scalings").get(self._ch_type, 1.0)
        self._scale2 = float(scale) ** 2  # power in the displayed unit²
        self._unit = _handle_default("units").get(self._ch_type, "")

        self._info = mne.pick_info(info, self._rows)
        # What the average curve averages: all channels, each region present,
        # or nothing; each a set of indices into self._rows.
        self._choices: list[tuple[str, Optional[np.ndarray]]] = [
            (f"All channels ({len(self._rows)})", np.arange(len(self._rows)))
        ]
        regions = [_region(n) for n in self._names]
        for region in _REGIONS:
            idx = np.array([k for k, r in enumerate(regions) if r == region], dtype=int)
            if len(idx):
                self._choices.append((f"{region} ({len(idx)})", idx))
        self._choices.append(("Off", None))
        self._average = self._choices[0][1]
        self._shown: list[str] = [c for c in (channels or []) if c in self._names][:_MAX_SHOWN]
        self._show_base = True

        self._nper: Optional[int] = None  # Welch's segment, from the windows' length
        self._base_data: Optional[np.ndarray] = None
        self._freqs: Optional[np.ndarray] = None  # set by the first spectrum
        self._ema: Optional[np.ndarray] = None  # (channels, freqs), linear power, 0 to Nyquist
        self._base: Optional[np.ndarray] = None
        self._plans: dict = {}  # segment length -> (window, scale, frequencies)
        self._scratch: dict = {}  # shape -> float array reused by each window's FFT

        self._build_ui()
        self.setWindowTitle("MNE-RT — Power spectrum")
        fit_to_screen(self, 980, 520)

    # Spectra

    def _spectrum(self, data: np.ndarray, nper: int) -> tuple[np.ndarray, np.ndarray]:
        """Welch spectrum of the drawn channels up to Nyquist, linear power: the
        range drawn is cut at drawing, so changing it needs no new spectra."""
        x = np.asarray(data, dtype=float)
        if len(self._rows) != x.shape[0]:  # leave out channels of another type
            x = x[self._rows]
        if x.shape[1] == 0:
            return np.empty(0, dtype=float), np.empty((x.shape[0], 0), dtype=float)
        nper = min(int(nper), x.shape[1])
        plan = self._plans.get(nper)
        if plan is None:
            window = get_window("hann", nper)
            scale = self._scale2 / (self._sfreq * float(np.sum(window**2)))
            plan = (window, scale, rfftfreq(nper, 1.0 / self._sfreq))
            self._plans[nper] = plan
        window, scale, freqs = plan
        return freqs, _welch_psd(x, nper, window, scale, self._scratch)

    def _segment(self, n_times: int) -> int:
        """Welch's segment for windows of ``n_times``: up to one second."""
        return max(8, min(int(n_times), int(round(self._sfreq))))

    def _use_segment(self, nper: int) -> None:
        """Spectra from here on use ``nper``-sample segments: the baseline's is
        recomputed at it, so the two keep the same frequencies."""
        if nper != self._nper:
            self._scratch.clear()
            self._plans.clear()
        self._nper, self._ema, self._base = nper, None, None
        if self._base_data is None:
            return
        if self._base_data.shape[1] < nper:
            # Welch would shorten its segment, giving other frequencies.
            logger.warning(
                "PSDPlot: the baseline (%d samples) is shorter than a window's segment "
                "(%d); not drawn.",
                self._base_data.shape[1],
                nper,
            )
            return
        self._freqs, self._base = self._spectrum(self._base_data, nper)

    def set_baseline(self, data: np.ndarray, n_times: Optional[int] = None) -> None:
        """Draw the spectrum of ``data`` under the windows' as their reference.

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

    def push(self, data: np.ndarray) -> None:
        """Add a window.

        Parameters
        ----------
        data : ndarray, shape (n_channels, n_times)
            One window, a row per channel of ``info``.
        """
        if self._paused:
            return
        if np.shape(data)[0] != self._n_rows:
            raise ValueError(f"The window has {np.shape(data)[0]} rows; expected {self._n_rows}.")
        n_times = np.shape(data)[1]
        if n_times == 0:  # no spectrum to draw or smooth, and no segment to set
            return
        t0 = time.perf_counter()
        # The segment set before holds as long as the window is long enough
        # for it: a window a sample longer does not recompute the baseline's.
        nper = self._nper
        if nper is None or n_times < nper:
            nper = self._segment(n_times)
            self._use_segment(nper)
        self._freqs, psd = self._spectrum(data, nper)
        self._ema = psd if self._ema is None else ema_step(self._ema, psd, self._alpha)
        self._redraw()
        self._status.showMessage(f"Updated {datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3]}")
        self._frames.draw(1e3 * (time.perf_counter() - t0))

    @property
    def frame_ms(self) -> float:
        """The average time to compute, draw and paint a window's spectrum, in ms.

        .. versionadded:: 1.4.0
        """
        return self._frames.frame_ms

    # Drawing

    def _to_display(self, power: np.ndarray, base: Optional[np.ndarray] = None) -> np.ndarray:
        if self._mode == "linear":
            return power
        with np.errstate(divide="ignore", invalid="ignore"):
            if self._mode == "relative":
                return 10.0 * np.log10(power / base)
            return 10.0 * np.log10(power)

    def _curves(self):
        """``(label, colour, indices)`` of each curve drawn: the average first."""
        out = []
        if self._average is not None:
            out.append(("Average", _panel.ACCENT, self._average))
        for k, ch in enumerate(self._shown):
            out.append((ch, _theme.SERIES[k], np.array([self._names.index(ch)])))
        return out

    def _rebuild(self) -> None:
        """One solid and one dashed (baseline) line per curve, after the
        selection changed."""
        for item in self._items:
            self._plot.removeItem(item)
        self._items, self._lines = [], []
        px = _theme.pixel_ratio(self)
        for label, color, _ in self._curves():
            width = 2.5 if label == "Average" else 1.6
            # Not antialiased, as RawPlot's traces and the global default: it
            # costs several ms a frame, and another viewer opened before this
            # one may have turned it on.
            base = self._plot.plot(
                pen=pg.mkPen(color, width=1.2 * px, style=Qt.PenStyle.DashLine),
                antialias=False,
            )
            base.setOpacity(0.6)
            line = self._plot.plot(
                pen=pg.mkPen(color, width=width * px), name=label, antialias=False
            )
            self._items += [base, line]
            self._lines.append((base, line))
        self._selector.set_colors(dict(zip(self._shown, _theme.SERIES)))
        self._redraw()
        self._plot.enableAutoRange(axis="y")

    def _redraw(self) -> None:
        if self._freqs is None:
            return
        shown = (self._freqs >= self._fmin) & (self._freqs <= self._fmax)
        f = self._freqs[shown]
        lo, hi = self._band if self._band is not None else (self._fmin, self._fmax)
        within = (self._freqs >= lo) & (self._freqs <= hi)
        relative = self._mode == "relative"
        peaks = []
        for (label, color, idx), (base, line) in zip(self._curves(), self._lines):
            ref = self._base[idx].mean(0) if self._base is not None else None
            if ref is not None and self._show_base and not relative:
                base.setData(f, self._to_display(ref[shown]))
            else:
                base.setData([], [])
            if self._ema is None:
                continue
            power = self._ema[idx].mean(0)
            if relative and ref is None:
                line.setData([], [])
            else:
                line.setData(f, self._to_display(power[shown], None if ref is None else ref[shown]))
            peak = _peak(self._freqs[within], power[within]) if within.sum() >= 3 else None
            peaks.append((label, color, peak))
        self._zero.setVisible(relative)
        self._peaks = {label: peak for label, _, peak in peaks}
        self._peak_label.setText(
            "<br>".join(
                f"<span style='color:{color}'>{label}</span>&nbsp;&nbsp;"
                f"<b style='color:{_panel.VALUE}'>{'—' if p is None else f'{p:.1f} Hz'}</b>"
                for label, color, p in peaks
            )
            or "—"
        )

    def _set_scale(self, index: int) -> None:
        self._mode = ("log", "linear", "relative")[index]
        unit = f"{self._unit}²/Hz" if self._unit else "unit²/Hz"
        text = {
            "log": f"Power (dB re 1 {unit})",
            "linear": f"Power ({unit})",
            "relative": "Power relative to baseline (dB)",
        }[self._mode]
        _theme.axis_label(self._plot, "left", text)
        if self._mode == "relative" and self._base is None:
            self._status.showMessage("No baseline to compare with.")
        self._redraw()
        self._plot.enableAutoRange(axis="y")

    def _set_range(self) -> None:
        lo, hi = self._fmin_box.value(), self._fmax_box.value()
        if lo >= hi:
            return  # until the other edge is moved too
        self._fmin, self._fmax = lo, hi
        self._plot.setXRange(lo, hi, padding=0.01)
        self._redraw()
        self._plot.enableAutoRange(axis="y")

    def _set_band(self) -> None:
        on = self._band_on.isChecked()
        lo, hi = self._band_lo.value(), self._band_hi.value()
        if on and lo >= hi:
            return
        self._band = (lo, hi) if on else None
        self._region.setVisible(on)
        if on and tuple(self._region.getRegion()) != (lo, hi):
            self._region.blockSignals(True)
            self._region.setRegion((lo, hi))
            self._region.blockSignals(False)
        lo, hi = self._band if on else (self._fmin, self._fmax)
        self._peak_box.parentWidget().setTitle(f"Peak, {lo:g}–{hi:g} Hz")
        self._redraw()

    def _region_moved(self) -> None:
        lo, hi = self._region.getRegion()
        for box, value in ((self._band_lo, lo), (self._band_hi, hi)):
            box.blockSignals(True)
            box.setValue(round(value, 1))
            box.blockSignals(False)
        self._set_band()

    def _set_smoothing(self, value: int) -> None:
        self._alpha = value / 100.0
        self._smooth_lbl.setText(f"{self._alpha:.2f}")

    def _set_average(self, index: int) -> None:
        self._average = self._choices[index][1]
        self._rebuild()

    def _set_shown(self, channels: list[str]) -> None:
        self._shown = list(channels)
        self._rebuild()

    def _set_show_base(self, on: bool) -> None:
        self._show_base = bool(on)
        self._redraw()

    def _toggle_pause(self, paused: bool) -> None:
        self._paused = paused
        self._pause.setText("Resume" if paused else "Pause")

    def _build_ui(self) -> None:
        self.setStyleSheet(_panel.QSS)
        central = QWidget(self)
        lay = QHBoxLayout(central)
        lay.setContentsMargins(6, 6, 6, 6)
        self.setCentralWidget(central)

        view = pg.GraphicsLayoutWidget()
        view.setBackground(_theme.BG)
        self._frames = FrameClock("The PSD viewer")
        self._frames.timed_paint(view)
        px = _theme.pixel_ratio(self)
        self._plot = view.addPlot()
        _theme.style_axes(self._plot, px)
        _theme.show_grid(self._plot, alpha=0.15)
        self._plot.setXRange(self._fmin, self._fmax, padding=0.01)
        self._plot.setMouseEnabled(x=False, y=True)
        _theme.axis_label(self._plot, "bottom", "Frequency", "Hz")
        _theme.add_legend(self._plot)
        self._region = pg.LinearRegionItem(
            values=self._band if self._band is not None else (8.0, 13.0),
            brush=pg.mkBrush(79, 195, 247, 40),
            pen=pg.mkPen(79, 195, 247, 90),
        )
        self._region.setZValue(-10)
        self._region.setVisible(self._band is not None)
        self._region.sigRegionChangeFinished.connect(self._region_moved)
        self._plot.addItem(self._region)
        self._zero = pg.InfiniteLine(0.0, angle=0, pen=pg.mkPen(_panel.DIM, width=1))
        self._zero.setVisible(False)
        self._plot.addItem(self._zero)
        self._items: list = []
        self._lines: list = []
        lay.addWidget(view, stretch=1)

        panel = QWidget(self)
        panel.setFixedWidth(230)
        side = QVBoxLayout(panel)
        side.setContentsMargins(4, 0, 0, 0)

        box = _panel.group(side, "Channels")
        self._selector = SensorSelector(
            self._names,
            sensor_positions(self._names, self._info),
            self._shown,
            max_selected=_MAX_SHOWN,
            min_selected=0,
            size=196,
            background=_theme.BG,
            outline=_theme.DIM,
            accent=_panel.ACCENT,
            hint=f"click: a curve of its own (up to {_MAX_SHOWN})",
            hint_color=_panel.HINT,
        )
        self._selector.selectionChanged.connect(self._set_shown)
        box.addWidget(self._selector, alignment=Qt.AlignmentFlag.AlignHCenter)
        clear = QPushButton("Clear", panel)
        clear.clicked.connect(lambda: (self._selector.set_selected([]), self._set_shown([])))
        box.addWidget(clear)

        box = _panel.group(side, "Average over")
        self._avg = QComboBox(panel)
        self._avg.addItems([label for label, _ in self._choices])
        self._avg.currentIndexChanged.connect(self._set_average)
        box.addWidget(self._avg)

        box = _panel.group(side, "Display")
        self._scale = QComboBox(panel)
        self._scale.addItems(["Log (dB)", "Linear", "Relative to baseline (dB)"])
        self._scale.setCurrentIndex(0 if self._mode == "log" else 1)
        self._scale.currentIndexChanged.connect(self._set_scale)
        box.addWidget(self._scale)
        self._base_box = QCheckBox("Baseline (dashed)", panel)
        self._base_box.setChecked(True)
        self._base_box.toggled.connect(self._set_show_base)
        box.addWidget(self._base_box)

        w, r = _panel.row(panel)
        r.addWidget(_panel.key_label("Smoothing", w))
        self._smooth_lbl = _panel.value_label(f"{self._alpha:.2f}", w)
        r.addWidget(self._smooth_lbl)
        box.addWidget(w)
        smooth = _panel.slider(panel, 5, 100, int(round(self._alpha * 100)))
        smooth.setToolTip("Weight of each new window: 1 draws each window's own spectrum.")
        smooth.valueChanged.connect(self._set_smoothing)
        box.addWidget(smooth)

        box = _panel.group(side, "Frequencies (Hz)")
        nyq = self._sfreq / 2.0

        def _spin(value, slot):
            spin = QDoubleSpinBox(panel)
            spin.setRange(0.0, nyq)
            spin.setDecimals(1)
            spin.setSingleStep(1.0)
            spin.setValue(value)
            spin.valueChanged.connect(slot)
            return spin

        w, r = _panel.row(panel)
        r.addWidget(_panel.key_label("Range", w))
        self._fmin_box = _spin(self._fmin, lambda _: self._set_range())
        self._fmax_box = _spin(self._fmax, lambda _: self._set_range())
        r.addWidget(self._fmin_box)
        r.addWidget(self._fmax_box)
        box.addWidget(w)
        w, r = _panel.row(panel)
        self._band_on = QCheckBox("Band", w)
        self._band_on.setChecked(self._band is not None)
        self._band_on.toggled.connect(lambda _: self._set_band())
        r.addWidget(self._band_on)
        lo, hi = self._band if self._band is not None else (8.0, 13.0)
        self._band_lo = _spin(lo, lambda _: self._set_band())
        self._band_hi = _spin(hi, lambda _: self._set_band())
        r.addWidget(self._band_lo)
        r.addWidget(self._band_hi)
        box.addWidget(w)

        lo, hi = self._band if self._band is not None else (self._fmin, self._fmax)
        box = _panel.group(side, f"Peak, {lo:g}–{hi:g} Hz")
        self._peak_box = box
        self._peak_label = QLabel("—", panel)
        self._peak_label.setTextFormat(Qt.TextFormat.RichText)
        self._peak_label.setStyleSheet("font-size:11px;")
        box.addWidget(self._peak_label)
        self._peaks: dict = {}

        self._pause = QPushButton("Pause", panel)
        self._pause.setCheckable(True)
        self._pause.toggled.connect(self._toggle_pause)
        side.addWidget(self._pause)
        side.addStretch(1)
        scroll = QScrollArea(self)  # a short screen scrolls the panel, not the plot
        scroll.setWidget(panel)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(panel.width() + 14)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        lay.addWidget(scroll)

        self._status = QStatusBar(self)
        self.setStatusBar(self._status)
        self._set_scale(self._scale.currentIndex())
        self._rebuild()

    def closeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        self.closed.emit()
        super().closeEvent(event)
