"""Real-time scalp topomap and band-power display.

Dark-themed window built on Qt (via qtpy) + matplotlib (embedded via
:class:`~matplotlib.backends.backend_qtagg.FigureCanvasQTAgg`).  Displays one
topomap per selected frequency band, updated in real-time from raw EEG/MEG
windows.

Classes
-------
TopomapPlot
    Real-time scalp topomap showing per-band power distribution.
"""

from __future__ import annotations

import datetime
from pathlib import Path
from typing import Optional

import matplotlib
import mne
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from mne_rt._logging import logger
from mne_rt.viz import _theme
from mne_rt.viz._layout import fit_to_screen
from mne_rt.viz._smoothing import check_smoothing, ema_step

# Constants

_DEFAULT_BANDS: dict[str, tuple[float, float]] = {
    "δ  1–4 Hz": (1.0, 4.0),
    "θ  4–8 Hz": (4.0, 8.0),
    "α  8–13 Hz": (8.0, 13.0),
    "β  13–30 Hz": (13.0, 30.0),
    "γ  30–45 Hz": (30.0, 45.0),
}

_CMAPS = ["RdBu_r", "hot", "plasma", "viridis", "Reds", "RdYlBu_r"]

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
QSpinBox {
    background-color: #16213e;
    color: #d0d0e8;
    border: 1px solid #0f3460;
    border-radius: 4px;
    padding: 2px 4px;
}
"""


class TopomapPlot(QMainWindow):
    """Real-time scalp topomap showing per-band power distribution.

    Displays one colour-mapped topomap per selected frequency band,
    updated in real-time by :meth:`push`.  Built on Qt (via qtpy) with a
    matplotlib figure embedded via
    :class:`~matplotlib.backends.backend_qtagg.FigureCanvasQTAgg`.

    Parameters
    ----------
    info : mne.Info
        Channel info containing electrode positions (montage must be set).
    sfreq : float
        Sampling frequency of the incoming data in Hz.
    bands : dict[str, tuple[float, float]] | None, default None
        Frequency bands to display as ``{label: (f_low, f_high)}``.
        Defaults to δ/θ/α/β/γ standard bands.
    cmap : str, default "RdBu_r"
        Initial colourmap.  Must be one of
        ``["RdBu_r", "hot", "plasma", "viridis", "Reds", "RdYlBu_r"]``.
    sensors : bool, default True
        Whether to draw sensor markers on the topomap.
    contours : int, default 6
        Number of contour lines.  Set to ``0`` to disable.
    display_smoothing : float, default 1.0
        EMA factor applied to the per-channel band-power maps before
        rendering, in ``(0, 1]``.  ``1.0`` disables smoothing (raw per-window estimate
        shown directly — good for artifact monitoring); lower values
        progressively smooth the spatial maps across consecutive windows.
    interpolate_bads : bool, default True
        Estimate the channels in ``info["bads"]`` from the good ones by
        spherical-spline interpolation, as :meth:`mne.Evoked.interpolate_bads`
        does, and draw them like the other sensors. Their rows in the pushed
        data are ignored. With ``False`` they are left out of the map.

        .. versionadded:: 1.3.0
    verbose : bool | str | None, default None
        Verbosity level.  See :func:`~mne_rt._logging.set_log_level`.

    See Also
    --------
    mne_rt.viz.NFPlot : Scrolling NF signal display.
    mne_rt.viz.BrainPlot : 3D brain activation display.
    mne_rt.RTStream.record_main : Main NF loop that drives all plots.

    Notes
    -----
    The control panel (right sidebar) provides:

    * **Playback** — pause/resume, screenshot.
    * **Display** — colormap selector, contours, sensor toggle, colorbar mode.
    * **Bands** — per-band visibility checkboxes.  Toggling rebuilds the
      figure layout automatically.

    Band power is estimated via FFT on each incoming window (Hanning window
    applied to reduce spectral leakage).

    Examples
    --------
    Minimal offline usage:

    >>> from mne import create_info
    >>> import numpy as np
    >>> app = QApplication([])
    >>> info = create_info(["Fp1", "Fz", "Cz", "Oz"], sfreq=256, ch_types="eeg")
    >>> plot = TopomapPlot(info, sfreq=256)
    >>> plot.show()
    >>> data = np.random.randn(4, 256)   # 1 s window
    >>> plot.push(data)
    >>> app.exec()

    .. versionadded:: 1.0.0
    """

    #: Emitted when the window is closed, *before* Qt tears down the widget.
    #: :meth:`~mne_rt.RTStream.record_main` connects this to stop pumping
    #: new data into a closed window while other plot windows stay open.
    closed = Signal()

    def __init__(
        self,
        info: mne.Info,
        sfreq: float,
        bands: Optional[dict[str, tuple[float, float]]] = None,
        cmap: str = "RdBu_r",
        sensors: bool = True,
        contours: int = 6,
        display_smoothing: float = 1.0,
        interpolate_bads: bool = True,
        verbose=None,
    ) -> None:
        from mne_rt._logging import set_log_level

        set_log_level(verbose)
        super().__init__()

        self._info = info.copy()
        self._sfreq = float(sfreq)
        self._bands: dict[str, tuple[float, float]] = (
            dict(bands) if bands is not None else dict(_DEFAULT_BANDS)
        )
        self._cmap = cmap if cmap in _CMAPS else "RdBu_r"
        self._sensors = sensors
        self._contours = contours
        self._paused = False
        self._last_data: Optional[np.ndarray] = None
        self._visible_bands: list[str] = list(self._bands.keys())
        self._display_alpha = check_smoothing(display_smoothing)
        self._bp_ema: dict[str, np.ndarray] = {}

        # Detect channel type for plot_topomap
        self._ch_type = self._detect_ch_type()
        self._topo_picks = self._get_topo_picks()
        self._interp_picks = np.array([], dtype=int)
        self._interp_matrix: Optional[np.ndarray] = None
        if interpolate_bads:
            self._make_bads_interpolation()
        shown = np.concatenate([self._topo_picks, self._interp_picks]).astype(int)
        self._plot_info = None  # nothing to draw: no channel has a position
        if len(shown):
            self._plot_info = mne.pick_info(self._info, shown)
            self._plot_info["bads"] = []
        else:
            logger.warning("TopomapPlot: no channel has a sensor position; nothing to draw.")
        # Where plot_topomap puts each sensor, worked out once: given the Info,
        # it projects every position again on each call, for every band.
        self._topo_pos = self._sensor_positions()
        # Rows of a window holding only the good channels (what mne-lsl's
        # get_data returns), in the full info: push() puts them back in place.
        bads = set(self._info["bads"])
        self._good_rows = np.array(
            [i for i, ch in enumerate(self._info["ch_names"]) if ch not in bads], dtype=int
        )

        self._build_ui()
        self.setWindowTitle("MNE-RT — Topomap")
        fit_to_screen(self, 1200, 540)

    # Setup helpers

    def _detect_ch_type(self) -> str:
        n_eeg = len(mne.pick_types(self._info, eeg=True, meg=False))
        n_mag = len(mne.pick_types(self._info, meg="mag", eeg=False))
        n_grad = len(mne.pick_types(self._info, meg="grad", eeg=False))
        if n_eeg > 0:
            return "eeg"
        if n_mag > 0:
            return "mag"
        if n_grad > 0:
            return "grad"
        return "eeg"

    def _get_topo_picks(self) -> np.ndarray:
        """Indices of channels to use for the topomap."""
        if self._ch_type == "eeg":
            picks = mne.pick_types(self._info, eeg=True, meg=False, exclude="bads")
        elif self._ch_type == "mag":
            picks = mne.pick_types(self._info, meg="mag", eeg=False, exclude="bads")
        else:
            picks = mne.pick_types(self._info, meg="grad", eeg=False, exclude="bads")
        if len(picks) == 0:
            # Every channel but the bads: including them duplicated the bad
            # picks the interpolation adds, which pick_info refuses.
            bads = set(self._info["bads"])
            picks = np.array(
                [i for i, ch in enumerate(self._info["ch_names"]) if ch not in bads], dtype=int
            )
        # Drop channels whose 3D position is NaN (e.g. TP9/TP10 not in biosemi64 montage)
        valid = np.array(
            [not np.any(np.isnan(self._info["chs"][p]["loc"][:3])) for p in picks], dtype=bool
        )  # bool even when empty, where numpy would otherwise make it float
        picks = picks[valid]
        return picks

    def _make_bads_interpolation(self) -> None:
        """Set up the interpolation of ``info["bads"]`` from the topomap picks."""
        bads = set(self._info["bads"])
        if not bads or len(self._topo_picks) < 3:
            return
        types = {"eeg": dict(eeg=True, meg=False), "mag": dict(meg="mag", eeg=False)}
        candidates = mne.pick_types(
            self._info, **types.get(self._ch_type, dict(meg="grad", eeg=False)), exclude=()
        )
        names = self._info["ch_names"]
        bad_picks = np.array(
            [
                p
                for p in candidates
                if names[p] in bads and not np.any(np.isnan(self._info["chs"][p]["loc"][:3]))
            ],
            dtype=int,
        )
        if len(bad_picks) == 0:
            return
        # Interpolate an identity: column j of the bad rows is then the weight
        # of good channel j, so the matrix is computed once and applied per window.
        sub = np.concatenate([self._topo_picks, bad_picks])
        info = mne.pick_info(self._info, sub)
        n_good = len(self._topo_picks)
        data = np.zeros((len(sub), n_good))
        data[:n_good] = np.eye(n_good)
        evoked = mne.EvokedArray(data, info, verbose=False)
        evoked.del_proj()
        try:
            evoked.interpolate_bads(reset_bads=True, verbose=False)
        except Exception as exc:
            logger.warning("TopomapPlot: cannot interpolate bad channels (%s); left out.", exc)
            return
        self._interp_picks = bad_picks
        self._interp_matrix = evoked.data[n_good:]
        logger.info(
            "TopomapPlot: interpolating bad channels %s",
            ", ".join(names[p] for p in bad_picks),
        )

    # UI construction

    def _build_ui(self) -> None:
        self.setStyleSheet(_QSS)
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(8, 8, 4, 8)
        root.setSpacing(6)

        self._canvas_holder = QWidget()
        self._canvas_layout = QVBoxLayout(self._canvas_holder)
        self._canvas_layout.setContentsMargins(0, 0, 0, 0)
        self._build_canvas()

        root.addWidget(self._canvas_holder, stretch=5)
        root.addWidget(self._build_control_panel(), stretch=0)

        self._status = self.statusBar()
        self._status.showMessage("Waiting for data …")

    def _build_canvas(self) -> None:
        n_vis = max(len(self._visible_bands), 1)
        n_cols = min(n_vis, 5)
        n_rows = (n_vis + n_cols - 1) // n_cols

        fig_w = max(3.2 * n_cols, 6.0)
        fig_h = max(3.2 * n_rows, 3.2)

        self._fig = Figure(figsize=(fig_w, fig_h), facecolor="#0d0d1a")
        self._canvas = FigureCanvasQTAgg(self._fig)
        self._canvas_layout.addWidget(self._canvas)

        self._axes: dict[str, object] = {}
        for i, band_name in enumerate(self._visible_bands):
            ax = self._fig.add_subplot(n_rows, n_cols, i + 1)
            ax.set_facecolor("#0d0d1a")
            ax.set_title(band_name, color=_theme.LABEL_TEXT, fontsize=11, pad=4)
            self._axes[band_name] = ax

        self._fig.tight_layout(pad=1.2)
        # Laid out again after the first maps are drawn, and on a resize; not on
        # every frame, where it measured every text again for an unchanged result.
        self._layout_pending = True
        self._canvas.mpl_connect("resize_event", self._on_canvas_resize)

    def _on_canvas_resize(self, _event) -> None:
        self._layout_pending = True

    def _sensor_positions(self):
        """The 2-D sensor positions plot_topomap derives from the Info, or the Info."""
        if self._plot_info is None:
            return None
        try:
            from mne.channels.layout import _find_topomap_coords

            n = len(self._plot_info["ch_names"])
            return _find_topomap_coords(self._plot_info, np.arange(n))
        except Exception:  # a private helper: if it moves, let plot_topomap do it
            return self._plot_info

    def _rebuild_canvas(self) -> None:
        old = self._canvas_layout.itemAt(0)
        if old is not None:
            w = old.widget()
            self._canvas_layout.removeWidget(w)
            w.deleteLater()

        self._fig.clear()
        self._axes.clear()
        self._build_canvas()

        if self._last_data is not None:
            self._update_topomaps(self._last_data)
        else:
            self._canvas.draw()

    def _build_control_panel(self) -> QScrollArea:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(215)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(8)
        layout.setContentsMargins(6, 6, 6, 6)

        layout.addWidget(self._grp_playback())
        layout.addWidget(self._grp_display())
        layout.addWidget(self._grp_bands())
        layout.addStretch()

        scroll.setWidget(panel)
        return scroll

    def _grp_playback(self) -> QGroupBox:
        grp = QGroupBox("Playback")
        lay = QVBoxLayout(grp)

        self._btn_pause = QPushButton("⏸  Pause")
        self._btn_pause.setCheckable(True)
        self._btn_pause.clicked.connect(self._toggle_pause)

        btn_shot = QPushButton("📷  Screenshot")
        btn_shot.clicked.connect(self._screenshot)

        btn_freeze = QPushButton("🔒  Freeze clim")
        btn_freeze.setCheckable(True)
        btn_freeze.clicked.connect(self._toggle_freeze_clim)
        self._btn_freeze = btn_freeze

        for w in (self._btn_pause, btn_shot, btn_freeze):
            lay.addWidget(w)
        return grp

    def _grp_display(self) -> QGroupBox:
        grp = QGroupBox("Display")
        lay = QVBoxLayout(grp)

        row_cmap = QHBoxLayout()
        row_cmap.addWidget(QLabel("Colormap:"))
        self._cmb_cmap = QComboBox()
        for c in _CMAPS:
            self._cmb_cmap.addItem(c)
        self._cmb_cmap.setCurrentText(self._cmap)
        self._cmb_cmap.currentTextChanged.connect(self._change_cmap)
        row_cmap.addWidget(self._cmb_cmap)
        lay.addLayout(row_cmap)

        row_cont = QHBoxLayout()
        row_cont.addWidget(QLabel("Contours:"))
        self._spn_contours = QSpinBox()
        self._spn_contours.setRange(0, 12)
        self._spn_contours.setValue(self._contours)
        self._spn_contours.valueChanged.connect(self._change_contours)
        row_cont.addWidget(self._spn_contours)
        lay.addLayout(row_cont)

        chk_sensors = QCheckBox("Show sensors")
        chk_sensors.setChecked(self._sensors)
        chk_sensors.toggled.connect(self._toggle_sensors)
        lay.addWidget(chk_sensors)

        return grp

    def _grp_bands(self) -> QGroupBox:
        grp = QGroupBox("Bands")
        self._bands_layout = QVBoxLayout(grp)
        self._bands_layout.setSpacing(3)

        self._band_checks: dict[str, QCheckBox] = {}
        for band_name in self._bands:
            self._add_band_checkbox(band_name)

        # Custom frequency range
        self._bands_layout.addSpacing(6)
        lbl = QLabel("Custom band (Hz):")
        lbl.setStyleSheet("color:#8888aa; font-size:10px; font-weight:600;")
        self._bands_layout.addWidget(lbl)

        row = QWidget()
        row_lay = QHBoxLayout(row)
        row_lay.setContentsMargins(0, 0, 0, 0)
        row_lay.setSpacing(4)

        self._custom_flo = QDoubleSpinBox()
        self._custom_flo.setRange(0.1, 200.0)
        self._custom_flo.setSingleStep(0.5)
        self._custom_flo.setValue(1.0)
        self._custom_flo.setDecimals(1)
        self._custom_flo.setSuffix(" Hz")
        self._custom_flo.setFixedWidth(72)
        self._custom_flo.setStyleSheet(
            "background:#16213e; color:#d0d0e8; border:1px solid #0f3460;"
            "border-radius:4px; padding:2px 4px;"
        )

        dash = QLabel("–")
        dash.setStyleSheet("color:#8888aa; font-size:11px;")

        self._custom_fhi = QDoubleSpinBox()
        self._custom_fhi.setRange(0.2, 200.0)
        self._custom_fhi.setSingleStep(0.5)
        self._custom_fhi.setValue(4.0)
        self._custom_fhi.setDecimals(1)
        self._custom_fhi.setSuffix(" Hz")
        self._custom_fhi.setFixedWidth(72)
        self._custom_fhi.setStyleSheet(self._custom_flo.styleSheet())

        btn_add = QPushButton("Add")
        btn_add.setFixedHeight(24)
        btn_add.setStyleSheet(
            "background:#0f3460; color:#d0d0e8; border:1px solid #533483;"
            "border-radius:4px; font-size:11px; padding:0 6px;"
        )
        btn_add.clicked.connect(self._add_custom_band)

        row_lay.addWidget(self._custom_flo)
        row_lay.addWidget(dash)
        row_lay.addWidget(self._custom_fhi)
        row_lay.addWidget(btn_add)
        row_lay.addStretch()
        self._bands_layout.addWidget(row)

        return grp

    def _add_band_checkbox(self, band_name: str) -> None:
        chk = QCheckBox(band_name)
        chk.setChecked(band_name in self._visible_bands)
        chk.toggled.connect(lambda checked, b=band_name: self._toggle_band(b, checked))
        self._bands_layout.addWidget(chk)
        self._band_checks[band_name] = chk

    def _add_custom_band(self) -> None:
        flo = round(self._custom_flo.value(), 1)
        fhi = round(self._custom_fhi.value(), 1)
        if flo >= fhi:
            return
        band_name = f"Custom {flo}–{fhi} Hz"
        if band_name in self._bands:
            return
        self._bands[band_name] = (flo, fhi)
        self._visible_bands.append(band_name)
        self._add_band_checkbox(band_name)
        self._rebuild_canvas()

    # Callbacks

    def _toggle_pause(self, checked: bool) -> None:
        self._paused = checked
        self._btn_pause.setText("▶  Resume" if checked else "⏸  Pause")

    def _toggle_freeze_clim(self, checked: bool) -> None:
        self._freeze_clim = checked
        self._btn_freeze.setText("🔓  Unfreeze clim" if checked else "🔒  Freeze clim")

    def _screenshot(self) -> None:
        from qtpy.QtWidgets import QFileDialog

        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        default = str(Path.home() / f"ant_topo_{ts}.png")
        path, _ = QFileDialog.getSaveFileName(self, "Save Screenshot", default, "PNG Image (*.png)")
        if not path:
            return
        self._fig.savefig(path, dpi=150, facecolor=self._fig.get_facecolor())
        self._status.showMessage(f"Screenshot saved: {Path(path).name}")

    def _change_cmap(self, cmap: str) -> None:
        self._cmap = cmap
        if self._last_data is not None and not self._paused:
            self._update_topomaps(self._last_data)

    def _change_contours(self, val: int) -> None:
        self._contours = val
        if self._last_data is not None and not self._paused:
            self._update_topomaps(self._last_data)

    def _toggle_sensors(self, checked: bool) -> None:
        self._sensors = checked
        if self._last_data is not None and not self._paused:
            self._update_topomaps(self._last_data)

    def _toggle_band(self, band_name: str, checked: bool) -> None:
        orig_order = list(self._bands.keys())
        if checked and band_name not in self._visible_bands:
            self._visible_bands = [
                b for b in orig_order if b in self._visible_bands or b == band_name
            ]
        elif not checked and band_name in self._visible_bands:
            self._visible_bands.remove(band_name)
        self._rebuild_canvas()

    # Core update logic

    def _compute_band_powers(self, data: np.ndarray) -> dict[str, np.ndarray]:
        """Compute per-channel FFT mean power for each frequency band.

        Parameters
        ----------
        data : ndarray of shape (n_channels, n_times)

        Returns
        -------
        dict mapping band label → ndarray of shape (n_topo_picks + n_interpolated,)
        """
        topo_data = data[self._topo_picks]
        if self._interp_matrix is not None:
            topo_data = np.vstack([topo_data, self._interp_matrix @ topo_data])
        n_times = topo_data.shape[1]
        win = np.hanning(n_times)
        fft_out = np.fft.rfft(topo_data * win, axis=1)
        freqs = np.fft.rfftfreq(n_times, d=1.0 / self._sfreq)
        psd = np.abs(fft_out) ** 2

        result: dict[str, np.ndarray] = {}
        for band_name, (flo, fhi) in self._bands.items():
            mask = (freqs >= flo) & (freqs <= fhi)
            if not mask.any():
                result[band_name] = np.zeros(len(topo_data))
            else:
                result[band_name] = psd[:, mask].mean(axis=1)
        return result

    def _update_topomaps(self, data: np.ndarray) -> None:
        """Redraw all visible topomaps from a raw data window."""
        band_powers = self._compute_band_powers(data)
        if self._display_alpha < 1.0:
            for band, pw in band_powers.items():
                if band not in self._bp_ema:
                    self._bp_ema[band] = pw.copy()
                else:
                    # NaN-safe: one bad window used to blank a channel for good.
                    self._bp_ema[band] = ema_step(self._bp_ema[band], pw, self._display_alpha)
                band_powers[band] = np.where(np.isfinite(pw), self._bp_ema[band], np.nan)

        freeze = getattr(self, "_freeze_clim", False)

        for band_name, ax in self._axes.items():
            powers = band_powers.get(band_name)
            if powers is None:
                continue

            if not freeze:
                # Over finite values: one NaN channel made the whole band's
                # scale NaN (NaN is truthy, so `or` did not catch it).
                finite = np.abs(powers[np.isfinite(powers)])
                vmax = (float(np.percentile(finite, 97)) if finite.size else 0.0) or 1e-20
                if self._cmap in ("RdBu_r", "RdYlBu_r", "bwr"):
                    vmin, vmax_use = -vmax, vmax
                else:
                    vmin, vmax_use = 0.0, vmax
                self._clim_cache = getattr(self, "_clim_cache", {})
                self._clim_cache[band_name] = (vmin, vmax_use)
            else:
                cache = getattr(self, "_clim_cache", {})
                vmin, vmax_use = cache.get(band_name, (-1e-20, 1e-20))

            # The previous map's artists, not ax.clear(): that rebuilt the axes,
            # their ticks and title on every frame, for a third of its cost.
            for artist in [*ax.images, *ax.collections, *ax.lines, *ax.patches, *ax.texts]:
                artist.remove()

            # Sensors drawn here where their positions are known (not the Info
            # fallback of _sensor_positions).
            own_sensors = isinstance(self._topo_pos, np.ndarray)
            try:
                # The head, nose and ears in a light colour: black disappeared on
                # the dark background (plot_topomap draws them in axes.edgecolor).
                with matplotlib.rc_context({"axes.edgecolor": _theme.TICK_TEXT}):
                    mne.viz.plot_topomap(
                        powers,
                        self._topo_pos,
                        # Given positions rather than the Info, plot_topomap takes
                        # them for EEG: MEG's "auto" extrapolation would change.
                        ch_type=self._ch_type,
                        axes=ax,
                        show=False,
                        cmap=self._cmap,
                        vlim=(vmin, vmax_use),
                        sensors=self._sensors and not own_sensors,
                        contours=self._contours,
                        res=32,
                        extrapolate="auto",
                    )
                if self._sensors and own_sensors:
                    # Light dots ringed in the background colour: MNE's black
                    # rings vanished on the dark end of a colour map.
                    ax.scatter(
                        self._topo_pos[:, 0],
                        self._topo_pos[:, 1],
                        s=7,
                        facecolor=_theme.TICK_TEXT,
                        edgecolor=_theme.BG,
                        linewidths=0.6,
                        zorder=10,
                    )
            except Exception as _e:
                ax.text(
                    0.5,
                    0.5,
                    f"Topo error:\n{_e}",
                    transform=ax.transAxes,
                    ha="center",
                    va="center",
                    color="#606080",
                    fontsize=7,
                    wrap=True,
                )

        if self._layout_pending:
            self._fig.tight_layout(pad=1.2)
            self._layout_pending = False
        self._canvas.draw_idle()

    # Public interface

    def push(self, data: np.ndarray) -> None:
        """Update all visible topomaps from a new raw data window.

        Called at ~5 fps by the Qt pump timer inside
        :meth:`~mne_rt.RTStream.record_main`.

        Parameters
        ----------
        data : ndarray of shape (n_channels, n_times)
            Raw EEG/MEG data for the current analysis window: a row per
            channel of ``info``, or a row per good channel only, as
            :meth:`mne_lsl.stream.StreamLSL.get_data` returns by default. Bad
            channels' rows are ignored either way.

        Notes
        -----
        The call is a no-op when paused (⏸ button pressed).  Band power
        is estimated via FFT and the topomaps are redrawn via
        :func:`mne.viz.plot_topomap`.
        """
        if self._paused or self._plot_info is None:
            return
        n_ch = len(self._info["ch_names"])
        if data.shape[0] != n_ch and data.shape[0] == len(self._good_rows):
            full = np.zeros((n_ch, data.shape[1]))
            full[self._good_rows] = data
            data = full
        self._last_data = data
        self._update_topomaps(data)
        now = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        self._status.showMessage(f"Updated {now}")

    def closeEvent(self, event) -> None:
        self.closed.emit()
        super().closeEvent(event)
