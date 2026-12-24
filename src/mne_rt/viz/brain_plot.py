"""Real-time 3D brain activation display.

Built on PyVista / pyvistaqt with a Qt control panel, hemisphere toggles,
surface switching, view presets, and screenshot support.

Classes
-------
BrainPlot
    Interactive real-time 3D brain surface with NF activity overlay.
"""

from __future__ import annotations

import datetime
import time
from collections import deque
from pathlib import Path
from typing import Optional, Union

import numpy as np

try:
    import pyvista as pv

    _pyvista_available = True
except ImportError:
    pv = None  # type: ignore[assignment]
    _pyvista_available = False

try:
    from pyvistaqt import BackgroundPlotter as _BackgroundPlotter

    _pyvistaqt_available = True
except ImportError:
    _BackgroundPlotter = None  # type: ignore[assignment]
    _pyvistaqt_available = False

from mne_rt._logging import logger, verbose
from mne_rt.tools import setup_surface
from mne_rt.tools.tools import (
    _flat_points,
    _fsaverage_dir,
    _has_flat_patch,
    _surface_points,
)
from mne_rt.viz import _brain_parcels, _panel, _theme
from mne_rt.viz._brain_data import N_ICO5, to_display  # noqa: F401
from mne_rt.viz._layout import _headless, fit_size, keep_geometry, restore_geometry
from mne_rt.viz._smoothing import check_smoothing, ema_step

# Constants

_CMAPS = ["hot", "plasma", "viridis", "Reds", "YlOrRd", "RdBu_r"]

_SURFACES = ["inflated", "pial", "white", "sphere", "flat"]
_UNFOLD = {"pial": 0.0, "white": 0.0, "inflated": 1.0, "flat": 2.0}
# A flat-map triangle stretched more than this spans one of the patch's cuts.
_MAX_STRETCH = 3.0

# Display modes: label shown in the scalar bar title
_DISPLAY_MODES = [
    "Source Activation",
    "Alpha Power  (8–13 Hz)",
    "Beta Power   (13–30 Hz)",
    "Theta Power  (4–8 Hz)",
    "Gamma Power  (30–80 Hz)",
    "SMR Power    (12–15 Hz)",
]

# The band each display mode shows; None is the broadband activation.
# :attr:`BrainPlot.band` hands it to the computation in record_main.
_MODE_BANDS: dict[str, Optional[tuple[float, float]]] = {
    "Source Activation": None,
    "Alpha Power  (8–13 Hz)": (8.0, 13.0),
    "Beta Power   (13–30 Hz)": (13.0, 30.0),
    "Theta Power  (4–8 Hz)": (4.0, 8.0),
    "Gamma Power  (30–80 Hz)": (30.0, 80.0),
    "SMR Power    (12–15 Hz)": (12.0, 15.0),
}

# Sulcal depth is drawn in grey under the activity, light on gyri.
_SULC_CLIM = (-1.0, 1.5)
_SULC_GREYS = (0.30, 0.82)  # grey levels of sulci and gyri

_VIEW_PRESETS: dict[str, dict] = {
    "lateral_lh": {"position": (-450, 0, 0), "focal": (0, 0, 0), "up": (0, 0, 1)},
    "lateral_rh": {"position": (450, 0, 0), "focal": (0, 0, 0), "up": (0, 0, 1)},
    "dorsal": {"position": (0, 0, 450), "focal": (0, 0, 0), "up": (0, 1, 0)},
    "frontal": {"position": (0, -450, 0), "focal": (0, 0, 0), "up": (0, 0, 1)},
    "ventral": {"position": (0, 0, -450), "focal": (0, 0, 0), "up": (0, 1, 0)},
}

# The parcels' time courses: how far back they are drawn, and the frames kept
# (five minutes at the five frames a second record_main draws).
_TRACE_SECONDS = 30.0
_HISTORY_FRAMES = 1500

# Background colour presets  (bottom_hex, top_hex)
_BACKGROUNDS: dict[str, tuple[str, str]] = {
    "Deep space": ("#040810", "#0b1628"),
    "Midnight": ("#050d1a", "#0d1b35"),
    "Slate": ("#0d1117", "#1c2333"),
    "Charcoal": ("#111111", "#1e1e1e"),
    "Black": ("#000000", "#050505"),
    "Light": ("#e8eaf0", "#ffffff"),  # publication / presentations
}

_DEFAULT_BG = "Midnight"

# The colour bar's height, a fraction of the view's.
_BAR_HEIGHT = 0.38

# vtkCornerAnnotation's corners.
_LOWER_RIGHT, _UPPER_LEFT = 1, 2


def _qt_hint() -> str:
    """The Qt binding pyvistaqt also needs, when none is installed."""
    from mne_rt.viz import _has_qt

    return "" if _has_qt() else ", and a Qt binding:  pip install 'mne-rt[pyqt6]'"


def _same_camera(a, b) -> bool:
    """Whether two camera positions are equal, to rounding."""
    return all(
        np.allclose(np.asarray(u, float), np.asarray(v, float), atol=1e-6) for u, v in zip(a, b)
    )


def _brighter(rgb: np.ndarray) -> np.ndarray:
    """An atlas colour lifted towards white, to read on the dark background."""
    return 0.55 * np.asarray(rgb, dtype=float) + 0.45


def _lut(cmap: str) -> np.ndarray:
    """256 RGB rows of a matplotlib colormap, in [0, 1]."""
    import matplotlib

    return matplotlib.colormaps[cmap](np.linspace(0.0, 1.0, 256))[:, :3]


class BrainPlot:
    """Interactive real-time 3D brain activation display.

    Renders bilateral ``fsaverage`` cortical surfaces with a colour-mapped
    activity overlay and a Qt control panel docked on the right.  Designed
    to run alongside :class:`~mne_rt.viz.NFPlot` inside a shared Qt
    event loop — call :meth:`update_from_arrays` or :meth:`update` from the
    acquisition thread's pump timer.

    Parameters
    ----------
    subjects_fs_dir : str | Path | None
        A FreeSurfer subjects directory: its ``fsaverage`` is drawn, with its
        atlases. Without one there, or with ``None``, MNE's fsaverage is,
        downloaded on first use (about 700 MB).

        .. versionchanged:: 1.4.0
           Used: MNE's fsaverage was fetched and drawn whatever it was.
    clim : tuple of float, default (0.0, 0.6)
        Initial ``(min, max)`` colour-map range for the activity overlay.
    hemi_distance : float, default 20.0
        Gap in mm between the medial walls of the two hemispheres.
    surf : {"inflated", "pial", "white", "sphere", "flat"}, default "inflated"
        Initial cortical surface geometry to display. ``"flat"`` needs
        fsaverage's flat patches, ``?h.cortex.patch.flat``, which MNE's
        fsaverage and the sample dataset's have.

        .. versionchanged:: 1.4.0
           ``"flat"`` added.
    cmap : str, default "hot"
        Initial colour map name.  Must be one of
        ``["hot", "plasma", "viridis", "Reds", "YlOrRd", "RdBu_r"]``.
    opacity : float, default 0.6
        Initial opacity of the activity overlay (0 = transparent, 1 = opaque).
    window_size : tuple of int, default (1600, 1000)
        Width × height of the render window in pixels.
        With the default, the window reopens where it was last closed;
        another size is used every time.
    display_smoothing : float, default 0.3
        EMA factor applied to the per-vertex activation arrays before each
        render, in ``(0, 1]``.  ``1.0`` disables smoothing; lower values blend
        consecutive frames so the cortical map transitions smoothly instead of
        jumping between analysis windows.
    threshold : float, default 0.0
        Activity below it is not drawn, in the units of ``clim`` (0–1).

        .. versionadded:: 1.4.0
    verbose : bool | str | None, default None
        Verbosity level. See :func:`~mne_rt.set_log_level`.

    See Also
    --------
    mne_rt.viz.NFPlot : Scrolling real-time NF signal plot.
    mne_rt.RTStream.record_main : Main NF loop that drives both plots.

    Notes
    -----
    The cortex is drawn at the resolution of an ico-5 source space: the 10 242
    vertices per hemisphere the activity is estimated on, which are the first
    10 242 of fsaverage's. Values are interpolated across each triangle. The
    full 163 842-vertex surface made every update upload sixteen times more
    data to the GPU for no extra information, about 0.2 s per frame.

    Examples
    --------
    In a session, ``nf.record_main(..., viewers=["brain"])`` opens and feeds
    it once the inverse is fitted. On its own, it opens when made:

    >>> brain = BrainPlot(subjects_fs_dir="/path/to/subjects")  # with fsaverage
    >>> brain.set_band((8, 13))  # what record_main computes: alpha power
    >>> brain.update(stc)  # one frame of an fsaverage SourceEstimate
    >>> brain.set_parcellation("aparc")  # or click a parcel on the brain
    >>> brain.select_parcel("precentral-lh")
    >>> times, values = brain.parcel_time_courses()

    .. versionadded:: 1.0.0
    """

    # The window's title, and the name its position is remembered under.
    _TITLE = "MNE-RT — Brain Activation"
    _GEOMETRY_KEY = "BrainPlot"
    _KEYS_HINT = "Keys: 1-5 views · i/p/w/h/f surface · s screenshot · r reset"

    def __init__(
        self,
        subjects_fs_dir: Union[str, Path, None] = None,
        clim: tuple[float, float] = (0.0, 0.6),
        hemi_distance: float = 20.0,
        surf: str = "inflated",
        cmap: str = "hot",
        opacity: float = 0.6,
        window_size: tuple[int, int] = (1600, 1000),
        display_smoothing: float = 0.3,
        threshold: float = 0.0,
        verbose: Union[bool, str, None] = None,
    ) -> None:
        if not _pyvista_available or not _pyvistaqt_available:
            raise ImportError(
                "pyvista and pyvistaqt are required for BrainPlot. "
                "Install them with:  pip install 'mne-rt[viz]'" + _qt_hint()
            )
        from mne_rt._logging import set_log_level

        set_log_level(verbose)

        if cmap not in _CMAPS:
            raise ValueError(f"cmap {cmap!r} not recognised.  Choose from {_CMAPS}.")
        if surf not in _SURFACES:
            raise ValueError(f"surf {surf!r} not recognised.  Choose from {_SURFACES}.")
        display_smoothing = check_smoothing(display_smoothing)

        # Found once: a surface switch or an atlas reads from it again.
        self._fs_dir = _fsaverage_dir(subjects_fs_dir)
        self._clim = list(clim)
        self._hemi_distance = hemi_distance
        self._flat_ok = _has_flat_patch(self._fs_dir.parent)
        if surf == "flat" and not self._flat_ok:
            raise FileNotFoundError(f"fsaverage in {self._fs_dir} has no flat patches.")
        start = "inflated" if surf == "flat" else surf
        self._surf: Optional[str] = start
        self._folded = "white" if surf == "white" else "pial"
        self._unfold: Optional[float] = _UNFOLD.get(start)
        self._surf_points: dict[str, np.ndarray] = {}
        self._flat_tri: Optional[np.ndarray] = None
        self._flat_frame = (np.zeros(3), 1.0, 1.0)
        self._flat_shown = False
        self._camera_3d = None
        self._camera_set = None
        self._syncing = False
        self._opacity = opacity
        self._threshold = float(threshold)
        self._cmap_idx = _CMAPS.index(cmap)
        self._hemi_visible = {"lh": True, "rh": True}
        self._bg_name = _DEFAULT_BG
        self._display_mode = _DISPLAY_MODES[0]
        self._recording = False
        self._video_writer = None
        self._video_path: Path | None = None
        self._display_alpha = float(display_smoothing)
        self._lh_ema: np.ndarray | None = None
        self._rh_ema: np.ndarray | None = None

        self._custom_band_hz: tuple[float, float] | None = None

        # Parcels: the atlas drawn, the ones followed, and every parcel's values
        # over the last frames, so that one picked has its past at once.
        self._parc: Optional[_brain_parcels.Parcellation] = None
        self._parc_cache: dict[str, _brain_parcels.Parcellation] = {}
        self._parc_actor = None
        self._parc_lines = None
        self._roi_actors: list = []  # the selected parcels' outlines
        self._selected: list[int] = []
        self._extract_mode = "mean"
        self._parc_history: deque = deque(maxlen=_HISTORY_FRAMES)
        self._trace_curves: dict = {}
        self._trace_plot = None

        logger.info("Loading %s surface …", start)
        self._load_surface(start)
        for other in self._surfaces():
            self._points(other)

        self._plotter = self._build_plotter(
            window_size, remember=tuple(window_size) == (1600, 1000)
        )
        self._add_key_bindings()
        self._add_overlays()
        self._add_picking()
        if surf == "flat":
            self.set_surface("flat")
        logger.info("BrainPlot ready.")

    # Surface management

    def _load_surface(self, surf: str) -> None:
        (
            self._hemi_offsets,
            self._scalars_full,
            self._mesh,
            self._verts_stc,
            self._nn_map,
        ) = setup_surface(
            self._fs_dir.parent,
            hemi_distance=self._hemi_distance,
            surf=surf,
            grade=5,
        )
        self._n_lh = int(self._hemi_offsets["rh"])
        t = np.clip((self._mesh["base"] - _SULC_CLIM[0]) / np.ptp(_SULC_CLIM), 0.0, 1.0)
        grey = _SULC_GREYS[0] + (_SULC_GREYS[1] - _SULC_GREYS[0]) * (1.0 - t)
        self._base_rgb = np.repeat(grey[:, np.newaxis], 3, axis=1)
        self._mesh["rgb"] = (self._base_rgb * 255).astype(np.uint8)
        self._faces = self._mesh.faces.reshape(-1, 4)[:, 1:]
        self._surf_points[surf] = np.array(self._mesh.points)

    def _surfaces(self) -> list[str]:
        """The surfaces this fsaverage has."""
        return [x for x in _SURFACES if x != "flat" or self._flat_ok]

    def _points(self, surf: str) -> np.ndarray:
        """``surf``'s vertices, placed as the display places them; read once."""
        if surf not in self._surf_points:
            if surf == "flat":
                self._surf_points[surf] = self._load_flat()
            else:
                self._surf_points[surf] = _surface_points(
                    self._fs_dir.parent, surf, hemi_distance=self._hemi_distance, grade=5
                )
        return self._surf_points[surf]

    def _load_flat(self) -> np.ndarray:
        """The flat map's vertices; sets the triangles it keeps and its frame."""
        flat, in_patch = _flat_points(
            self._fs_dir.parent, hemi_distance=self._hemi_distance, grade=5
        )
        faces = self._faces

        def longest_edge(points):
            p = points[faces]
            return np.linalg.norm(p - p[:, [1, 2, 0]], axis=2).max(axis=1)

        p0, p1, p2 = (flat[faces[:, k]] for k in range(3))
        facing = np.cross(p1 - p0, p2 - p0)[:, 2] > 0
        with np.errstate(divide="ignore", invalid="ignore"):
            stretch = longest_edge(flat) / longest_edge(self._points("inflated"))
        self._flat_tri = in_patch[faces].all(axis=1) & facing & (stretch <= _MAX_STRETCH)
        kept = flat[np.unique(faces[self._flat_tri])]
        lo, hi = kept.min(axis=0), kept.max(axis=0)
        self._flat_frame = ((lo + hi) / 2, (hi - lo)[0] / 2, (hi - lo)[1] / 2)
        return flat

    def _shown_faces(self) -> np.ndarray:
        return self._faces[self._flat_tri] if self._flat_shown else self._faces

    def _show_points(self, points: np.ndarray, flat: bool = False) -> None:
        """Move the cortex to ``points``, keeping the actor and its colours."""
        from vtkmodules.util.numpy_support import numpy_to_vtkIdTypeArray
        from vtkmodules.vtkCommonDataModel import vtkCellArray

        # PyVista >= 0.45 recomputes the normals in its filters; 0.44 drew them
        # as computed once, so they are written here.
        mapper = self._actor.mapper
        algo = mapper.GetInputAlgorithm() if mapper.GetNumberOfInputConnections(0) else None
        meshes = [self._mesh]
        drawn = None
        if algo is None or not algo.GetNumberOfInputPorts():
            drawn = mapper.GetInput()
            if drawn is not None and drawn is not self._mesh:
                meshes.append(drawn)
        redraw = flat != self._flat_shown
        if redraw:
            self._flat_shown = flat
            ids = np.ascontiguousarray(self._shown_faces(), dtype=np.int64).ravel()
            for mesh in meshes:
                cells = vtkCellArray()
                cells.SetData(3, numpy_to_vtkIdTypeArray(ids, deep=True))
                mesh.SetPolys(cells)
        self._mesh.points = points
        if drawn is not None:
            # pv.wrap makes a new object over the same arrays: write in place.
            drawn = pv.wrap(drawn)
            if drawn is not self._mesh:
                drawn.points[:] = points
                drawn.GetPoints().Modified()
            if "Normals" in drawn.point_data:
                normals = _brain_parcels.vertex_normals(points, self._shown_faces())
                drawn.point_data["Normals"][:] = normals
                drawn.GetPointData().GetNormals().Modified()
        for mesh in meshes:
            mesh.Modified()
        if redraw:
            self._draw_parcels()
        else:
            self._move_parcels()

    def _turn_camera(self, t: float) -> None:
        """From the 3-D view (``t = 0``) to facing the flat map (``t = 1``).

        A view the user chose meanwhile is kept, and turned from.
        """
        from scipy.spatial.transform import Rotation, Slerp

        current = self._plotter.camera_position
        moved = self._camera_set is not None and not _same_camera(current, self._camera_set)
        if t <= 0:
            if self._camera_3d is not None and not moved:
                self._plotter.camera_position = self._camera_3d
            self._camera_3d = self._camera_set = None
            return
        if self._camera_3d is None or moved:
            self._camera_3d = current
        pos0, focal0, up0 = (np.asarray(v, dtype=float) for v in self._camera_3d)
        s = t * t * (3.0 - 2.0 * t)
        # One rotation: blending the vectors passes through zero from some views.
        dist0 = np.linalg.norm(pos0 - focal0)
        back = (pos0 - focal0) / dist0
        right = np.cross(up0, back)
        if np.linalg.norm(right) < 1e-9:
            right = np.cross([0.0, 0.0, 1.0] if abs(back[2]) < 0.9 else [0.0, 1.0, 0.0], back)
        right /= np.linalg.norm(right)
        frame0 = np.column_stack([right, np.cross(back, right), back])
        frame = Slerp([0.0, 1.0], Rotation.from_matrix([frame0, np.eye(3)]))([s]).as_matrix()[0]
        centre, half_w, half_h = self._flat_frame
        width, height = self._plotter.window_size
        half = 1.08 * max(half_h, half_w * height / max(width, 1))
        dist_flat = half / np.tan(np.radians(self._plotter.camera.view_angle / 2))
        focal = (1 - s) * focal0 + s * centre
        dist = (1 - s) * dist0 + s * dist_flat
        self._plotter.camera_position = [
            tuple(focal + dist * frame[:, 2]),
            tuple(focal),
            tuple(frame[:, 1]),
        ]
        self._camera_set = self._plotter.camera_position

    def _apply_unfold(self, unfold: float) -> None:
        """Show the cortex ``unfold`` along folded, inflated, flat."""
        ends = (self._folded, "inflated", "flat")
        i = min(int(unfold), 1)
        frac = unfold - i
        points = self._points(ends[i])
        if frac > 0:
            points = (1.0 - frac) * points + frac * self._points(ends[i + 1])
        self._show_points(points, flat=unfold > 1)
        self._turn_camera(max(0.0, unfold - 1.0))
        self._unfold = unfold
        self._surf = {0.0: self._folded, 1.0: "inflated", 2.0: "flat"}.get(unfold)
        self._sync_surface_controls()
        self._plotter.render()

    def _sync_surface_controls(self) -> None:
        """The surface menu and unfold slider, as the surface shown."""
        combo = getattr(self, "_surf_combo", None)
        if combo is not None:
            combo.blockSignals(True)
            if self._surf is None:
                between = f"{self._folded} → inflated" if self._unfold < 1 else "inflated → flat"
                combo.setPlaceholderText(between)
                combo.setCurrentIndex(-1)
            else:
                combo.setCurrentText(self._surf)
            combo.blockSignals(False)
        slider = getattr(self, "_unfold_slider", None)
        if slider is not None:
            slider.setEnabled(self._unfold is not None)
            if self._unfold is not None:
                self._syncing = True
                try:
                    slider.setValue(int(round(self._unfold * 100)))
                finally:
                    self._syncing = False

    # Plotter construction

    def _build_plotter(
        self, window_size: tuple[int, int], remember: bool = True
    ) -> "_BackgroundPlotter":
        # pyvistaqt makes the QApplication; made here first, so the window
        # can be fitted to the screen it opens on.
        from qtpy.QtWidgets import QApplication

        QApplication.instance() or QApplication([])
        p = _BackgroundPlotter(
            # Capped before the window exists: 1600 x 1000 by default, more than
            # a laptop screen holds, and shrunk once shown it stayed off-screen.
            window_size=fit_size(*window_size),
            lighting="three lights",
            title=self._TITLE,
            toolbar=False,
            menu_bar=False,
            editor=False,
            # Rendered when there is something new (record_main's brain timer),
            # not also on pyvistaqt's own timer, five times a second regardless.
            auto_update=False,
            # Shown below, once placed: shown here, it opened at its default
            # place and then jumped to the one it was last closed at.
            show=False,
        )

        if remember and not _headless():  # where it was last closed, as the other viewers
            restore_geometry(p.app_window, keep_geometry(p.app_window, self._GEOMETRY_KEY))
        if not p.off_screen:
            p.app_window.show()

        bg_bot, bg_top = _BACKGROUNDS[_DEFAULT_BG]
        p.set_background(bg_bot, top=bg_top)

        self._add_cortex_actor(p)
        self._add_scalar_bar(p)

        # FXAA only: SSAO, SSAA and eye-dome lighting cost a weak GPU far more than
        # they add, and make offscreen VTK report errors.
        p.enable_anti_aliasing("fxaa")
        p.add_camera_orientation_widget()
        p.camera_position = "yz"
        p.camera.azimuth = 45

        self._add_control_panel(p)
        return p

    def _add_cortex_actor(self, p: "_BackgroundPlotter") -> None:
        """One actor, coloured on the CPU: the sulcal grey blended with activity.

        Two overlapping actors, one translucent, doubled the geometry, needed
        transparency sorting and flickered where the two coincided.
        """
        self._actor = p.add_mesh(
            self._mesh, scalars="rgb", rgb=True, smooth_shading=True, show_scalar_bar=False
        )
        # The array the actor draws from, written in place on each update.
        self._rgb = self._actor.mapper.dataset.point_data["rgb"]
        self._refresh_scalars(deferred=True)

    def _add_scalar_bar(self, p: "_BackgroundPlotter") -> None:
        from vtkmodules.vtkCommonCore import vtkLookupTable
        from vtkmodules.vtkRenderingAnnotation import vtkScalarBarActor

        self._bar_lut = vtkLookupTable()
        self._bar = vtkScalarBarActor()
        self._bar.SetLookupTable(self._bar_lut)
        # Centred on the view's height, as the camera centres the brain: at
        # 0.20-0.58 it sat below it.
        self._bar.SetPosition(0.02, (1.0 - _BAR_HEIGHT) / 2)
        self._bar.SetWidth(0.04)
        self._bar.SetHeight(_BAR_HEIGHT)
        self._bar.SetNumberOfLabels(0)
        p.add_actor(self._bar)
        self._update_scalar_bar()

    def _update_scalar_bar(self) -> None:
        lut = _lut(_CMAPS[self._cmap_idx])
        self._bar_lut.SetNumberOfTableValues(len(lut))
        for i, (r, g, b) in enumerate(lut):
            self._bar_lut.SetTableValue(i, r, g, b, 1.0)
        self._bar_lut.SetRange(*self._clim)
        self._bar_lut.Build()

    # Qt control panel

    def _add_control_panel(self, p: "_BackgroundPlotter") -> None:
        """Dock the controls on the right of the brain, in the viewers' shared look."""
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import (
            QCheckBox,
            QComboBox,
            QDockWidget,
            QDoubleSpinBox,
            QLabel,
            QListWidget,
            QPushButton,
            QScrollArea,
            QVBoxLayout,
            QWidget,
        )

        panel = QWidget()
        root = QVBoxLayout(panel)
        root.setSpacing(8)
        root.setContentsMargins(6, 6, 6, 6)

        def hint(text: str) -> QLabel:
            lbl = QLabel(text, panel)
            lbl.setWordWrap(True)
            lbl.setStyleSheet(f"color:{_panel.HINT}; font-size:10px;")
            return lbl

        def labelled(lay, name: str, widget) -> None:
            """``name`` with ``widget`` beside it, on one row."""
            r, rl = _panel.row(panel)
            rl.addWidget(_panel.key_label(name, r))
            rl.addWidget(widget, 1)
            lay.addWidget(r)

        def slider(lay, name: str, val: float, on_change, fmt="{:.2f}"):
            """A 0-1 slider in steps of 0.01, its value shown beside its name."""
            value = _panel.value_label(fmt.format(val), panel)
            r, rl = _panel.row(panel)
            rl.addWidget(_panel.key_label(name, r))
            rl.addWidget(value)
            lay.addWidget(r)
            sl = _panel.slider(panel, 0, 100, int(round(val * 100)))

            def changed(v: int) -> None:
                value.setText(fmt.format(v / 100.0))
                on_change(v / 100.0)

            sl.valueChanged.connect(changed)
            lay.addWidget(sl)
            return sl

        self._add_panel_groups(root, panel)

        lay = _panel.group(root, "View")
        self._surf_combo = QComboBox(panel)
        self._surf_combo.addItems(self._surfaces())
        self._surf_combo.setCurrentText(self._surf)
        self._surf_combo.currentTextChanged.connect(self.set_surface)
        labelled(lay, "Surface", self._surf_combo)
        self._unfold_slider = slider(
            lay,
            "Unfold",
            self._unfold or 0.0,
            lambda u: None if self._syncing else self.set_unfold(u),
        )
        if self._flat_ok:
            self._unfold_slider.setMaximum(200)
        self._unfold_slider.setToolTip(
            "From the folded surface (pial, or white once chosen) to the inflated one"
            + (", then flat" if self._flat_ok else "")
        )
        self._unfold_slider.setEnabled(self._unfold is not None)

        r, rl = _panel.row(panel, spacing=3)
        r.setStyleSheet("QPushButton { padding: 2px 0px; min-width: 0px; }")
        for label, key, tip in [
            ("L", "lateral_lh", "Left lateral  (1)"),
            ("R", "lateral_rh", "Right lateral  (2)"),
            ("D", "dorsal", "Dorsal, from above  (3)"),
            ("F", "frontal", "Frontal  (4)"),
            ("V", "ventral", "Ventral, from below  (5)"),
        ]:
            btn = QPushButton(label, r)
            btn.setToolTip(tip)
            btn.setFixedHeight(26)
            btn.clicked.connect(lambda _=False, k=key: self._set_view(k))
            rl.addWidget(btn)
        lay.addWidget(r)

        bg_combo = QComboBox(panel)
        bg_combo.addItems(list(_BACKGROUNDS))
        bg_combo.setCurrentText(_DEFAULT_BG)

        def _on_bg(name: str) -> None:
            self._bg_name = name
            bot, top = _BACKGROUNDS[name]
            p.set_background(bot, top=top)
            p.render()

        bg_combo.currentTextChanged.connect(_on_bg)
        labelled(lay, "Background", bg_combo)

        lay = _panel.group(root, "Activity")
        # What the live display computes: a band, or activation. In a box of its
        # own, which a view of other data (EvokedBrainPlot) leaves out.
        self._band_box = QWidget(panel)
        outer, lay = lay, QVBoxLayout(self._band_box)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        outer.addWidget(self._band_box)
        self._mode_combo = QComboBox(panel)
        self._mode_combo.addItems(_DISPLAY_MODES)
        self._mode_combo.setCurrentText(self._display_mode)
        self._mode_combo.currentTextChanged.connect(self.set_display_mode)
        lay.addWidget(self._mode_combo)

        r, rl = _panel.row(panel, spacing=3)
        self._custom_lo_spin = QDoubleSpinBox(r)
        self._custom_lo_spin.setRange(0.5, 200.0)
        self._custom_lo_spin.setValue(13.0)
        self._custom_hi_spin = QDoubleSpinBox(r)
        self._custom_hi_spin.setRange(1.0, 500.0)
        self._custom_hi_spin.setValue(30.0)
        for spin in (self._custom_lo_spin, self._custom_hi_spin):
            spin.setDecimals(1)
        set_band = QPushButton("Set band", r)

        def _on_set_band() -> None:
            lo, hi = self._custom_lo_spin.value(), self._custom_hi_spin.value()
            if lo < hi:  # an empty band is ignored
                self.set_custom_band(lo, hi)

        set_band.clicked.connect(_on_set_band)
        clear_band = QPushButton("Clear", r)
        clear_band.setToolTip("Back to the band of the menu above")
        clear_band.clicked.connect(self.clear_custom_band)
        rl.addWidget(self._custom_lo_spin, 1)
        rl.addWidget(_panel.key_label("–", r))
        rl.addWidget(self._custom_hi_spin, 1)
        rl.addWidget(_panel.key_label("Hz", r))
        lay.addWidget(r)
        r, rl = _panel.row(panel, spacing=3)
        rl.addWidget(set_band, 1)
        rl.addWidget(clear_band)
        lay.addWidget(r)
        self._custom_band_lbl = hint("")
        lay.addWidget(self._custom_band_lbl)
        lay.addWidget(hint("Activation, or source power in a band; from the next window."))
        lay = outer

        cmap_combo = QComboBox(panel)
        cmap_combo.addItems(_CMAPS)
        cmap_combo.setCurrentText(_CMAPS[self._cmap_idx])

        def _on_cmap(name: str) -> None:
            self._cmap_idx = _CMAPS.index(name)
            self._update_scalar_bar()
            self._refresh_scalars()

        cmap_combo.currentTextChanged.connect(_on_cmap)
        labelled(lay, "Colormap", cmap_combo)

        def _on_clim(i: int, v: float) -> None:
            self._clim[i] = v
            self._update_scalar_bar()
            self._refresh_scalars()

        slider(lay, "Max", self._clim[1], lambda v: _on_clim(1, v))
        slider(lay, "Min", self._clim[0], lambda v: _on_clim(0, v))

        def _set(attr: str, v: float) -> None:
            setattr(self, attr, v)
            self._refresh_scalars()

        slider(lay, "Opacity", self._opacity, lambda v: _set("_opacity", v))
        slider(lay, "Threshold", self._threshold, lambda v: _set("_threshold", v))

        r, rl = _panel.row(panel)
        rl.addWidget(_panel.key_label("Show on", r))
        for hemi, text in (("lh", "Left"), ("rh", "Right")):
            cb = QCheckBox(text, r)
            cb.setChecked(True)

            def _on_hemi(state: int, hemi: str = hemi) -> None:
                self._hemi_visible[hemi] = bool(state)
                self._refresh_scalars()

            cb.stateChanged.connect(_on_hemi)
            rl.addWidget(cb)
        lay.addWidget(r)

        lay = _panel.group(root, "Parcels")
        self._parc_combo = QComboBox(panel)
        self._parc_combo.addItems(["None", *_brain_parcels.PARCELLATIONS.values()])
        self._parc_combo.currentTextChanged.connect(self._on_atlas)
        labelled(lay, "Atlas", self._parc_combo)
        self._parc_status_lbl = hint("Click a parcel on the brain to follow its activity.")
        lay.addWidget(self._parc_status_lbl)

        self._parc_list = QListWidget(panel)
        self._parc_list.setMaximumHeight(120)
        self._parc_list.setToolTip("Double-click to remove")
        self._parc_list.setStyleSheet(
            f"QListWidget {{ background:{_theme.BG}; border:1px solid {_panel.BORDER};"
            f" font-size:11px; color:{_panel.TEXT}; }}"
        )
        self._parc_list.itemDoubleClicked.connect(
            lambda item: self.select_parcel(item.text(), selected=False)
        )
        lay.addWidget(self._parc_list)

        mode_combo = self._extract_combo = QComboBox(panel)
        mode_combo.addItems(_brain_parcels.EXTRACT_MODES)
        mode_combo.setToolTip("Each parcel's value: the mean or the largest of its vertices'")
        mode_combo.currentTextChanged.connect(self.set_extract_mode)
        clear_parcels = QPushButton("Clear", panel)
        clear_parcels.clicked.connect(self.clear_parcels)
        r, rl = _panel.row(panel)
        rl.addWidget(_panel.key_label("Value", r))
        rl.addWidget(mode_combo, 1)
        rl.addWidget(clear_parcels)
        lay.addWidget(r)

        lay = _panel.group(root, "Actions")
        reset_btn = self._reset_btn = QPushButton("Reset activity  (r)", panel)
        reset_btn.clicked.connect(self.reset_activity)
        shot_btn = QPushButton("Screenshot  (s)", panel)
        shot_btn.clicked.connect(lambda: self.screenshot())
        lay.addWidget(reset_btn)
        lay.addWidget(shot_btn)

        # Menus and fields that fit the panel: sized to their longest item, the
        # display modes' widened it past its 230 px and clipped every row.
        for box in (*panel.findChildren(QComboBox), *panel.findChildren(QDoubleSpinBox)):
            box.setMinimumWidth(60)

        root.addStretch()
        keys = self._KEYS_HINT if self._flat_ok else self._KEYS_HINT.replace("/f ", " ")
        root.addWidget(hint(keys))
        self._show_band_status()

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(230)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(panel)
        scroll.setStyleSheet(_panel.QSS)

        dock = QDockWidget("Brain Controls")
        dock.setWidget(scroll)
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable,
        )
        p.app_window.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock)
        self._add_trace_dock(p)
        # The window frame and dock titles in the panel's colour, not the system's
        # light grey. Not the whole QSS: the render view is a QWidget too.
        p.app_window.setStyleSheet(
            f"QMainWindow {{ background: {_panel.BG}; }}"
            f"QDockWidget {{ color: {_panel.TEXT}; font-weight: bold; }}"
            f"QDockWidget::title {{ background: {_panel.BG}; padding: 6px; }}"
            # The dock buttons' dark icons vanished on the dark title: a lighter ground.
            "QDockWidget::float-button, QDockWidget::close-button"
            f" {{ background: {_panel.DIM}; border-radius: 3px; }}"
        )

    def _add_panel_groups(self, root, panel) -> None:
        """Groups a subclass puts at the top of the panel; none here."""

    def _trace_x_range(self) -> tuple[float, float]:
        """The time courses' time axis: the last seconds, up to now."""
        return -_TRACE_SECONDS, 0.0

    def _add_trace_dock(self, p: "_BackgroundPlotter") -> None:
        """The selected parcels' time courses, docked below the brain."""
        import pyqtgraph as pg
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import QDockWidget

        widget = pg.PlotWidget(background=_theme.BG)
        widget.setMinimumHeight(170)
        plot = self._trace_plot = widget.getPlotItem()
        _theme.style_axes(plot, _theme.pixel_ratio(widget))
        _theme.show_grid(plot, alpha=0.15)
        plot.setMenuEnabled(False)
        plot.setMouseEnabled(x=False, y=False)
        plot.setXRange(*self._trace_x_range(), padding=0.0)
        plot.enableAutoRange(axis="y")
        _theme.axis_label(plot, "bottom", "Time (s)")
        self._trace_legend = _theme.add_legend(plot)
        self._trace_curves: dict[int, object] = {}

        dock = self._trace_dock = QDockWidget("Parcel time courses")
        dock.setWidget(widget)
        dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QDockWidget.DockWidgetFeature.DockWidgetClosable,
        )
        p.app_window.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock)
        dock.hide()  # until a parcel is picked
        self._label_traces()

    def _add_key_bindings(self) -> None:
        p = self._plotter
        p.add_key_event("1", lambda: self._set_view("lateral_lh"))
        p.add_key_event("2", lambda: self._set_view("lateral_rh"))
        p.add_key_event("3", lambda: self._set_view("dorsal"))
        p.add_key_event("4", lambda: self._set_view("frontal"))
        p.add_key_event("5", lambda: self._set_view("ventral"))
        p.add_key_event("s", self.screenshot)
        p.add_key_event("r", self.reset_activity)
        p.add_key_event("i", lambda: self.set_surface("inflated"))
        p.add_key_event("p", lambda: self.set_surface("pial"))
        p.add_key_event("w", lambda: self.set_surface("white"))
        p.add_key_event("h", lambda: self.set_surface("sphere"))
        if self._flat_ok:
            p.add_key_event("f", lambda: self.set_surface("flat"))

    def _add_overlays(self) -> None:
        # Both are vtkCornerAnnotations, whose text is set per corner: SetInput,
        # a vtkTextActor's, made record_video raise.
        self._rec_label = self._plotter.add_text(
            "",
            position="lower_right",
            font_size=12,
            color="#FF4444",
        )
        # The parcel last clicked.
        self._pick_label = self._plotter.add_text(
            "", position="upper_left", font_size=11, color=_theme.LABEL_TEXT
        )

    # Internal helpers

    def _refresh_scalars(self, deferred: bool = False) -> None:
        """Colour the cortex: activity over the sulcal grey, where it is shown.

        Activity is shown where it is finite, at least the threshold, and in a
        visible hemisphere; the opacity sets how much of the grey it covers.
        """
        v = self._scalars_full
        lo, hi = self._clim
        with np.errstate(invalid="ignore"):
            shown = np.isfinite(v) & (v >= self._threshold)
            t = np.clip((v - lo) / ((hi - lo) or 1.0), 0.0, 1.0)
        if not self._hemi_visible["lh"]:
            shown[: self._n_lh] = False
        if not self._hemi_visible["rh"]:
            shown[self._n_lh :] = False
        idx = np.nan_to_num(t * 255.0).astype(np.intp)
        w = (self._opacity * shown)[:, np.newaxis]
        rgb = self._base_rgb * (1.0 - w) + _lut(_CMAPS[self._cmap_idx])[idx] * w
        self._rgb[:] = (rgb * 255.0).astype(np.uint8)
        if not deferred:
            self._plotter.render()

    def _set_view(self, preset: str) -> None:
        if preset not in _VIEW_PRESETS:
            return
        v = _VIEW_PRESETS[preset]
        self._plotter.camera_position = [v["position"], v["focal"], v["up"]]
        self._plotter.render()

    # Parcels

    def _on_atlas(self, text: str) -> None:
        """The atlas menu: an error is shown, not raised, as it would end a
        session from inside a Qt slot."""
        atlases = {v: k for k, v in _brain_parcels.PARCELLATIONS.items()}
        try:
            self.set_parcellation(atlases.get(text))
        except Exception as exc:
            logger.warning("Loading the %s atlas failed: %s", text, exc)
            self.set_parcellation(None)
            self._parc_status_lbl.setText(f"{text} could not be loaded: {exc}")

    @verbose
    def set_parcellation(self, parc: Optional[str], verbose=None) -> None:
        """Draw an atlas's parcels on the cortex, or none.

        Clicking a parcel then plots its activity over time, below the brain
        (see :meth:`select_parcel`).

        Parameters
        ----------
        parc : {"aparc", "aparc.a2009s"} | None
            fsaverage's Desikan-Killiany or Destrieux atlas, or ``None`` for
            no parcels.
        verbose : bool | str | None, default None
            Verbosity level. See :func:`~mne_rt.set_log_level`.

        Notes
        -----
        .. versionadded:: 1.4.0
        """
        if parc is not None and parc not in _brain_parcels.PARCELLATIONS:
            raise ValueError(
                f"parc must be one of {list(_brain_parcels.PARCELLATIONS)} or None, got {parc!r}."
            )
        if parc == self.parcellation:
            return
        self.clear_parcels()
        self._remove_parc_actors()
        self._parc = None
        self._parc_history.clear()
        try:
            if parc is not None:
                logger.info("Loading parcellation %r …", parc)
                if parc not in self._parc_cache:
                    self._parc_cache[parc] = _brain_parcels.load_parcellation(parc, self._fs_dir)
                self._parc = self._parc_cache[parc]
                self._draw_parcels()
        finally:
            # The menu says what is drawn, set from code or not loaded too.
            self._set_menu(
                self._parc_combo, _brain_parcels.PARCELLATIONS.get(self.parcellation, "None")
            )
            self._show_parcel_status()
        self._plotter.render()

    @staticmethod
    def _set_menu(combo, text: str) -> None:
        """Show ``text`` in a menu without acting on it again."""
        if combo is not None and combo.currentText() != text:
            combo.blockSignals(True)
            combo.setCurrentText(text)
            combo.blockSignals(False)

    @property
    def parcellation(self) -> Optional[str]:
        """The atlas drawn on the cortex (``"aparc"``, ``"aparc.a2009s"``), or ``None``."""
        return None if self._parc is None else self._parc.name

    @verbose
    def select_parcel(self, name: str, selected: bool = True, verbose=None) -> None:
        """Follow a parcel's activity over time, or stop.

        Selected parcels are outlined on the cortex in their atlas colour, and
        their time courses drawn in it below the brain, over the last
        30 seconds — from before they were selected, too.

        Parameters
        ----------
        name : str
            The parcel's label name in the atlas, e.g. ``"precentral-lh"``.
        selected : bool
            ``False`` stops following it.
        verbose : bool | str | None, default None
            Verbosity level. See :func:`~mne_rt.set_log_level`.

        Notes
        -----
        .. versionadded:: 1.4.0
        """
        if self._parc is None:
            raise RuntimeError("No parcellation is drawn: call set_parcellation first.")
        idx = self._parc.index(name)
        if selected == (idx in self._selected):
            return
        if selected:
            self._selected.append(idx)
        else:
            self._selected.remove(idx)
        logger.info("BrainPlot %s %s", "follows" if selected else "no longer follows", name)
        self._selection_changed()

    @verbose
    def clear_parcels(self, verbose=None) -> None:
        """Stop following every parcel.

        Parameters
        ----------
        verbose : bool | str | None, default None
            Verbosity level. See :func:`~mne_rt.set_log_level`.
        """
        if not self._selected:
            return
        self._selected.clear()
        self._selection_changed()

    @property
    def selected_parcels(self) -> list[str]:
        """The parcels followed, in the order they were selected."""
        return [self._parc.names[i] for i in self._selected] if self._parc else []

    @verbose
    def set_extract_mode(self, mode: str, verbose=None) -> None:
        """Choose how a parcel's value is taken from its vertices'.

        Applies to the whole time course, past included.

        Parameters
        ----------
        mode : {"mean", "max"}
            The mean or the largest of its vertices' values, as the modes of
            :func:`mne.extract_label_time_course` of the same names.
        verbose : bool | str | None, default None
            Verbosity level. See :func:`~mne_rt.set_log_level`.

        Notes
        -----
        .. versionadded:: 1.4.0
        """
        if mode not in _brain_parcels.EXTRACT_MODES:
            raise ValueError(f"mode must be one of {_brain_parcels.EXTRACT_MODES}, got {mode!r}.")
        self._extract_mode = mode
        self._set_menu(getattr(self, "_extract_combo", None), mode)  # set from code
        logger.info("BrainPlot parcel values → %s", mode)
        self._draw_traces()

    def parcel_time_courses(self) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        """The selected parcels' values over the frames kept.

        Returns
        -------
        times : ndarray, shape (n_frames,)
            Seconds, relative to the latest frame (so 0 and below).
        values : dict of str to ndarray, shape (n_frames,)
            Each selected parcel's value in every frame, by the current
            :meth:`set_extract_mode`, in the units of the values shown
            multiplied by ``scale`` (see :meth:`update_from_arrays`).

        Notes
        -----
        .. versionadded:: 1.4.0
        """
        if not self._parc_history or self._parc is None:
            return np.empty(0), {name: np.empty(0) for name in self.selected_parcels}
        times = np.array([t for t, _ in self._parc_history])
        values = np.array([frame[self._extract_mode] for _, frame in self._parc_history])
        return times - times[-1], {self._parc.names[i]: values[:, i] for i in self._selected}

    def _record_parcels(self, lh: np.ndarray, rh: np.ndarray, scale: float) -> None:
        """One frame of every parcel's value, both ways, for the time courses."""
        values = np.concatenate([lh, rh]) * scale
        frame = {m: self._parc.parcel_values(values, m) for m in _brain_parcels.EXTRACT_MODES}
        self._parc_history.append((time.monotonic(), frame))
        self._draw_traces()

    def _border_geometry(self):
        """Points, all triangles, normals, and on a flat map the segments kept."""
        points = np.asarray(self._mesh.points)
        normals = _brain_parcels.vertex_normals(points, self._shown_faces())
        shown = None
        if self._flat_shown:
            shown = np.flatnonzero(self._flat_tri[self._parc.seg_tri].all(axis=1))
        return points, self._faces, normals, shown

    def _outline_points(self, parcels, lift, geometry) -> np.ndarray:
        """The segments along ``parcels``' edges, ``lift`` mm off the cortex."""
        points, faces, normals, shown = geometry
        seg = np.flatnonzero(np.isin(self._parc.seg_parcels, parcels).any(axis=1))
        if shown is not None:
            seg = np.intersect1d(seg, shown)
        return self._parc.border_points(points, faces, lift, segments=seg, normals=normals)

    def _draw_parcels(self) -> None:
        """The atlas's borders, and the selected parcels' outlines, on the cortex."""
        self._remove_parc_actors()
        if self._parc is None:
            return
        geometry = self._border_geometry()
        points, faces, normals, shown = geometry
        ends = self._parc.border_points(points, faces, normals=normals, segments=shown)
        # Fainter while parcels are followed: their outlines are what matters then.
        opacity = 0.4 if self._selected else 0.7
        self._parc_actor, self._parc_lines = self._add_lines(
            ends, color="white", width=1.5, opacity=opacity
        )
        self._draw_outlines(geometry)

    def _draw_outlines(self, geometry) -> None:
        # As tubes, whose shaded rims keep the atlas colour readable over any colour
        # map.
        for k, i in enumerate(self._selected):
            actor, _ = self._add_lines(
                self._outline_points([i], 0.6 + 0.05 * k, geometry),
                color=_brighter(self._parc.colors[i]),
                width=5.0,
                join=True,
            )
            self._roi_actors.append(actor)

    def _move_parcels(self) -> None:
        """Move the atlas borders in place; re-adding them made the slider stutter."""
        if self._parc is None or self._parc_lines is None:
            self._draw_parcels()
            return
        geometry = self._border_geometry()
        points, faces, normals, shown = geometry
        ends = self._parc.border_points(points, faces, normals=normals, segments=shown)
        self._parc_lines.points = np.asarray(ends, dtype=np.float32)
        self._parc_lines.Modified()
        for actor in self._roi_actors:
            self._plotter.remove_actor(actor)
        self._roi_actors = []
        self._draw_outlines(geometry)

    def _add_lines(self, ends, color, width=1.5, opacity=1.0, join=False):
        """Line segments from row ``2 i`` to ``2 i + 1`` of ``ends``, drawn over the cortex.

        ``join`` makes them polylines, drawn as tubes: wide, as separate flat
        segments, they were beaded at every joint.
        """
        n = len(ends) // 2
        conn = np.empty((n, 3), dtype=np.int_)
        conn[:, 0] = 2
        conn[:, 1] = np.arange(0, 2 * n, 2)
        conn[:, 2] = conn[:, 1] + 1
        lines = pv.PolyData(np.asarray(ends, dtype=np.float32), lines=conn.ravel())
        if join:  # a segment's ends are its neighbours' exactly
            lines = lines.clean().strip()
        actor = self._plotter.add_mesh(
            lines,
            color=color,
            line_width=width * self._pixel_ratio(),
            opacity=opacity,
            show_scalar_bar=False,
            pickable=False,
            reset_camera=False,
            render_lines_as_tubes=join,
        )
        # Drawn in front of the triangles they lie on, not fighting them for depth.
        mapper = actor.GetMapper()
        mapper.SetResolveCoincidentTopologyToPolygonOffset()
        mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0.0, -4.0)
        return actor, lines

    def _pixel_ratio(self) -> float:
        """Device pixels per logical one: VTK's line widths are in device pixels,
        and on a HiDPI screen came out half as wide as meant."""
        view = self._plotter.interactor
        width = view.width() if view is not None else 0
        if width <= 0:
            return 1.0
        return max(1.0, self._plotter.ren_win.GetSize()[0] / width)

    def _remove_parc_actors(self) -> None:
        if self._parc_actor is not None:
            self._plotter.remove_actor(self._parc_actor)
            self._parc_actor = None
            self._parc_lines = None
        for actor in self._roi_actors:
            self._plotter.remove_actor(actor)
        self._roi_actors = []

    def _selection_changed(self) -> None:
        import pyqtgraph as pg
        from qtpy.QtGui import QColor, QIcon, QPixmap
        from qtpy.QtWidgets import QListWidgetItem

        self._draw_parcels()
        colors = {
            i: tuple(int(c) for c in _brighter(self._parc.colors[i]) * 255) for i in self._selected
        }
        self._parc_list.clear()
        for i in self._selected:
            swatch = QPixmap(10, 10)
            swatch.fill(QColor(*colors[i]))
            self._parc_list.addItem(QListWidgetItem(QIcon(swatch), self._parc.names[i]))

        plot = self._trace_plot
        for curve in self._trace_curves.values():
            plot.removeItem(curve)
            self._trace_legend.removeItem(curve)
        px = _theme.pixel_ratio(plot.getViewWidget())
        self._trace_curves = {
            i: plot.plot(pen=pg.mkPen(color=colors[i], width=2.0 * px), name=self._parc.names[i])
            for i in self._selected
        }
        if self._pick_label.GetText(_UPPER_LEFT) not in self.selected_parcels:
            self._pick_label.SetText(_UPPER_LEFT, "")  # let go of: no longer named
        if self._selected and self._trace_dock.isHidden():
            from qtpy.QtCore import Qt

            self._trace_dock.show()
            # A strip below the brain, not the half of the window it took.
            win = self._plotter.app_window
            win.resizeDocks(
                [self._trace_dock], [max(170, win.height() // 4)], Qt.Orientation.Vertical
            )
        self._draw_traces()
        self._show_parcel_status()
        self._plotter.render()

    def _draw_traces(self) -> None:
        if not self._trace_curves:
            return
        times, values = self.parcel_time_courses()
        for i, curve in self._trace_curves.items():
            curve.setData(times, values[self._parc.names[i]])

    def _label_traces(self) -> None:
        """The time courses' axis: what the brain shows, as it does."""
        if self._trace_plot is not None:
            _theme.axis_label(self._trace_plot, "left", self.display_mode.split("(")[0].strip())

    def _show_parcel_status(self) -> None:
        lbl = self._parc_status_lbl
        if self._parc is None:
            lbl.setText("Choose an atlas, then click a parcel to follow its activity.")
        elif not self._selected:
            lbl.setText(f"{self._parc.n_parcels} parcels: click one on the brain to follow it.")
        else:
            lbl.setText(f"Following {len(self._selected)} of {self._parc.n_parcels} parcels.")

    def _add_picking(self) -> None:
        """A click on the cortex, without dragging, picks the parcel under it."""
        iren = self._plotter.iren
        if iren is None:  # off screen
            return
        press = [None]

        def _on_press(*_) -> None:
            press[0] = iren.get_event_position()

        def _on_release(*_) -> None:
            pos = iren.get_event_position()
            if press[0] is not None and max(abs(a - b) for a, b in zip(pos, press[0])) <= 3:
                self._pick(*pos)  # a drag turns the brain instead
            press[0] = None

        iren.add_observer("LeftButtonPressEvent", _on_press)
        iren.add_observer("LeftButtonReleaseEvent", _on_release)

    def _pick(self, x: int, y: int) -> Optional[str]:
        """Select, or deselect, the parcel at display position ``(x, y)``."""
        if self._parc is None:
            return None
        from vtkmodules.vtkRenderingCore import vtkCellPicker

        picker = vtkCellPicker()
        picker.SetTolerance(0.0005)
        picker.PickFromListOn()
        picker.AddPickList(self._actor)
        if not picker.Pick(x, y, 0, self._plotter.renderer) or picker.GetPointId() < 0:
            return None
        idx = int(self._parc.vertex_parcel[picker.GetPointId()])
        if idx < 0:  # the medial wall
            return None
        name = self._parc.names[idx]
        self._pick_label.SetText(_UPPER_LEFT, name)
        self.select_parcel(name, selected=idx not in self._selected)
        return name

    # Custom frequency band

    def set_custom_band(self, lo: float, hi: float) -> None:
        """Show source power in ``lo``–``hi`` Hz, from the next window on.

        Parameters
        ----------
        lo, hi : float
            Band edges in Hz, ``lo < hi``.
        """
        if not 0 < lo < hi:
            raise ValueError(f"Need 0 < lo < hi, got ({lo}, {hi}).")
        # On top of the display mode, which stays as it was: Clear goes back to it.
        self._custom_band_hz = (float(lo), float(hi))
        self._show_band_status()
        self._reset_smoothing()
        logger.info("BrainPlot custom band → %.1f–%.1f Hz", lo, hi)

    def set_band(self, band: tuple[float, float] | None) -> None:
        """Show activation (``None``) or source power in ``band``, in Hz.

        A band that one of the display modes covers selects that mode; any
        other becomes a custom band.

        Parameters
        ----------
        band : tuple of float | None
            ``(low, high)`` in Hz, e.g. ``(8, 13)``; ``None`` shows the
            source activation.
        """
        if band is None:
            self.set_display_mode("Source Activation")
            return
        band = (float(band[0]), float(band[1]))
        for mode, mode_band in _MODE_BANDS.items():
            if mode_band == band:
                self.set_display_mode(mode)
                return
        self.set_custom_band(*band)

    def clear_custom_band(self) -> None:
        """Go back to the display mode's own band."""
        self._custom_band_hz = None
        self._show_band_status()
        self._reset_smoothing()
        logger.info("BrainPlot custom band cleared")

    @property
    def custom_band(self) -> tuple[float, float] | None:
        """Active custom frequency band ``(lo, hi)`` in Hz, or ``None``."""
        return self._custom_band_hz

    @property
    def band(self) -> tuple[float, float] | None:
        """What to compute for the display: a band in Hz, or ``None`` for activation.

        The custom band when one is set, else the display mode's.
        :meth:`~mne_rt.RTStream.record_main` reads it for every window, so the
        controls change what is computed, not just the label.
        """
        if self._custom_band_hz is not None:
            return self._custom_band_hz
        return _MODE_BANDS.get(self._display_mode)

    def _reset_smoothing(self) -> None:
        # What is shown changes meaning: blending in the old values would put
        # the previous band's map under the new label for the next frames.
        self._lh_ema = None
        self._rh_ema = None
        # Nor do the parcels' past values read on the new axis.
        self._parc_history.clear()
        self._draw_traces()
        self._label_traces()

    def _show_band_status(self) -> None:
        lbl = getattr(self, "_custom_band_lbl", None)
        if lbl is None:
            return
        if self._custom_band_hz is None:
            lbl.setText("Or a band of your own; Clear goes back to the menu's.")
            lbl.setStyleSheet(f"color:{_panel.HINT}; font-size:10px;")
        else:
            lo, hi = self._custom_band_hz
            lbl.setText(f"Showing {lo:.1f}–{hi:.1f} Hz")
            lbl.setStyleSheet(f"color:{_panel.VALUE}; font-size:10px; font-weight:bold;")

    # Public interface

    @verbose
    def set_surface(self, surf: str, verbose=None) -> None:
        """Switch the cortical surface geometry.

        Parameters
        ----------
        surf : {"inflated", "pial", "white", "sphere", "flat"}
            Target surface geometry. ``"pial"`` and ``"white"`` also become the
            folded end of :meth:`set_unfold`. ``"flat"`` turns the view to face
            the flat map; another surface turns it back.

            .. versionchanged:: 1.4.0
               ``"flat"`` added.
        verbose : bool | str | None, default None
            Verbosity level. See :func:`~mne_rt.set_log_level`.

            .. versionadded:: 1.4.0
        """
        if surf not in _SURFACES:
            raise ValueError(f"surf {surf!r} not recognised.  Choose from {_SURFACES}.")
        if surf == "flat" and not self._flat_ok:
            raise FileNotFoundError(f"fsaverage in {self._fs_dir} has no flat patches.")
        if surf in ("pial", "white"):
            self._folded = surf
        if surf == self._surf:
            self._sync_surface_controls()
            return
        logger.info("Switching surface: %s → %s", self._surf or "a blend", surf)
        if surf != "sphere":
            self._apply_unfold(_UNFOLD[surf])
            return
        self._show_points(self._points("sphere"))
        self._turn_camera(0.0)
        self._surf, self._unfold = "sphere", None
        self._sync_surface_controls()
        self._plotter.render()

    @verbose
    def set_unfold(self, unfold: float, verbose=None) -> None:
        """Unfold the cortex: from folded, to inflated, to flat.

        Parameters
        ----------
        unfold : float
            ``0`` shows the folded surface (``"pial"``, or ``"white"`` once
            chosen with :meth:`set_surface`), ``1`` the inflated one and ``2``
            the flat map; a value between moves each vertex that far from one
            to the next, so that ``0.5`` is half inflated. Past ``1``, the view
            turns to face the flat map, which leaves out the medial wall; below
            it again, the view comes back. The View panel's Unfold slider sets
            it.
        verbose : bool | str | None, default None
            Verbosity level. See :func:`~mne_rt.set_log_level`.

        Notes
        -----
        Values past ``1`` need fsaverage's flat patches,
        ``?h.cortex.patch.flat``, which MNE's fsaverage and the sample
        dataset's have.

        .. versionadded:: 1.4.0
        """
        unfold = float(unfold)
        top = 2.0 if self._flat_ok else 1.0
        if not 0.0 <= unfold <= 2.0:
            raise ValueError(f"unfold must be between 0 and 2, got {unfold}")
        if unfold > top:
            raise FileNotFoundError(
                f"fsaverage in {self._fs_dir} has no flat patches: unfold goes to 1."
            )
        if abs(unfold - round(unfold)) < 1e-4:
            unfold = float(round(unfold))
        if self._unfold is not None and abs(unfold - self._unfold) < 1e-4:
            return
        self._apply_unfold(unfold)

    @property
    def unfold(self) -> Optional[float]:
        """How far the cortex is unfolded (see :meth:`set_unfold`); ``None`` on
        the sphere.

        .. versionadded:: 1.4.0
        """
        return self._unfold

    def update_from_arrays(
        self,
        lh_scalars: np.ndarray,
        rh_scalars: np.ndarray,
        mode: str = "power",
        deferred: bool = False,
        *,
        scale: float = 1.0,
    ) -> None:
        """Update the brain display from per-source-vertex values.

        Parameters
        ----------
        lh_scalars, rh_scalars : ndarray, shape (10242,)
            One value per ico-5 vertex of each hemisphere (NaN where there is
            none, which is drawn without activity).
        mode : str, default "power"
            Kept for API symmetry; unused internally.
        deferred : bool, default False
            If ``True``, skip the immediate ``render()`` call.
        scale : float, default 1.0
            What the values were divided by for the display, if they were:
            the parcels' time courses multiply it back, to follow the values
            themselves rather than their contrast in each frame.

            .. versionadded:: 1.4.0
        """
        lh_scalars = np.asarray(lh_scalars, dtype=float)
        rh_scalars = np.asarray(rh_scalars, dtype=float)
        if self._parc is not None:  # unsmoothed: a time course of its own
            self._record_parcels(lh_scalars, rh_scalars, scale)
        if self._display_alpha < 1.0:
            if self._lh_ema is None:
                self._lh_ema, self._rh_ema = lh_scalars.copy(), rh_scalars.copy()
            else:
                a = self._display_alpha
                self._lh_ema = ema_step(self._lh_ema, lh_scalars, a)
                self._rh_ema = ema_step(self._rh_ema, rh_scalars, a)
            # A vertex with no value this frame is drawn blank, not with the
            # average it had: what is shown is never older than the data.
            lh_scalars = np.where(np.isfinite(lh_scalars), self._lh_ema, np.nan)
            rh_scalars = np.where(np.isfinite(rh_scalars), self._rh_ema, np.nan)

        n_lh = self._n_lh
        self._scalars_full[:n_lh] = lh_scalars[self._nn_map["lh"]]
        self._scalars_full[n_lh:] = rh_scalars[self._nn_map["rh"]]
        self._refresh_scalars(deferred=deferred)

    def update(self, stc, mode: str = "power") -> None:
        """Show one frame of a surface source estimate on fsaverage.

        Parameters
        ----------
        stc : mne.SourceEstimate
            On an fsaverage ico-5 (or coarser) surface source space.
        mode : {"power", "activation"}, default "power"
            ``"power"`` displays mean squared amplitude;
            ``"activation"`` displays the time-averaged amplitude.
        """
        vals = np.mean(stc.data**2, axis=1) if mode == "power" else stc.data.mean(axis=1)
        self.update_from_arrays(*to_display(vals, stc.vertices))

    def set_display_mode(self, mode: str) -> None:
        """Choose what the display shows, from the next window on.

        Parameters
        ----------
        mode : str
            ``"Source Activation"``, or source power in a named band:
            ``"Alpha Power  (8–13 Hz)"``, ``"Beta Power   (13–30 Hz)"``,
            ``"Theta Power  (4–8 Hz)"``, ``"Gamma Power  (30–80 Hz)"`` or
            ``"SMR Power    (12–15 Hz)"``, as the panel lists them (see
            :attr:`band`; :meth:`set_band` takes the band instead). Clears
            any custom band.
        """
        if mode not in _DISPLAY_MODES:
            raise ValueError(f"mode {mode!r} not recognised.  Choose from {_DISPLAY_MODES}.")
        # The mode first: `band` reads the custom band before the mode, so a
        # window submitted in between still gets one of the two, not neither.
        self._display_mode = mode
        self._custom_band_hz = None
        self._show_band_status()
        combo = getattr(self, "_mode_combo", None)
        if combo is not None and combo.currentText() != mode:
            # Set from code (record_main): the menu has to say so, or picking
            # what it shows would change nothing.
            combo.blockSignals(True)
            combo.setCurrentText(mode)
            combo.blockSignals(False)
        self._reset_smoothing()
        logger.info("BrainPlot display mode → %r (band %s)", mode, self.band)

    @property
    def display_mode(self) -> str:
        """Current display mode string (e.g. ``"Alpha Power  (8–13 Hz)"``).

        ``"Custom  lo–hi Hz"`` while a custom band is set. What is computed
        is :attr:`band`.
        """
        if self._custom_band_hz is not None:
            lo, hi = self._custom_band_hz
            return f"Custom  {lo:.1f}–{hi:.1f} Hz"
        return self._display_mode

    def reset_activity(self) -> None:
        """Zero out all activity scalars and refresh the display."""
        self._scalars_full[:] = 0.0
        self._reset_smoothing()  # or the next update blends into what was cleared
        self._refresh_scalars()

    # Video recording

    def record_video(self, path: Union[str, Path, None] = None) -> Path:
        """Start recording the brain display to an MP4 video file.

        Parameters
        ----------
        path : str | Path | None, default None
            Destination file.  Defaults to ``~/ant_brain_<timestamp>.mp4``.

        Returns
        -------
        path : Path
        """
        import imageio

        if self._recording:
            raise RuntimeError("Already recording. Call stop_recording() first.")
        if path is None:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            path = Path.home() / f"ant_brain_{ts}.mp4"
        path = Path(path)
        self._video_writer = imageio.get_writer(
            str(path), format="FFMPEG", fps=24, macro_block_size=None
        )
        self._video_path = path
        self._recording = True
        self._rec_label.SetText(_LOWER_RIGHT, "● REC")
        self._plotter.render()
        logger.info("Brain video recording started: %s", path)
        return path

    def stop_recording(self) -> Union[Path, None]:
        """Stop recording and finalise the video file.

        Returns
        -------
        path : Path | None
        """
        if not self._recording:
            return None
        if self._video_writer is not None:
            self._video_writer.close()
            self._video_writer = None
        self._recording = False
        self._rec_label.SetText(_LOWER_RIGHT, "")
        self._plotter.render()
        path = self._video_path
        self._video_path = None
        logger.info("Brain video saved: %s", path)
        return path

    def write_frame_if_recording(self) -> None:
        """Capture a video frame if recording is active (no-op otherwise)."""
        if not self._recording or self._video_writer is None:
            return
        try:
            frame = self._plotter.screenshot(return_img=True)
            self._video_writer.append_data(frame)
        except Exception:
            if not getattr(self, "_frame_warned", False):
                self._frame_warned = True
                logger.warning("Writing a video frame failed.", exc_info=True)

    def screenshot(self, path: Union[str, Path, None] = None) -> Path:
        """Save a PNG screenshot of the current brain view.

        Parameters
        ----------
        path : str | Path | None, default None
            Destination file.  Defaults to ``~/ant_brain_<timestamp>.png``.

        Returns
        -------
        path : Path
        """
        if path is None:
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            path = Path.home() / f"ant_brain_{ts}.png"
        self._plotter.screenshot(str(path))
        logger.info("Screenshot saved: %s", path)
        return Path(path)

    @property
    def plotter(self) -> "_BackgroundPlotter":
        """The underlying :class:`pyvistaqt.BackgroundPlotter` instance."""
        return self._plotter

    @property
    def surf(self) -> Optional[str]:
        """Currently displayed surface geometry name.

        .. versionchanged:: 1.4.0
           ``None`` while the cortex is part unfolded (see :meth:`set_unfold`).
        """
        return self._surf
