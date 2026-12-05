"""Tests for mne_rt.viz.brain_plot.BrainPlot.

The module itself is always importable (pyvista/pyvistaqt imports are
guarded internally), so constant-consistency and the "missing optional
dependency" error path are tested unconditionally.  Tests that construct a
real ``BrainPlot`` instance require the ``viz`` extra (pyvista + pyvistaqt)
and are skipped when it is not installed.
"""

from __future__ import annotations

import numpy as np
import pytest

from mne_rt.viz import brain_plot as bp_module
from mne_rt.viz.brain_plot import BrainPlot

_VIZ_AVAILABLE = bp_module._pyvista_available and bp_module._pyvistaqt_available


_viz_required = pytest.mark.skipif(not _VIZ_AVAILABLE, reason="pyvista/pyvistaqt not installed")

# Module-level constant consistency (no pyvista required)


def test_every_display_mode_has_a_band():
    """The mode chooses what record_main computes, so each needs one."""
    assert set(bp_module._MODE_BANDS) == set(bp_module._DISPLAY_MODES)
    for band in bp_module._MODE_BANDS.values():
        assert band is None or band[0] < band[1]


def test_view_presets_have_position_focal_up():
    for preset in bp_module._VIEW_PRESETS.values():
        assert set(preset.keys()) == {"position", "focal", "up"}
        assert len(preset["position"]) == 3


def test_backgrounds_are_hex_pairs():
    for bot, top in bp_module._BACKGROUNDS.values():
        assert bot.startswith("#")
        assert top.startswith("#")


def test_default_background_is_valid_key():
    assert bp_module._DEFAULT_BG in bp_module._BACKGROUNDS


# Missing optional dependency


def test_raises_import_error_when_pyvista_unavailable(monkeypatch):
    monkeypatch.setattr(bp_module, "_pyvista_available", False)
    with pytest.raises(ImportError, match="pyvista"):
        BrainPlot(subjects_fs_dir="/tmp")


def test_raises_import_error_when_pyvistaqt_unavailable(monkeypatch):
    monkeypatch.setattr(bp_module, "_pyvistaqt_available", False)
    with pytest.raises(ImportError, match="pyvista"):
        BrainPlot(subjects_fs_dir="/tmp")


# Validation that fires before any pyvista/Qt object is constructed
# (only reachable when both optional deps are actually importable)


@_viz_required
def test_invalid_cmap_raises():
    with pytest.raises(ValueError, match="cmap"):
        BrainPlot(subjects_fs_dir="/tmp", cmap="not_a_cmap")


@_viz_required
def test_invalid_surf_raises():
    with pytest.raises(ValueError, match="surf"):
        BrainPlot(subjects_fs_dir="/tmp", surf="not_a_surf")


@_viz_required
@pytest.mark.parametrize("value", [0.0, -0.1, 1.5])
def test_display_smoothing_outside_0_1_raises(value):
    """0 weighed every new frame by nothing, freezing the map on the first."""
    with pytest.raises(ValueError, match="display_smoothing"):
        BrainPlot(subjects_fs_dir="/tmp", display_smoothing=value)


# Full instantiation (requires viz extra + fsaverage; offscreen rendering)


@pytest.fixture(scope="module")
def brain(tmp_path_factory, qt_app):
    if not _VIZ_AVAILABLE:
        pytest.skip("pyvista/pyvistaqt not installed")
    try:
        import pyvista as pv

        pv.OFF_SCREEN = True
        subjects_dir = tmp_path_factory.mktemp("brain_plot_subjects")
        instance = BrainPlot(subjects_fs_dir=str(subjects_dir), window_size=(300, 200))
        yield instance
        instance.plotter.close()
    except Exception as exc:
        pytest.skip(f"BrainPlot construction unavailable: {exc}")


def test_brain_surf_default(brain):
    assert brain.surf == "inflated"


def test_brain_display_mode_default(brain):
    assert brain.display_mode == bp_module._DISPLAY_MODES[0]


def test_brain_set_display_mode(brain):
    brain.set_display_mode("Alpha Power  (8–13 Hz)")
    assert brain.display_mode == "Alpha Power  (8–13 Hz)"
    brain.set_display_mode(bp_module._DISPLAY_MODES[0])


def test_brain_set_display_mode_invalid_raises(brain):
    with pytest.raises(ValueError, match="mode"):
        brain.set_display_mode("not_a_mode")


def test_brain_set_surface_invalid_raises(brain):
    with pytest.raises(ValueError, match="surf"):
        brain.set_surface("not_a_surf")


def test_brain_reset_activity_zeros_scalars(brain):
    brain._scalars_full[:] = 5.0
    brain.reset_activity()
    assert np.all(brain._scalars_full == 0.0)


def test_brain_update_from_arrays_updates_scalars(brain):
    n_src = 10242
    lh = np.ones(n_src)
    rh = np.full(n_src, 2.0)
    brain.update_from_arrays(lh, rh, deferred=True)
    n_lh = brain._n_lh
    assert np.allclose(brain._scalars_full[:n_lh], 1.0)
    assert np.allclose(brain._scalars_full[n_lh:], 2.0)
    brain.reset_activity()


def test_brain_custom_band_set_and_clear(brain):
    assert brain.custom_band is None
    brain.set_custom_band(13.0, 30.0)
    assert brain.custom_band == (13.0, 30.0) == brain.band
    brain.clear_custom_band()
    assert brain.custom_band is None and brain.band is None


def test_brain_band_follows_the_display_mode(brain):
    """The controls used to change only a label: nothing read them."""
    brain.set_display_mode("Alpha Power  (8–13 Hz)")
    assert brain.band == (8.0, 13.0)
    brain.set_display_mode("Source Activation")
    assert brain.band is None


def test_brain_set_band_picks_a_mode_or_a_custom_band(brain):
    brain.set_band((13.0, 30.0))
    assert brain.display_mode == "Beta Power   (13–30 Hz)" and brain.custom_band is None
    brain.set_band((9.0, 11.0))
    assert brain.custom_band == (9.0, 11.0)
    brain.set_band(None)
    assert brain.band is None


def test_brain_mode_change_restarts_the_smoothing(brain):
    """Or the next frames would show the previous band under the new label."""
    brain.update_from_arrays(np.ones(10242), np.ones(10242), deferred=True)
    assert brain._lh_ema is not None
    brain.set_display_mode("Theta Power  (4–8 Hz)")
    assert brain._lh_ema is None
    brain.set_display_mode(bp_module._DISPLAY_MODES[0])


def test_brain_draws_the_ico5_mesh(brain):
    """The full surface uploaded 16 times more data per frame for nothing."""
    assert brain._mesh.n_points == 2 * 10242


def test_brain_colours_hidden_hemisphere_and_threshold_as_cortex(brain):
    brain.update_from_arrays(np.full(10242, 0.5), np.full(10242, 0.5), deferred=True)
    base = (brain._base_rgb * 255).astype(np.uint8)
    n_lh = brain._n_lh
    assert not np.array_equal(brain._rgb[:n_lh], base[:n_lh])  # activity drawn
    brain._hemi_visible["lh"] = False
    brain._refresh_scalars(deferred=True)
    np.testing.assert_array_equal(brain._rgb[:n_lh], base[:n_lh])
    brain._hemi_visible["lh"] = True
    brain._threshold = 0.6  # above every value
    brain._refresh_scalars(deferred=True)
    np.testing.assert_array_equal(brain._rgb, base)
    brain._threshold = 0.0
    brain.reset_activity()


def test_brain_blanks_a_vertex_with_no_value_this_frame(brain):
    """Shown stale, a vertex without data looked like activity that was not there."""
    lh = np.full(10242, 0.5)
    brain.update_from_arrays(lh, lh, deferred=True)
    lh = lh.copy()
    lh[0] = np.nan
    brain.update_from_arrays(lh, np.full(10242, 0.5), deferred=True)
    assert np.isnan(brain._scalars_full[0])
    assert np.isfinite(brain._lh_ema[0])  # its average is kept for the next frame
    brain.reset_activity()


def test_to_display_places_values_by_vertex_number():
    from mne_rt.viz._brain_data import N_ICO5, to_display

    lh, rh = to_display(np.array([1.0, 2.0, 3.0]), [np.array([0, 5]), np.array([7])])
    assert lh.shape == rh.shape == (N_ICO5,)
    assert lh[0] == 1.0 and lh[5] == 2.0 and rh[7] == 3.0
    assert np.isnan(lh[1]) and np.isnan(rh[0])


def test_brain_menu_follows_a_band_set_from_code(brain):
    """record_main sets the band after construction; the menu kept saying
    "Source Activation", and choosing it then changed nothing."""
    brain.set_band((8.0, 13.0))
    assert brain._mode_combo.currentText() == "Alpha Power  (8–13 Hz)"
    brain.set_band(None)
    assert brain._mode_combo.currentText() == "Source Activation"


def test_brain_clear_custom_band_goes_back_to_the_mode(brain):
    """Clear always fell back to activation, whatever the menu said."""
    brain.set_display_mode("Beta Power   (13–30 Hz)")
    brain.set_custom_band(15.0, 20.0)
    assert brain.band == (15.0, 20.0)
    brain.clear_custom_band()
    assert brain.band == (13.0, 30.0)
    brain.set_display_mode(bp_module._DISPLAY_MODES[0])


# Parcels


def _parcel_frame(brain, name, value, rest=0.1):
    """lh, rh arrays: ``value`` on the parcel ``name``, ``rest`` elsewhere."""
    values = np.where(brain._parc.vertex_parcel == brain._parc.index(name), value, rest)
    return values[:10242], values[10242:]


def test_brain_parcellation_draws_borders_on_every_surface(brain):
    """The borders followed the ico-5 triangle edges and zig-zagged."""
    try:
        brain.set_parcellation("aparc")
        assert brain.parcellation == "aparc"
        assert brain._parc_combo.currentText() == "Desikan-Killiany"
        from scipy.spatial import cKDTree

        lines = brain._parc_actor.mapper.dataset
        assert lines.n_cells == len(brain._parc.seg_tri)
        before = np.asarray(lines.points)
        brain.set_surface("pial")
        after = np.asarray(brain._parc_actor.mapper.dataset.points)
        # On the new surface, not left where the old one was: within an ico-5
        # triangle's reach of its vertices (about 4 mm), and far from the old.
        tree = cKDTree(brain._mesh.points)
        assert np.median(tree.query(after)[0]) < 2.0
        assert np.median(tree.query(before)[0]) > 5.0
    finally:
        brain.set_surface("inflated")
        brain.set_parcellation(None)
    assert brain._parc_actor is None and brain._parc_combo.currentText() == "None"


def _assert_drawn(brain, points):
    """What the actor draws, once PyVista's filters have run again."""
    import pyvista as pv

    from mne_rt.viz._brain_parcels import vertex_normals

    np.testing.assert_allclose(brain._mesh.points, points, atol=1e-4)
    # BackgroundPlotter.render only queues a render; mapper.dataset is a stale copy.
    brain._actor.mapper.Update()
    drawn = pv.wrap(brain._actor.mapper.GetInput())
    np.testing.assert_allclose(drawn.points, points, atol=1e-4)
    shown = brain._shown_faces()
    assert drawn.n_cells == len(shown)
    # VTK weighs triangles differently: the normals agree in direction only.
    used = np.unique(shown)
    expected = vertex_normals(points, shown)[used]
    assert np.mean(np.sum(drawn.point_data["Normals"][used] * expected, axis=1)) > 0.99


def test_brain_unfold_goes_from_folded_to_inflated_to_flat(brain):
    try:
        brain.set_surface("pial")
        pial = brain._points("pial")
        _assert_drawn(brain, pial)
        brain.set_surface("inflated")
        inflated = brain._points("inflated")
        _assert_drawn(brain, inflated)
        assert brain.unfold == 1.0
        camera = brain.plotter.camera_position

        brain.set_unfold(0.25)
        _assert_drawn(brain, 0.75 * pial + 0.25 * inflated)
        assert brain.surf is None and brain.unfold == 0.25
        assert brain._surf_combo.currentIndex() == -1
        assert brain._surf_combo.placeholderText() == "pial → inflated"
        assert brain._unfold_slider.value() == 25

        brain._unfold_slider.setValue(100)
        assert brain.surf == "inflated" and brain._surf_combo.currentText() == "inflated"
        _assert_drawn(brain, inflated)

        flat = brain._points("flat")
        brain.set_unfold(1.5)
        assert brain.surf is None and brain._surf_combo.placeholderText() == "inflated → flat"
        _assert_drawn(brain, 0.5 * inflated + 0.5 * flat)
        assert 0 < brain._flat_tri.sum() < len(brain._faces)
        brain._unfold_slider.setValue(200)
        assert brain.surf == "flat" and brain._surf_combo.currentText() == "flat"
        _assert_drawn(brain, flat)
        assert np.ptp(flat[np.unique(brain._shown_faces()), 2]) < 1e-6
        pos, focal, up = (np.asarray(v) for v in brain.plotter.camera_position)
        back = (pos - focal) / np.linalg.norm(pos - focal)
        np.testing.assert_allclose(back, [0, 0, 1], atol=1e-6)
        np.testing.assert_allclose(up / np.linalg.norm(up), [0, 1, 0], atol=1e-6)
        brain.set_unfold(0.5)
        assert len(brain._shown_faces()) == len(brain._faces)
        for got, was in zip(brain.plotter.camera_position, camera):
            np.testing.assert_allclose(got, was)

        brain.set_surface("white")
        white = brain._points("white")
        assert brain._unfold_slider.value() == 0
        brain.set_unfold(1.0)
        brain.set_unfold(0.0)
        assert brain.surf == "white"
        _assert_drawn(brain, white)

        brain.set_surface("flat")
        brain.set_surface("sphere")
        assert brain.unfold is None and not brain._unfold_slider.isEnabled()
        assert len(brain._shown_faces()) == len(brain._faces)
        brain.set_unfold(0.5)
        assert brain.surf is None and brain._unfold_slider.isEnabled()
        _assert_drawn(brain, 0.5 * white + 0.5 * inflated)

        brain.set_unfold(1.99999)
        assert brain.surf == "flat" and brain.unfold == 2.0

        for bad in (-0.1, 2.5):
            with pytest.raises(ValueError, match="unfold must be between 0 and 2"):
                brain.set_unfold(bad)
    finally:
        brain.set_surface("pial")
        brain.set_surface("inflated")
    assert brain.surf == "inflated" and brain.unfold == 1.0


@pytest.mark.parametrize("view", ["lateral_lh", "ventral", "dorsal upside down"])
def test_brain_turns_to_face_the_flat_map_from_any_view(brain, view):
    try:
        brain._set_view(view.split()[0])
        if view.endswith("upside down"):
            pos, focal, _ = brain.plotter.camera_position
            brain.plotter.camera_position = [pos, focal, (0.0, -1.0, 0.0)]
        before = brain.plotter.camera_position
        for unfold in np.linspace(1.0, 2.0, 11):
            brain.set_unfold(unfold)
            pos, focal, up = (np.asarray(v, float) for v in brain.plotter.camera_position)
            back = (pos - focal) / np.linalg.norm(pos - focal)
            assert np.isfinite(pos).all() and np.linalg.norm(up) > 0.5
            assert abs(np.dot(up / np.linalg.norm(up), back)) < 1e-3
        np.testing.assert_allclose(back, [0, 0, 1], atol=1e-6)
        np.testing.assert_allclose(up / np.linalg.norm(up), [0, 1, 0], atol=1e-6)
        brain.set_unfold(1.0)
        for got, was in zip(brain.plotter.camera_position, before):
            np.testing.assert_allclose(got, was, atol=1e-6)
    finally:
        brain.set_surface("inflated")


def test_brain_keeps_a_view_chosen_while_flat(brain):
    try:
        brain.set_surface("flat")
        brain._set_view("lateral_lh")
        chosen = brain.plotter.camera_position
        brain.set_unfold(0.8)
        for got, was in zip(brain.plotter.camera_position, chosen):
            np.testing.assert_allclose(got, was, atol=1e-6)
    finally:
        brain.set_surface("inflated")


def test_brain_flat_map_draws_the_borders_it_keeps(brain):
    try:
        brain.set_parcellation("aparc")
        brain.select_parcel("superiortemporal-lh")
        n_all = brain._parc_actor.mapper.dataset.n_cells
        brain.set_surface("flat")
        kept = brain._flat_tri[brain._parc.seg_tri].all(axis=1)
        assert brain._parc_actor.mapper.dataset.n_cells == kept.sum() < n_all
        assert len(brain._roi_actors) == 1
        actor = brain._parc_actor
        brain.set_unfold(1.5)
        assert brain._parc_actor is actor and len(brain._roi_actors) == 1
        points, faces, normals, shown = brain._border_geometry()
        expected = brain._parc.border_points(points, faces, normals=normals, segments=shown)
        np.testing.assert_allclose(brain._parc_lines.points, expected, atol=1e-3)
    finally:
        brain.set_surface("inflated")
        brain.set_parcellation(None)


@_viz_required
def test_brain_without_flat_patches_unfolds_to_inflated(monkeypatch, tmp_path, qt_app):
    import pyvista as pv

    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    monkeypatch.setattr(bp_module, "_has_flat_patch", lambda *args: False)
    with pytest.raises(FileNotFoundError, match="no flat patches"):
        BrainPlot(subjects_fs_dir=str(tmp_path), surf="flat")
    try:
        brain = BrainPlot(subjects_fs_dir=str(tmp_path), window_size=(300, 200))
    except Exception as exc:
        pytest.skip(f"BrainPlot construction unavailable: {exc}")
    try:
        assert brain._unfold_slider.maximum() == 100
        items = [brain._surf_combo.itemText(i) for i in range(brain._surf_combo.count())]
        assert "flat" not in items
        with pytest.raises(FileNotFoundError, match="no flat patches"):
            brain.set_unfold(1.5)
        with pytest.raises(FileNotFoundError, match="no flat patches"):
            brain.set_surface("flat")
    finally:
        brain.plotter.close()


def test_brain_parcellation_checks_its_arguments(brain):
    with pytest.raises(ValueError, match="parc must be one of"):
        brain.set_parcellation("Desikan")
    with pytest.raises(RuntimeError, match="set_parcellation"):
        brain.select_parcel("precentral-lh")
    brain.set_parcellation("aparc")
    try:
        with pytest.raises(ValueError, match="no parcel"):
            brain.select_parcel("precentral")
        with pytest.raises(ValueError, match="mode"):
            brain.set_extract_mode("median")
    finally:
        brain.set_parcellation(None)


def test_brain_parcel_time_courses(brain):
    """In the values' own units (scale multiplied back), from before the parcel
    was selected, by mean or max, and restarted by a change of band."""
    brain.set_parcellation("aparc")
    try:
        brain.update_from_arrays(
            *_parcel_frame(brain, "precentral-lh", 0.5), deferred=True, scale=4.0
        )
        brain.select_parcel("precentral-lh")
        brain.select_parcel("cuneus-rh")
        assert brain.selected_parcels == ["precentral-lh", "cuneus-rh"]
        assert not brain._trace_dock.isHidden()
        assert brain._parc_list.count() == 2
        lh, rh = _parcel_frame(brain, "precentral-lh", 0.25)
        lh[
            np.flatnonzero(brain._parc.vertex_parcel[:10242] == brain._parc.index("precentral-lh"))[
                0
            ]
        ] = 1.0
        brain.update_from_arrays(lh, rh, deferred=True, scale=4.0)
        times, values = brain.parcel_time_courses()
        assert times[-1] == 0.0 and times[0] < 0.0
        n = (brain._parc.vertex_parcel == brain._parc.index("precentral-lh")).sum()
        np.testing.assert_allclose(values["precentral-lh"], [2.0, 4.0 * (0.25 * (n - 1) + 1.0) / n])
        np.testing.assert_allclose(values["cuneus-rh"], [0.4, 0.4])
        x, y = brain._trace_curves[brain._parc.index("precentral-lh")].getData()
        np.testing.assert_allclose(y, values["precentral-lh"])
        brain.set_extract_mode("max")
        assert brain._extract_combo.currentText() == "max"  # the menu says so
        np.testing.assert_allclose(brain.parcel_time_courses()[1]["precentral-lh"], [2.0, 4.0])
        brain.set_display_mode("Alpha Power  (8–13 Hz)")
        assert brain.parcel_time_courses()[0].size == 0
        assert brain._trace_plot.getAxis("left").labelText == "Alpha Power"
        brain.select_parcel("cuneus-rh", selected=False)
        assert brain.selected_parcels == ["precentral-lh"]
        assert list(brain._trace_curves) == [brain._parc.index("precentral-lh")]
    finally:
        brain.set_display_mode(bp_module._DISPLAY_MODES[0])
        brain.set_extract_mode("mean")
        brain.set_parcellation(None)
        brain.reset_activity()
    assert brain.selected_parcels == [] and brain._roi_actors == []


def test_brain_selected_parcels_are_outlined_in_their_colour(brain):
    brain.set_parcellation("aparc")
    try:
        brain.select_parcel("insula-lh")
        (outline,) = brain._roi_actors
        idx = brain._parc.index("insula-lh")
        n_segments = np.isin(brain._parc.seg_parcels, idx).any(1).sum()
        # Joined into a few closed lines, not left as separate segments.
        lines = outline.mapper.dataset
        assert lines.n_points == n_segments and lines.n_cells < 10
        colour = outline.prop.color.float_rgb
        np.testing.assert_allclose(colour, bp_module._brighter(brain._parc.colors[idx]), atol=0.01)
        assert outline.prop.render_lines_as_tubes
        brain.clear_parcels()
        assert brain._roi_actors == []
    finally:
        brain.set_parcellation(None)


def test_brain_click_picks_the_parcel_under_it(brain):
    brain.set_parcellation("aparc")
    try:
        assert brain._pick(0, 0) is None  # the background
        brain._set_view("lateral_lh")
        w, h = brain.plotter.window_size
        name = brain._pick(w // 2, h // 2)
        assert name is not None and name.endswith("-lh")
        assert brain.selected_parcels == [name]
        assert brain._pick_label.GetText(bp_module._UPPER_LEFT) == name
        assert brain._pick(w // 2, h // 2) == name  # a second click lets it go
        assert brain.selected_parcels == []
        assert brain._pick_label.GetText(bp_module._UPPER_LEFT) == ""  # nor named
    finally:
        brain.set_parcellation(None)


def test_brain_record_video_writes_frames(brain, tmp_path, monkeypatch):
    """It raised twice over: the REC label is a corner annotation, not a text
    actor, and imageio's ffmpeg writer takes ``format``, not ``plugin``."""
    pytest.importorskip("imageio_ffmpeg")
    # The frames themselves: VTK does not render off screen on every platform.
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    monkeypatch.setattr(brain.plotter, "screenshot", lambda **kw: frame)
    path = brain.record_video(tmp_path / "brain.mp4")
    assert brain._rec_label.GetText(bp_module._LOWER_RIGHT) == "● REC"
    for _ in range(3):
        brain.write_frame_if_recording()
    assert brain.stop_recording() == path
    assert path.stat().st_size > 0
    assert brain._rec_label.GetText(bp_module._LOWER_RIGHT) == ""


def test_brain_panel_fits_its_width(brain):
    """The display modes' menu widened the panel past its 230 px, clipping
    every row on the right."""
    from qtpy.QtWidgets import QScrollArea

    scroll = brain.plotter.app_window.findChild(QScrollArea)
    assert scroll.widget().minimumSizeHint().width() <= scroll.width() - 14  # its scroll bar


def test_brain_atlas_that_fails_to_load_is_reported_not_raised(brain, monkeypatch):
    """Raised from the menu's Qt slot, it ended the session under PyQt6."""

    def fail(parc, fs_dir=None):
        raise OSError("no lh.sphere")

    monkeypatch.setattr(bp_module._brain_parcels, "load_parcellation", fail)
    brain._parc_cache.pop("aparc.a2009s", None)
    brain._parc_combo.setCurrentText("Destrieux")  # as a user would
    assert brain.parcellation is None
    assert brain._parc_combo.currentText() == "None"
    assert "no lh.sphere" in brain._parc_status_lbl.text()
    with pytest.raises(OSError, match="lh.sphere"):  # from code, it raises
        brain.set_parcellation("aparc.a2009s")
    assert brain._parc_combo.currentText() == "None"


@_viz_required
@pytest.mark.slow  # fsaverage
def test_brain_draws_the_fsaverage_of_its_subjects_dir(tmp_path, qt_app, monkeypatch):
    """Surfaces and atlases from subjects_fs_dir: MNE's fsaverage was fetched
    (about 700 MB the first time) and drawn whatever the directory held."""
    from pathlib import Path

    import mne
    import pyvista as pv

    from mne_rt.tools import tools

    try:
        real = Path(mne.datasets.fetch_fsaverage(verbose=False))
    except Exception as exc:  # offline, or a failed download
        pytest.skip(f"fsaverage unavailable: {exc}")
    subjects = tmp_path / "subjects"
    subjects.mkdir()
    try:
        (subjects / "fsaverage").symlink_to(real, target_is_directory=True)
    except OSError:  # Windows without the right to make one
        pytest.skip("symbolic links unavailable")

    def no_fetch(*args, **kwargs):
        raise AssertionError("fetched MNE's fsaverage")

    monkeypatch.setattr(tools, "fetch_fsaverage", no_fetch)
    pv.OFF_SCREEN = True
    brain = BrainPlot(subjects_fs_dir=subjects, window_size=(300, 200))
    try:
        brain.set_parcellation("aparc")
        assert brain.parcellation == "aparc"
    finally:
        brain.plotter.close()
