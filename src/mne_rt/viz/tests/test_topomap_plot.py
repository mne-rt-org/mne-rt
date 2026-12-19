"""TopomapPlot: live band-power scalp maps."""

from __future__ import annotations

import numpy as np
import pytest

from mne_rt.viz.tests._helpers import N_TOPO, SFREQ, _bad_p3_info

pytestmark = pytest.mark.usefixtures("_destroy_widgets")
_SEED = 42
RNG = np.random.default_rng(_SEED)


@pytest.fixture(autouse=True)
def _fresh_rng():
    """Each test draws from a generator of its own, seeded the same, so its
    data does not depend on which tests ran before it."""
    global RNG
    RNG = np.random.default_rng(_SEED)


class TestTopomapPlot:
    def test_construct(self, qt_app, topo_info):
        from mne_rt.viz.topomap_plot import TopomapPlot

        w = TopomapPlot(topo_info, sfreq=SFREQ)
        assert w._sfreq == SFREQ
        assert len(w._bands) == len(w._visible_bands)
        w.close()

    def test_push_updates_last_data(self, qt_app, topo_info):
        from mne_rt.viz.topomap_plot import TopomapPlot

        w = TopomapPlot(topo_info, sfreq=SFREQ)
        data = RNG.standard_normal((N_TOPO, int(SFREQ))).astype(np.float32) * 1e-6
        w.push(data)
        qt_app.processEvents()
        assert w._last_data is not None
        assert w._last_data.shape == data.shape
        w.close()

    def test_pause_inhibits_update(self, qt_app, topo_info):
        from mne_rt.viz.topomap_plot import TopomapPlot

        w = TopomapPlot(topo_info, sfreq=SFREQ)
        w._paused = True
        data = RNG.standard_normal((N_TOPO, int(SFREQ))).astype(np.float32) * 1e-6
        w.push(data)
        qt_app.processEvents()
        assert w._last_data is None
        w.close()

    def test_custom_band_added(self, qt_app, topo_info):
        from mne_rt.viz.topomap_plot import TopomapPlot

        w = TopomapPlot(topo_info, sfreq=SFREQ)
        initial = len(w._bands)
        w._custom_flo.setValue(15.0)
        w._custom_fhi.setValue(25.0)
        w._add_custom_band()
        assert len(w._bands) == initial + 1
        assert "Custom 15.0–25.0 Hz" in w._bands
        assert "Custom 15.0–25.0 Hz" in w._visible_bands
        w.close()

    def test_toggle_band_visibility(self, qt_app, topo_info):
        from mne_rt.viz.topomap_plot import TopomapPlot

        w = TopomapPlot(topo_info, sfreq=SFREQ)
        first_band = list(w._bands.keys())[0]
        # Disable first band
        w._band_checks[first_band].setChecked(False)
        assert first_band not in w._visible_bands
        # Re-enable
        w._band_checks[first_band].setChecked(True)
        assert first_band in w._visible_bands
        w.close()


def test_topomap_interpolates_a_bad_channel(qt_app):
    """A broken electrode is drawn from its neighbours, whatever it records."""
    from mne_rt.viz.topomap_plot import TopomapPlot

    info = _bad_p3_info()
    pos = np.array([ch["loc"][:3] for ch in info["chs"]])
    amp = 1 + 5 * (pos[:, 1].max() - pos[:, 1]) / np.ptp(pos[:, 1])  # alpha grows posteriorly
    t = np.arange(int(SFREQ)) / SFREQ
    data = amp[:, None] * np.sin(2 * np.pi * 10 * t) * 1e-5
    data[0] = RNG.standard_normal(len(t)) * 1e-3  # P3 is broken

    w = TopomapPlot(info, sfreq=SFREQ)
    assert list(w._plot_info["ch_names"][-1:]) == ["P3"]
    assert w._interp_matrix.shape == (1, len(info["ch_names"]) - 1)
    alpha = w._compute_band_powers(data)[next(b for b in w._bands if "8" in b)]
    ratio = alpha[-1] / np.median(alpha[:-1])
    assert ratio == pytest.approx(amp[0] ** 2 / np.median(amp[1:] ** 2), rel=0.1)
    w.push(data)  # draws without raising
    w.close()

    off = TopomapPlot(info, sfreq=SFREQ, interpolate_bads=False)
    assert off._interp_matrix is None and "P3" not in off._plot_info["ch_names"]
    off.close()


def test_topomap_without_any_position_builds_and_ignores_pushes(qt_app):
    """pick_info of no channel raised, so the window, and record_main with it,
    failed at setup."""
    import mne

    from mne_rt.viz.topomap_plot import TopomapPlot

    info = mne.create_info(["A", "B", "C"], SFREQ, "eeg")  # no montage: NaN positions
    w = TopomapPlot(info=info, sfreq=SFREQ)
    w.push(np.zeros((3, 64)))  # no-op, not a crash
    w.close()


def test_topomap_with_every_eeg_channel_bad_builds(qt_app, topo_info):
    """The fallback picks included the bads, which the interpolation added a
    second time: pick_info refused the duplicates."""
    from mne_rt.viz.topomap_plot import TopomapPlot

    info = topo_info.copy()
    info["bads"] = list(info["ch_names"])
    w = TopomapPlot(info=info, sfreq=SFREQ)
    topo_picks = list(w._topo_picks)
    w.close()
    assert topo_picks == []  # the fallback no longer draws bad channels as good


def test_topomap_takes_a_window_of_the_good_channels(qt_app, topo_info):
    """What mne-lsl's get_data returns by default; each caller had to pad it."""
    from mne_rt.viz.topomap_plot import TopomapPlot

    info = topo_info.copy()
    info["bads"] = [info["ch_names"][2]]
    w = TopomapPlot(info=info, sfreq=SFREQ)
    seen = []
    w._update_topomaps = lambda data: seen.append(data.shape[0])
    w.push(RNG.standard_normal((N_TOPO - 1, 64)))
    assert seen == [N_TOPO]
    w.close()


def test_topomap_smoothing_survives_a_nan(qt_app, topo_info):
    """One NaN band power blanked that channel for the rest of the session."""
    from mne_rt.viz.topomap_plot import TopomapPlot

    w = TopomapPlot(info=topo_info, sfreq=SFREQ, display_smoothing=0.5)
    w._grid = None  # every frame through plot_topomap
    shown = []
    band = next(iter(w._bands))
    w._compute_band_powers = lambda data: {band: data[:, 0].copy()}
    import mne

    monkey = mne.viz.plot_topomap
    try:
        mne.viz.plot_topomap = lambda powers, *a, **k: (shown.append(np.array(powers)), None)
        for first in (1.0, np.nan, 3.0):
            data = np.ones((N_TOPO, 4))
            data[0, 0] = first
            w._update_topomaps(data)
    finally:
        mne.viz.plot_topomap = monkey
    w.close()
    assert np.isnan(shown[1][0])  # drawn blank in the bad frame
    # And back after it (plot_topomap is given the values over their peak).
    assert shown[2][0] / shown[2][1] == pytest.approx(0.5 * 3.0 + 0.5 * 1.0)


def test_topomap_smoothing_zero_raises(qt_app, topo_info):
    """0 froze the map on its first frame, as it did the brain."""
    from mne_rt.viz.topomap_plot import TopomapPlot

    with pytest.raises(ValueError, match="display_smoothing"):
        TopomapPlot(info=topo_info, sfreq=SFREQ, display_smoothing=0.0)


def test_topomap_colour_scale_ignores_a_nan_channel(qt_app, topo_info):
    """One NaN channel made the whole band's scale NaN."""
    from mne_rt.viz.topomap_plot import TopomapPlot

    w = TopomapPlot(info=topo_info, sfreq=SFREQ)
    band = next(iter(w._bands))
    powers = np.arange(1.0, N_TOPO + 1.0)
    powers[0] = np.nan
    w._compute_band_powers = lambda data: {band: powers}
    w._update_topomaps(np.zeros((N_TOPO, 4)))
    clim = w._clim_cache[band]
    w.close()
    assert np.all(np.isfinite(clim))


def _mne_image(powers, info, contours):
    """plot_topomap's image from the Info, given the values over their peak."""
    import mne
    from matplotlib.figure import Figure

    scale = np.nanmax(np.abs(powers))
    im, _ = mne.viz.plot_topomap(
        powers / scale, info, axes=Figure().add_subplot(), show=False, contours=contours, res=32
    )
    return np.ma.filled(np.ma.asarray(im.get_array(), dtype=float), np.nan) * scale


def test_topomap_image_matches_plot_topomap_from_the_info(qt_app, topo_info):
    """Sensor positions and the interpolation are worked out once, not on
    every frame: the map drawn from them is the one plot_topomap draws from
    the Info."""
    import mne
    from matplotlib.figure import Figure

    from mne_rt.viz.topomap_plot import TopomapPlot

    w = TopomapPlot(topo_info, sfreq=SFREQ, display_smoothing=1.0)
    data = RNG.standard_normal((N_TOPO, int(SFREQ))) * 1e-5
    w.push(data)
    w.push(data)
    band = next(iter(w._axes))
    assert band in w._maps  # the second frame only set the image's data
    powers = w._compute_band_powers(data)[band]
    expected = _mne_image(powers, w._plot_info, w._contours)
    drawn = np.ma.filled(np.ma.asarray(w._axes[band].images[0].get_array(), dtype=float), np.nan)
    np.testing.assert_allclose(drawn, expected, rtol=1e-5, atol=1e-9 * np.nanmax(expected))
    assert len(w._axes[band].images) == 1  # the previous frame's map was removed


def test_meg_topomap_matches_plot_topomap_from_the_info(qt_app):
    """Given positions, plot_topomap assumes EEG unless told the channel type,
    and MEG's "auto" extrapolation (local, not to the head) would change."""
    import mne
    from matplotlib.figure import Figure

    from mne_rt.viz.topomap_plot import TopomapPlot

    rng = np.random.default_rng(1)
    n = 30
    theta = rng.uniform(0, np.pi / 2.2, n)
    phi = rng.uniform(0, 2 * np.pi, n)
    xyz = 0.1 * np.c_[np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    info = mne.create_info([f"MEG{i:03d}" for i in range(n)], SFREQ, "mag")
    for ch, pos in zip(info["chs"], xyz):
        ch["loc"][:3] = pos
        ch["loc"][3:12] = np.eye(3).ravel()
    w = TopomapPlot(info, sfreq=SFREQ, display_smoothing=1.0)
    assert w._ch_type == "mag"
    data = rng.standard_normal((n, int(SFREQ))) * 1e-13
    w.push(data)
    w.push(data)
    band = next(iter(w._axes))
    assert band in w._maps
    powers = w._compute_band_powers(data)[band]
    expected = _mne_image(powers, w._plot_info, w._contours)
    drawn = np.ma.filled(np.ma.asarray(w._axes[band].images[0].get_array(), dtype=float), np.nan)
    np.testing.assert_allclose(drawn, expected, rtol=1e-5, atol=1e-9 * np.nanmax(expected))


def test_topomap_sensors_are_light_and_where_mne_puts_them(qt_app, topo_info):
    """MNE's black rings vanished on the dark end of a colour map."""
    import mne
    from matplotlib.collections import PathCollection
    from matplotlib.colors import to_rgba
    from matplotlib.figure import Figure

    from mne_rt.viz import _theme
    from mne_rt.viz.topomap_plot import TopomapPlot

    def sensors(ax):
        return [c for c in ax.collections if isinstance(c, PathCollection)]

    w = TopomapPlot(topo_info, sfreq=SFREQ, display_smoothing=1.0)
    data = RNG.standard_normal((N_TOPO, int(SFREQ))) * 1e-5
    w.push(data)
    band = next(iter(w._axes))
    (ours,) = sensors(w._axes[band])
    assert tuple(ours.get_facecolor()[0]) == pytest.approx(to_rgba(_theme.TICK_TEXT))
    ax = Figure().add_subplot()
    mne.viz.plot_topomap(w._compute_band_powers(data)[band], w._plot_info, axes=ax, show=False)
    (mne_sensors,) = sensors(ax)
    np.testing.assert_allclose(ours.get_offsets(), mne_sensors.get_offsets())

    w._toggle_sensors(False)
    w.push(data)
    assert not sensors(w._axes[band])
    w.close()


def _image(w, band):
    return np.ma.filled(np.ma.asarray(w._axes[band].images[0].get_array(), dtype=float), np.nan)


@pytest.mark.parametrize("frames", [1, 2])
def test_topomap_does_not_depend_on_the_units(qt_app, topo_info, frames):
    """plot_topomap's cubic interpolation stops on an absolute tolerance: at
    EEG band powers (1e-10 V²) its map was a few percent off the converged one."""
    from mne_rt.viz.topomap_plot import TopomapPlot

    data = RNG.standard_normal((N_TOPO, int(SFREQ)))
    images = []
    for gain in (1e-5, 1.0):
        w = TopomapPlot(topo_info, sfreq=SFREQ)
        for _ in range(frames):
            w.push(gain * data)
        band = next(iter(w._axes))
        image = _image(w, band)
        images.append(image / np.nanmax(np.abs(image)))
        w.close()
    np.testing.assert_allclose(images[0], images[1], rtol=1e-6, atol=1e-9)


def test_topomap_contours_are_the_ones_matplotlib_draws(qt_app, topo_info):
    from matplotlib.figure import Figure

    from mne_rt.viz.topomap_plot import TopomapPlot

    w = TopomapPlot(topo_info, sfreq=SFREQ)
    _, _, xi, yi = w._grid
    z = w._image(np.abs(RNG.standard_normal(N_TOPO)))
    ours = w._contour_lines(z)
    cs = Figure().add_subplot().contour(xi, yi, z, w._contours)
    theirs = [seg for level in cs.allsegs for seg in level if len(seg)]
    w.close()
    assert len(ours) == len(theirs) > 0
    for a, b in zip(ours, theirs):
        np.testing.assert_allclose(a, b)


def test_topomap_falls_back_when_the_interpolation_cannot_be_precomputed(
    qt_app, topo_info, monkeypatch
):
    import mne.viz.topomap

    from mne_rt.viz.topomap_plot import TopomapPlot

    def gone(*a, **k):
        raise ImportError("moved")

    with monkeypatch.context() as m:  # only while it is built: plot_topomap uses it too
        m.setattr(mne.viz.topomap, "_setup_interp", gone)
        w = TopomapPlot(topo_info, sfreq=SFREQ)
    assert w._grid is None
    data = RNG.standard_normal((N_TOPO, int(SFREQ))) * 1e-5
    w.push(data)
    w.push(data)
    band = next(iter(w._axes))
    assert not w._maps and len(w._axes[band].images) == 1  # drawn by plot_topomap each frame
    w.close()


def test_topomap_falls_back_when_its_image_is_not_mnes(qt_app, topo_info):
    from mne_rt.viz.topomap_plot import TopomapPlot

    w = TopomapPlot(topo_info, sfreq=SFREQ)
    m, outside, xi, yi = w._grid
    w._grid = (m * 1.01, outside, xi, yi)
    data = RNG.standard_normal((N_TOPO, int(SFREQ))) * 1e-5
    w.push(data)
    w.push(data)
    assert w._grid is None and not w._maps
    w.close()


def test_topomap_settings_draw_the_maps_again(qt_app, topo_info):
    from mne_rt.viz.topomap_plot import TopomapPlot

    w = TopomapPlot(topo_info, sfreq=SFREQ)
    data = RNG.standard_normal((N_TOPO, int(SFREQ))) * 1e-5
    w.push(data)
    band = next(iter(w._axes))
    assert band in w._maps
    w._change_cmap("viridis")
    assert w._axes[band].images[0].get_cmap().name == "viridis"
    assert band in w._maps  # and fast again
    w._toggle_sensors(False)
    assert not w._axes[band].collections[1:]  # the contours only, no sensors
    w.close()


def test_topomap_frames_after_the_first_are_blitted(qt_app, topo_info):
    """Only the maps are drawn: the whole figure, its titles and background,
    was half of a frame."""
    from mne_rt.viz.topomap_plot import TopomapPlot

    w = TopomapPlot(topo_info, sfreq=SFREQ)
    w.show()
    data = RNG.standard_normal((N_TOPO, int(SFREQ))) * 1e-5
    w.push(data)
    qt_app.processEvents()  # the full draw, which keeps the background
    assert w._bg is not None
    full, blits = [], []
    w._canvas.draw_idle = lambda: full.append(1)
    blit = w._canvas.blit
    w._canvas.blit = lambda bbox=None: (blits.append(1), blit(bbox))
    for _ in range(3):
        w.push(data)
    assert not full and len(blits) == 3
    w.close()


def test_topomap_one_band_not_exact_puts_every_band_back(qt_app, topo_info):
    """A band kept on the fast path before another failed the check raised on
    every later frame."""
    from mne_rt.viz.topomap_plot import TopomapPlot

    w = TopomapPlot(topo_info, sfreq=SFREQ)
    keep, calls = w._keep_if_exact, []

    def second_differs(band, *args):
        calls.append(band)
        if len(calls) == 2:
            m, outside, xi, yi = w._grid
            w._grid = (m * 1.01, outside, xi, yi)
        keep(band, *args)

    w._keep_if_exact = second_differs
    data = RNG.standard_normal((N_TOPO, int(SFREQ))) * 1e-5
    w.push(data)
    w.push(data)  # raised TypeError
    assert w._grid is None and not w._maps
    assert not any(a.get_animated() for ax in w._axes.values() for a in ax.get_children())
    w.close()


def test_topomap_a_band_joining_the_fast_path_is_drawn_in_full(qt_app, topo_info):
    """Blitted over a background holding its previous map, that map showed
    through wherever the new one is blank."""
    from mne_rt.viz.topomap_plot import TopomapPlot

    w = TopomapPlot(topo_info, sfreq=SFREQ)
    w.show()
    data = RNG.standard_normal((N_TOPO, int(SFREQ))) * 1e-5
    bad = data.copy()
    bad[0] = np.nan
    w.push(bad)  # no band kept: a NaN channel
    qt_app.processEvents()
    assert not w._maps and w._bg is not None
    full, blits = [], []
    draw_idle, blit = w._canvas.draw_idle, w._canvas.blit
    w._canvas.draw_idle = lambda: (full.append(1), draw_idle())
    w._canvas.blit = lambda bbox=None: (blits.append(1), blit(bbox))
    w.push(data)
    assert w._maps and full and not blits
    w.close()


def test_topomap_settings_while_paused_leave_the_maps_drawn(qt_app, topo_info):
    from mne_rt.viz.topomap_plot import TopomapPlot

    w = TopomapPlot(topo_info, sfreq=SFREQ)
    w.push(RNG.standard_normal((N_TOPO, int(SFREQ))) * 1e-5)
    assert w._maps
    w._toggle_pause(True)
    w._change_cmap("viridis")
    # Not animated: a full draw (a resize) draws them, as they were.
    assert not any(a.get_animated() for ax in w._axes.values() for a in ax.get_children())
    w.close()


def test_topomap_screenshot_has_the_maps(qt_app, topo_info, tmp_path):
    from matplotlib.image import imread

    from mne_rt.viz.topomap_plot import TopomapPlot

    w = TopomapPlot(topo_info, sfreq=SFREQ)
    w.show()
    data = RNG.standard_normal((N_TOPO, int(SFREQ))) * 1e-5
    w.push(data)
    qt_app.processEvents()
    w.push(data)
    w._save_figure(tmp_path / "topo.png")
    png = imread(tmp_path / "topo.png")
    coloured = np.abs(png[..., 0] - png[..., 2]) > 0.3  # the maps' reds and blues
    assert coloured.sum() > 1000
    assert w._bg is None  # the screen's background kept again at the next draw
    assert all(a.get_animated() for _, _, arts in w._maps.values() for a in arts)
    w.close()


def test_topomap_a_nan_channel_blanks_the_map_for_that_frame_only(qt_app, topo_info):
    """As plot_topomap draws it: its interpolation needs every channel."""
    from mne_rt.viz.topomap_plot import TopomapPlot

    w = TopomapPlot(topo_info, sfreq=SFREQ)
    data = RNG.standard_normal((N_TOPO, int(SFREQ))) * 1e-5
    w.push(data)
    band = next(iter(w._axes))
    assert band in w._maps
    bad = data.copy()
    bad[0] = np.nan
    w.push(bad)
    assert np.isnan(_image(w, band)).all() and band in w._maps
    w.push(data)
    assert np.isfinite(_image(w, band)).sum() > 900
    w.close()
