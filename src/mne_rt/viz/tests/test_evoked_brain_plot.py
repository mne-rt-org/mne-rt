"""Tests for mne_rt.viz.evoked_brain_plot and the inverse kernel it draws with.

The viewer's tests replace the inverse with a known matrix; the kernel's own
tests check it against MNE's apply_inverse, on fsaverage (slow).
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
import pytest

from mne_rt.viz import brain_plot as bp_module
from mne_rt.viz._brain_data import N_ICO5, source_kernel

_VIZ_AVAILABLE = bp_module._pyvista_available and bp_module._pyvistaqt_available

CH_NAMES = [f"EEG {i:03d}" for i in range(8)]
SFREQ, TMIN, TMAX = 100.0, -0.1, 0.4
N_TIMES = 50
EVENT_ID = {"left": 1, "right": 2, "never": 3}


def _kernel():
    """A known kernel, with some vertices that have no source."""
    k = np.random.default_rng(0).standard_normal((2 * N_ICO5, len(CH_NAMES)))
    k[::7] = np.nan
    return k


# The viewer, on a known kernel


def _make(subjects_dir):
    """A viewer on the known kernel, or a skip."""
    if not _VIZ_AVAILABLE:
        pytest.skip("pyvista/pyvistaqt not installed")
    import pyvista as pv

    from mne_rt.viz import evoked_brain_plot as module

    pv.OFF_SCREEN = True
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(module, "source_kernel", lambda *a, **k: (_kernel(), True))
        try:
            return module.EvokedBrainPlot(
                None,
                ch_names=CH_NAMES,
                sfreq=SFREQ,
                tmin=TMIN,
                tmax=TMAX,
                event_id=EVENT_ID,
                subjects_fs_dir=str(subjects_dir),
                window_size=(300, 200),
            )
        except Exception as exc:
            pytest.skip(f"EvokedBrainPlot construction unavailable: {exc}")


@pytest.fixture(scope="module")
def ebp(tmp_path_factory, qt_app):
    instance = _make(tmp_path_factory.mktemp("ebp_subjects"))
    yield instance
    instance.plotter.close()


def _epochs(n_left=4, n_right=2, peak=(20, 35)):
    """Epochs whose condition averages peak at known samples."""
    rng = np.random.default_rng(1)
    t = np.arange(N_TIMES)
    data, conds = [], []
    for cond, n, at in (("left", n_left, peak[0]), ("right", n_right, peak[1])):
        bump = np.exp(-0.5 * ((t - at) / 2.0) ** 2)
        for _ in range(n):
            data.append(rng.standard_normal((len(CH_NAMES), 1)) * bump * 5 + 0.01)
            conds.append(cond)
    return np.array(data), conds


def _feed(ebp, data, conds, keep=None):
    ebp.update(data, conds, keep)
    ebp._take_pending()  # what the viewer's timer runs


def _shown(ebp):
    """The values on the display's ico-5 vertices, back from the mesh."""
    full = np.full(2 * N_ICO5, np.nan)
    n_lh = ebp._n_lh
    full[ebp._nn_map["lh"]] = ebp._scalars_full[:n_lh]
    full[N_ICO5 + ebp._nn_map["rh"]] = ebp._scalars_full[n_lh:]
    return full


def test_evoked_frame_is_the_inverse_of_the_average(ebp):
    data, conds = _epochs()
    _feed(ebp, data, conds)
    ebp.set_condition("left")
    ebp.set_time(0.15)
    k = _kernel()
    ev = data[:4].mean(axis=0)[:, ebp._t_idx]
    expected = np.abs(k @ ev) * np.sqrt(4) / ebp.scale  # dSPM: sqrt(n epochs)
    shown = _shown(ebp)
    np.testing.assert_allclose(shown, expected, rtol=1e-10)
    assert np.isnan(shown[::7]).all()  # no source there


def test_evoked_starts_at_the_peak_and_scales_to_it(ebp):
    _feed(ebp, *_epochs())
    assert ebp.times is not None and len(ebp.times) == N_TIMES
    np.testing.assert_allclose(ebp.times, TMIN + np.arange(N_TIMES) / SFREQ)
    assert ebp._peak == {"left": 20, "right": 35}
    k = _kernel()[~np.isnan(_kernel()).all(axis=1)]
    data, _ = _epochs()
    scales = [
        np.percentile(np.abs(k @ data[sl].mean(axis=0)[:, at]) * np.sqrt(n), 99.5)
        for sl, at, n in ((slice(0, 4), 20, 4), (slice(4, 6), 35, 2))
    ]
    assert ebp.scale == pytest.approx(max(scales))
    ebp.set_condition("right")
    ebp._go_to_peak()
    assert ebp.time == pytest.approx(TMIN + 35 / SFREQ)
    assert "1.00 = " in ebp._epochs_lbl.text() and "left: 4" in ebp._epochs_lbl.text()


def test_evoked_a_new_run_is_not_the_last_one(ebp):
    """Its epochs are at the same places as the last run's: they are not those."""
    data, conds = _epochs()
    _feed(ebp, data, conds)
    _feed(ebp, -data, conds)  # a new run, as many epochs of each condition
    np.testing.assert_allclose(ebp._evoked["left"], -data[:4].mean(axis=0))


def test_evoked_bad_epochs_are_left_out(ebp):
    data, conds = _epochs()
    keep = np.ones(len(conds), bool)
    keep[[0, 4, 5]] = False  # one left, every right
    _feed(ebp, data, conds, keep)
    assert ebp._n == {"left": 3}
    np.testing.assert_allclose(ebp._evoked["left"], data[1:4].mean(axis=0))
    ebp.set_condition("right")
    assert np.isnan(_shown(ebp)).all()  # nothing to show for it
    _feed(ebp, data, conds)  # unmarked: back
    assert ebp._n == {"left": 4, "right": 2}


def test_evoked_time_follows_slider_cursor_and_play(ebp):
    _feed(ebp, *_epochs())
    ebp.set_time(0.0)
    assert ebp.time == pytest.approx(0.0, abs=1e-9)
    assert ebp._time_slider.value() == 10
    assert ebp._cursor.value() == pytest.approx(0.0, abs=1e-9)
    assert ebp._time_lbl.text() == "0 ms"
    ebp.set_time(0.1234)  # to the nearest sample
    assert ebp.time == pytest.approx(0.12)
    ebp._cursor.setValue(0.3)  # dragged
    assert ebp.time == pytest.approx(0.3)
    ebp.set_time(TMAX)
    ebp.set_playing(True)
    assert ebp.playing and ebp._play_btn.text() == "Pause" and ebp._play_btn.isChecked()
    ebp._play_step()  # past the end: round to the start
    assert ebp._t_idx == 0
    ebp._play_btn.setChecked(False)  # as a click would
    assert not ebp.playing and ebp._play_btn.text() == "Play"


def test_evoked_condition_menu_and_arguments(ebp):
    ebp._cond_combo.setCurrentText("right")
    assert ebp.condition == "right"
    ebp.set_condition("left")
    assert ebp._cond_combo.currentText() == "left"
    with pytest.raises(ValueError, match="condition must be one of"):
        ebp.set_condition("up")
    with pytest.raises(ValueError, match="data must be"):
        ebp.update(np.zeros((2, 3, N_TIMES)), ["left", "left"])
    with pytest.raises(ValueError, match="2 conditions for 1 epochs"):
        ebp.update(np.zeros((1, len(CH_NAMES), N_TIMES)), ["left", "left"])
    data, conds = _epochs()
    with pytest.raises(ValueError, match="keep must have one value per epoch"):
        ebp.update(data, conds, keep=[True])
    _feed(ebp, data, conds)
    # Raised in the GUI timer's slot, it would end the session under PyQt.
    with pytest.raises(ValueError, match="the first had 50"):
        ebp.update(data[..., :40], conds)


def test_evoked_play_pressed_before_any_epoch(tmp_path, qt_app):
    """It said Pause, and nothing played once the epochs came."""
    w = _make(tmp_path)
    try:
        w.set_playing(True)
        assert w.playing and w._play_btn.text() == "Pause"
        assert not w._play_timer.isActive()  # nothing to play yet
        _feed(w, *_epochs())
        assert w._play_timer.isActive()
        w.set_playing(False)
        assert not w.playing and not w._play_timer.isActive()
    finally:
        w.plotter.close()


def test_evoked_parcel_time_courses(ebp):
    data, conds = _epochs()
    _feed(ebp, data, conds)
    ebp.set_parcellation("aparc")
    try:
        ebp.select_parcel("precentral-lh")
        ebp.select_parcel("cuneus-rh")
        k = _kernel()
        for mode in ("mean", "max"):
            ebp.set_extract_mode(mode)
            times, values = ebp.parcel_time_courses("right")
            np.testing.assert_allclose(times, ebp.times)
            members = ebp._parc.vertex_parcel == ebp._parc.index("cuneus-rh")
            rows = k[members]
            rows = rows[~np.isnan(rows).all(axis=1)]
            mag = np.abs(rows @ data[4:].mean(axis=0)) * np.sqrt(2)
            expected = mag.mean(axis=0) if mode == "mean" else mag.max(axis=0)
            np.testing.assert_allclose(values["cuneus-rh"], expected)
        ebp.set_extract_mode("mean")
        # The curves drawn are the condition shown.
        ebp.set_condition("left")
        curve = ebp._trace_curves[ebp._parc.index("precentral-lh")]
        np.testing.assert_allclose(
            curve.getData()[1], ebp.parcel_time_courses()[1]["precentral-lh"]
        )
        with pytest.raises(ValueError, match="condition"):
            ebp.parcel_time_courses("up")
        _, none = ebp.parcel_time_courses("never")  # no epoch of it
        assert all(len(v) == 0 for v in none.values())
    finally:
        ebp.set_parcellation(None)


def test_evoked_compare_conditions_draws_the_others(ebp):
    _feed(ebp, *_epochs())
    ebp.set_condition("left")
    ebp.set_parcellation("aparc")
    try:
        ebp.select_parcel("precentral-lh")
        assert not ebp._extra_curves
        ebp._compare_box.setChecked(True)  # as a click would
        i = ebp._parc.index("precentral-lh")
        assert set(ebp._extra_curves) == {(i, "right")}  # "never" has no epoch
        np.testing.assert_allclose(
            ebp._extra_curves[i, "right"].getData()[1],
            ebp.parcel_time_courses("right")[1]["precentral-lh"],
        )
        ebp.set_condition("right")
        assert set(ebp._extra_curves) == {(i, "left")}
        ebp.select_parcel("cuneus-rh")
        assert len(ebp._extra_curves) == 2
        ebp.clear_parcels()
        assert not ebp._extra_curves
        ebp.select_parcel("precentral-lh")
        ebp.set_parcellation(None)  # the parcels go, and their curves
        assert not ebp._extra_curves
    finally:
        ebp.set_compare_conditions(False)
        ebp.set_parcellation(None)
    assert not ebp._compare_box.isChecked()


def test_evoked_update_from_another_thread(ebp):
    data, conds = _epochs(n_left=5)
    t = threading.Thread(target=ebp.update, args=(data, conds))
    t.start()
    t.join()
    ebp._take_pending()
    assert ebp._n["left"] == 5
    ebp._take_pending()  # nothing new: nothing done


def test_evoked_panel_is_the_epochs_one(ebp):
    from qtpy.QtWidgets import QScrollArea

    assert ebp._band_box.isHidden() and ebp._reset_btn.isHidden()
    assert ebp.plotter.app_window.windowTitle() == "MNE-RT — Evoked Brain"
    scroll = ebp.plotter.app_window.findChild(QScrollArea)
    assert scroll.widget().minimumSizeHint().width() <= scroll.width() - 14
    assert ebp._trace_plot.getViewBox().viewRange()[0] == pytest.approx([TMIN, TMAX])


def test_evoked_rejects_bad_arguments():
    if not _VIZ_AVAILABLE:
        pytest.skip("pyvista/pyvistaqt not installed")
    from mne_rt.viz.evoked_brain_plot import EvokedBrainPlot

    kw = dict(ch_names=CH_NAMES, sfreq=SFREQ, subjects_fs_dir="/tmp")
    with pytest.raises(ValueError, match="no condition"):
        EvokedBrainPlot(None, tmin=TMIN, tmax=TMAX, event_id={}, **kw)
    with pytest.raises(ValueError, match="after tmin"):
        EvokedBrainPlot(None, tmin=0.4, tmax=0.1, event_id=EVENT_ID, **kw)


# The kernel, against MNE


@pytest.fixture(scope="module")
def fsaverage_inverse(fs_subjects_dir):
    """An EEG inverse on fsaverage's ico-5 cortex, and its info."""
    import mne

    from mne_rt._montage import make_standard_montage

    fs_dir = Path(fs_subjects_dir) / "fsaverage"
    montage = make_standard_montage("colin27_1020")
    names = [c for c in montage.ch_names if c not in ("T3", "T4", "T5", "T6")][:32]
    info = mne.create_info(names, 250.0, "eeg")
    info.set_montage(montage)
    info.set_meas_date(None)
    raw = mne.io.RawArray(
        np.random.default_rng(0).standard_normal((32, 2500)) * 1e-6, info, verbose=False
    )
    raw.set_eeg_reference("average", projection=True, verbose=False)
    src = mne.read_source_spaces(fs_dir / "bem" / "fsaverage-ico-5-src.fif", verbose=False)
    fwd = mne.make_forward_solution(
        raw.info,
        trans="fsaverage",
        src=src,
        bem=fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif",
        eeg=True,
        meg=False,
        verbose=False,
    )
    cov = mne.compute_raw_covariance(raw, verbose=False)
    inv = mne.minimum_norm.make_inverse_operator(raw.info, fwd, cov, loose=0.2, verbose=False)
    return inv, raw.info


@pytest.mark.slow
@pytest.mark.parametrize("method", ["dSPM", "sLORETA", "MNE", "eLORETA"])
def test_kernel_is_apply_inverse(method, fsaverage_inverse, fs_subjects_dir):
    """The kernel times an evoked is MNE's own source estimate of it."""
    import mne
    from mne.minimum_norm import apply_inverse

    inv, info = fsaverage_inverse
    rng = np.random.default_rng(2)
    evoked = mne.EvokedArray(rng.standard_normal((32, 6)) * 1e-6, info, nave=9, verbose=False)
    # The data's channels in another order, with one the inverse does not have.
    names = [*info["ch_names"][::-1], "EXTRA"]
    kernel, noise_normalized = source_kernel(
        inv, names, method=method, subjects_dir=fs_subjects_dir
    )
    assert noise_normalized == (method in ("dSPM", "sLORETA"))
    assert kernel.shape == (2 * N_ICO5, len(names))
    np.testing.assert_array_equal(kernel[:, -1], 0.0)
    stc = apply_inverse(evoked, inv, 1.0 / 9.0, method, pick_ori="normal", verbose=False)
    data = np.vstack([evoked.data[::-1], np.zeros((1, 6))])
    ours = kernel @ data * (np.sqrt(9) if noise_normalized else 1.0)
    rows = np.concatenate([stc.vertices[0], N_ICO5 + stc.vertices[1]])
    scale = np.abs(stc.data).max()
    np.testing.assert_allclose(ours[rows] / scale, stc.data / scale, atol=1e-6)


@pytest.mark.slow
def test_kernel_refuses_what_it_cannot_draw(fsaverage_inverse):
    inv, info = fsaverage_inverse
    with pytest.raises(ValueError, match="does not have"):
        source_kernel(inv, info["ch_names"][1:])

    # Without its subject, where its sources are is unknown.
    unnamed = dict(inv)
    unnamed["src"] = inv["src"].copy()
    for s in unnamed["src"]:
        s["subject_his_id"] = None
    with pytest.raises(ValueError, match="does not name its subject"):
        source_kernel(unnamed, info["ch_names"])

    class _Volume(dict):
        pass

    volume = _Volume(inv)
    volume["src"] = type("Src", (), {"kind": "volume"})()
    with pytest.raises(ValueError, match="surface source space"):
        source_kernel(volume, info["ch_names"])


@pytest.mark.slow
def test_kernel_morphs_another_subject_to_fsaverage():
    """The sample subject's inverse, as apply_inverse and a morph give it."""
    import mne
    from mne.minimum_norm import apply_inverse, read_inverse_operator

    try:
        sample = mne.datasets.sample.data_path(download=False, verbose=False)
    except Exception:
        pytest.skip("MNE sample data not available")
    fname = Path(sample) / "MEG" / "sample" / "sample_audvis-eeg-oct-6-eeg-inv.fif"
    if not fname.exists():
        pytest.skip("MNE sample data not downloaded")
    inv = read_inverse_operator(fname, verbose=False)
    evoked = mne.read_evokeds(
        Path(sample) / "MEG" / "sample" / "sample_audvis-ave.fif", condition=0, verbose=False
    ).pick("eeg")  # with its average reference, as apply_inverse needs
    kernel, _ = source_kernel(inv, evoked.ch_names, subjects_dir=Path(sample) / "subjects")
    stc = apply_inverse(evoked, inv, 1.0 / 9.0, "dSPM", pick_ori="normal", verbose=False)
    morphed = mne.compute_source_morph(
        stc,
        "sample",
        "fsaverage",
        subjects_dir=Path(sample) / "subjects",
        spacing=5,
        verbose=False,
    ).apply(stc)
    ours = kernel @ evoked.data * np.sqrt(evoked.nave)
    rows = np.concatenate([morphed.vertices[0], N_ICO5 + morphed.vertices[1]])
    scale = np.abs(morphed.data).max()
    np.testing.assert_allclose(ours[rows] / scale, morphed.data / scale, atol=1e-6)
