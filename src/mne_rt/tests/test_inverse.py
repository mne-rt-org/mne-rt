"""Tests for mne_rt._inverse."""

import numpy as np
import pytest

# _compute_inv_operator — source-space plumbing


@pytest.fixture(scope="module")
def whole_volume(baseline_raw, fs_subjects_dir):
    """The whole-brain 5 mm volume model, beamformer-only: built once, as three
    tests read it and each build takes several seconds."""
    from mne_rt._inverse import _compute_inv_operator

    inv, fwd, noise_cov, src, _ = _compute_inv_operator(
        baseline_raw, subjects_fs_dir=fs_subjects_dir, src_type="volume", make_inverse=False
    )
    return inv, fwd, noise_cov, src


@pytest.mark.slow
def test_compute_inv_operator_surface_unchanged(baseline_raw, fs_subjects_dir):
    """The default path must stay a surface model with a minimum-norm inverse."""
    from mne.minimum_norm import InverseOperator

    from mne_rt._inverse import _compute_inv_operator

    inv, fwd, noise_cov, src, _ = _compute_inv_operator(
        baseline_raw, subjects_fs_dir=fs_subjects_dir
    )
    assert isinstance(inv, InverseOperator)
    assert src.kind == "surface"
    assert fwd["nsource"] == 20484  # fsaverage ico-5, both hemispheres
    assert noise_cov is not None


@pytest.mark.slow
def test_lcmv_round_trip_on_a_volume_source_space(baseline_raw, whole_volume):
    """The volume model is a beamformer-only, whole-brain grid; a beamformer
    built from its forward and covariances applies to a window."""
    import mne
    from mne.beamformer import apply_lcmv_raw, make_lcmv

    inv, fwd, noise_cov, src = whole_volume
    assert inv is None  # beamformer-only session
    assert src.kind == "volume"
    assert fwd["nsource"] > 10000  # prebuilt 5 mm whole-brain grid

    # exactly what RTStream._prepare_raw_array does to each window
    window = mne.io.RawArray(baseline_raw.get_data()[:, :250], baseline_raw.info, verbose=False)
    window.set_eeg_reference("average", projection=True, verbose=False)
    data_cov = mne.compute_raw_covariance(window, method="empirical", verbose=False)

    filters = make_lcmv(
        window.info,
        fwd,
        data_cov,
        reg=0.05,
        noise_cov=noise_cov,
        pick_ori="max-power",
        weight_norm="unit-noise-gain",
        rank=None,
        verbose=False,
    )
    assert filters["is_free_ori"] is False  # required by the cached-kernel path
    stc = apply_lcmv_raw(window, filters, verbose=False)
    assert stc.data.shape[1] == 250
    assert np.all(np.isfinite(stc.data))


@pytest.mark.slow
def test_volume_labels_restriction_shrinks_the_source_space(
    baseline_raw, fs_subjects_dir, whole_volume
):
    """The performance lever: build the grid from the ROIs, not the whole brain."""
    from mne_rt._inverse import _compute_inv_operator

    whole = whole_volume[1]
    _, restricted, _, _, _ = _compute_inv_operator(
        baseline_raw,
        subjects_fs_dir=fs_subjects_dir,
        src_type="volume",
        volume_labels=[
            "ctx-lh-parsopercularis",
            "ctx-lh-parstriangularis",
            "ctx-lh-superiortemporal",
            "ctx-lh-supramarginal",
            "Left-Hippocampus",
        ],
        make_inverse=False,
    )
    assert restricted["nsource"] < whole["nsource"] / 10


@pytest.mark.slow
def test_volume_inverse_forces_free_orientation(baseline_raw, fs_subjects_dir):
    """loose=0.2 is illegal without a cortical surface; it must be coerced."""
    from mne_rt._inverse import _compute_inv_operator

    inv, _, _, _, _ = _compute_inv_operator(
        baseline_raw,
        subjects_fs_dir=fs_subjects_dir,
        src_type="volume",
        loose=0.2,
        depth=0.8,
        make_inverse=True,
    )
    assert inv is not None


def test_compute_inv_operator_rejects_bad_src_type(baseline_raw):
    from mne_rt._inverse import _compute_inv_operator

    with pytest.raises(ValueError, match="src_type"):
        _compute_inv_operator(baseline_raw, src_type="mixed")
