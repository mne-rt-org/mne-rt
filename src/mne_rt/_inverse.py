"""The inverse operator the source modalities and viewers apply."""

import os.path as op

import mne
import numpy as np
from mne import (
    compute_raw_covariance,
    make_bem_model,
    make_bem_solution,
    make_forward_solution,
    setup_source_space,
    setup_volume_source_space,
)
from mne.coreg import Coregistration
from mne.datasets import fetch_fsaverage
from mne.minimum_norm import make_inverse_operator

from mne_rt._logging import logger


def _compute_inv_operator(
    raw_baseline,
    subject_fs_id="fsaverage",
    subjects_fs_dir=None,
    data_type="eeg",
    loose=0.2,
    depth=0.8,
    noise_cov_method="ad_hoc",
    reg=0.1,
    *,
    src_type="surface",
    vol_pos=5.0,
    vol_atlas="aparc+aseg",
    volume_labels=None,
    make_inverse=True,
):
    """
    Compute the inverse operator for EEG/MEG source localization.

    This function sets up the forward and inverse models required
    to project sensor-level data into source space. Depending
    on whether the subject is ``fsaverage`` or an individual, the
    function handles source space, BEM, and coregistration steps
    differently.

    Parameters
    ----------
    raw_baseline : mne.io.Raw
            The baseline raw recording used to estimate the noise
            covariance and forward model.
    subject : str, default='fsaverage'
            The subject identifier. If 'fsaverage', a template anatomy
            provided by MNE is used. Otherwise, a subject-specific model
            is built using individual MRI and digitization data.
    data_type : {'eeg', 'meg'}, default='eeg'
            Modality flag. Controls whether the forward solution is
            computed for EEG or MEG channels.
    src_type : {'surface', 'volume'}, default='surface'
            Source-space geometry. ``'surface'`` keeps the historical
            cortical-surface behaviour unchanged. ``'volume'`` builds a
            volumetric grid, which is what subcortical ROIs (hippocampus,
            amygdala, thalamus) require — they do not exist on the cortical
            surface at all.
    vol_pos : float, default=5.0
            Grid spacing in mm for ``src_type='volume'``.
    vol_atlas : str, default='aparc+aseg'
            Volumetric atlas stem under ``<subject>/mri/`` used when
            ``volume_labels`` is given. ``aparc+aseg`` carries cortical
            parcels *and* subcortical structures, so a single volume source
            space covers both.
    volume_labels : list of str | None, default=None
            Restrict the volume source space to these atlas labels. Strongly
            recommended: a whole-brain 5 mm grid is ~14 600 source points,
            whereas the labels for a typical ROI set total a few hundred —
            which is the difference between a real-time-capable pipeline and
            one that is not.
    make_inverse : bool, default=True
            Build a minimum-norm inverse operator. Set ``False`` for a
            beamformer-only session, where only ``fwd`` and the covariances
            are needed.

    Returns
    -------
    inverse_operator : dict | None
            The inverse operator object created with MNE-Python. This can
            be passed to functions such as ``apply_inverse`` or
            ``apply_inverse_epochs`` to estimate source time courses.
            ``None`` when ``make_inverse=False``.
    fwd : instance of Forward
            The forward solution.
    noise_cov : instance of Covariance
            The noise covariance.
    src : instance of SourceSpaces
            The source space the forward model was built on. Returned because
            it is needed to map atlas labels onto source estimates and cannot
            otherwise be recovered from a beamformer.

    Notes
    -----
    - If ``subject='fsaverage'``:
            * Fetches the template FreeSurfer subject using
            :func:`mne.datasets.fetch_fsaverage`.
            * Uses precomputed fsaverage source space and BEM solution.
            * Uses the default ``'fsaverage'`` trans file.

    - If an individual subject is specified:
            * Requires subject-specific source space and BEM setup.
            * Runs an automatic coregistration using fiducials and ICP
            alignment (with multiple iterations and nasion weighting).
            * Builds a BEM model and solution with :func:`mne.make_bem_model`
            and :func:`mne.make_bem_solution`.
            * Estimates the head-MRI transform from the coregistration.
    """

    if src_type not in ("surface", "volume"):
        raise ValueError(f"`src_type` must be 'surface' or 'volume', got {src_type!r}.")

    if subject_fs_id == "fsaverage":
        fs_dir = fetch_fsaverage()
        bem = op.join(fs_dir, "bem", "fsaverage-5120-5120-5120-bem-sol.fif")
        trans = "fsaverage"
        if src_type == "surface":
            src = op.join(fs_dir, "bem", "fsaverage-ico-5-src.fif")
        elif volume_labels is None and float(vol_pos) == 5.0:
            # fetch_fsaverage ships a prebuilt 5 mm whole-brain volume source
            # space, so skip the (slow) interpolator construction entirely.
            src = op.join(fs_dir, "bem", "fsaverage-vol-5-src.fif")
        else:
            src = setup_volume_source_space(
                subject=subject_fs_id,
                pos=vol_pos,
                mri=f"{vol_atlas}.mgz",
                bem=bem,
                volume_label=volume_labels,
                # one SourceSpaces, not one per label: downstream label
                # extraction reads a single interpolator/vertno
                single_volume=True,
                subjects_dir=op.dirname(fs_dir),
                add_interpolator=True,
                verbose=False,
            )

    else:
        if src_type == "surface":
            src = setup_source_space(subject=subject_fs_id, subjects_dir=subjects_fs_dir)
        bem_model = make_bem_model(subject=subject_fs_id, subjects_dir=subjects_fs_dir)
        bem = make_bem_solution(bem_model)
        if src_type == "volume":
            src = setup_volume_source_space(
                subject=subject_fs_id,
                pos=vol_pos,
                mri=f"{vol_atlas}.mgz",
                bem=bem,
                volume_label=volume_labels,
                single_volume=True,
                subjects_dir=subjects_fs_dir,
                add_interpolator=True,
                verbose=False,
            )
        coreg = Coregistration(
            raw_baseline.info, subject=subject_fs_id, subjects_dir=subjects_fs_dir, fiducials="auto"
        )
        coreg.fit_fiducials()
        coreg.fit_icp(n_iterations=40, nasion_weight=2.0)
        coreg.omit_head_shape_points(distance=5.0 / 1000)
        coreg.fit_icp(n_iterations=40, nasion_weight=10)
        trans = coreg.trans

    # Drop EEG channels that have no digitized location; make_forward_solution
    # raises RuntimeError on any EEG channel whose loc vector is all-zero.
    raw_fwd = raw_baseline.copy()
    missing_loc = [
        ch["ch_name"]
        for ch in raw_fwd.info["chs"]
        if ch["kind"] == 2
        and (  # 2 = FIFFV_EEG_CH
            np.any(np.isnan(ch["loc"][:3])) or np.allclose(ch["loc"][:3], 0.0)
        )
    ]
    if missing_loc:
        raw_fwd.drop_channels(missing_loc)

    # EEG needs the average reference: apply_inverse_raw requires it, and the
    # covariances must match the windows, which all get it.
    if data_type == "eeg" and not any(
        proj["desc"].startswith("Average EEG") for proj in raw_fwd.info["projs"]
    ):
        raw_fwd.set_eeg_reference("average", projection=True, verbose=False)

    fwd = make_forward_solution(
        raw_fwd.info,
        trans=trans,
        src=src,
        bem=bem,
        meg=(data_type == "meg"),
        eeg=(data_type == "eeg"),
    )
    if noise_cov_method == "ad_hoc":
        noise_cov = mne.make_ad_hoc_cov(raw_fwd.info)
    else:
        noise_cov = compute_raw_covariance(raw_fwd, method=noise_cov_method)
    if reg > 0.0 and noise_cov_method != "ad_hoc":
        noise_cov = mne.cov.regularize(
            noise_cov,
            raw_fwd.info,
            eeg=reg,
            mag=reg,
            grad=reg,
            verbose=False,
        )
    inverse_operator = None
    if make_inverse:
        if src_type == "volume":
            # A volume source space has no cortical normal, so orientation
            # cannot be constrained: MNE requires loose=1.0 and depth=None.
            if loose != 1.0 or depth is not None:
                logger.info(
                    "Volume source space: forcing loose=1.0, depth=None "
                    "(orientation cannot be constrained without a cortical surface)."
                )
            loose, depth = 1.0, None
        inverse_operator = make_inverse_operator(
            raw_fwd.info, fwd, noise_cov, loose=loose, depth=depth
        )

    # fwd["src"], as `src` may have been a path. `raw_fwd` is the recording the
    # forward and covariances were built from, to estimate a data covariance on.
    return inverse_operator, fwd, noise_cov, fwd["src"], raw_fwd
