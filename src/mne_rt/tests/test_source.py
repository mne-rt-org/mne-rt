"""Tests for mne_rt.source — ROI resolution and cached source-space operators.

Split into two tiers:

* **Tier 1** — pure linear algebra against synthetic objects. No FreeSurfer
  anatomy, no downloads, runs everywhere in milliseconds.
* **Tier 2** — marked ``slow``; needs the fsaverage anatomy that
  :func:`mne.datasets.fetch_fsaverage` provides. These build a real volumetric
  forward model once per session (~6 s) and pin the cached kernel against the
  full MNE route.
"""

import numpy as np
import pytest

from mne_rt.source import (
    ROI,
    ROI_ALIASES,
    SourceModel,
    _is_volume_atlas,
    _volume_atlas_path,
    resolve_rois,
)

# Tier 1 — no anatomy required


class _FakeSrc(list):
    """Minimal stand-in for mne.SourceSpaces."""

    def __init__(self, vertnos, kind="volume"):
        super().__init__({"vertno": np.asarray(v), "nuse": len(v)} for v in vertnos)
        self.kind = kind


def _fake_filters(n_src, n_ch, *, free_ori=False, seed=0, whitener=True):
    rng = np.random.default_rng(seed)
    filters = {
        "weights": rng.standard_normal((n_src, n_ch)),
        "is_free_ori": free_ori,
    }
    if whitener:
        filters["whitener"] = rng.standard_normal((n_ch, n_ch))
    else:
        filters["whitener"] = None
        filters["proj"] = rng.standard_normal((n_ch, n_ch))
    return filters


# atlas helpers


@pytest.mark.parametrize(
    "atlas,expected",
    [
        ("aparc+aseg", True),
        ("aseg", True),
        ("/path/to/aparc+aseg.mgz", True),
        ("something.mgh", True),
        ("aparc", False),
        ("aparc.a2009s", False),
        ("HCPMMP1", False),
    ],
)
def test_is_volume_atlas(atlas, expected):
    assert _is_volume_atlas(atlas) is expected


def test_volume_atlas_path_requires_subjects_dir():
    with pytest.raises(ValueError, match="subjects_dir"):
        _volume_atlas_path("aparc+aseg", "fsaverage", None)


def test_volume_atlas_path_missing_file(tmp_path):
    (tmp_path / "fsaverage" / "mri").mkdir(parents=True)
    with pytest.raises(FileNotFoundError, match="aparc%2Baseg|aparc\\+aseg"):
        _volume_atlas_path("aparc+aseg", "fsaverage", tmp_path)


def test_volume_atlas_path_found(tmp_path):
    mri = tmp_path / "fsaverage" / "mri"
    mri.mkdir(parents=True)
    (mri / "aparc+aseg.mgz").touch()
    assert _volume_atlas_path("aparc+aseg", "fsaverage", tmp_path) == mri / "aparc+aseg.mgz"


# ROI resolution


@pytest.fixture()
def fake_atlas(monkeypatch):
    """Pretend an atlas with a handful of labels exists."""
    labels = [
        "ctx-lh-parsopercularis",
        "ctx-lh-parstriangularis",
        "ctx-lh-superiortemporal",
        "ctx-lh-supramarginal",
        "Left-Hippocampus",
        "Right-Hippocampus",
    ]
    import mne_rt.source as source

    monkeypatch.setattr(source, "_atlas_label_names", lambda **kw: labels)
    return labels


@pytest.mark.parametrize(
    "rois, name, members",
    [
        pytest.param(["Broca"], "Broca", ROI_ALIASES["aparc+aseg"]["Broca"], id="alias"),
        pytest.param("Broca", "Broca", ROI_ALIASES["aparc+aseg"]["Broca"], id="one_string"),
        pytest.param(
            ["Left-Hippocampus"], "Left-Hippocampus", ("Left-Hippocampus",), id="bare_label"
        ),
        pytest.param(
            [{"MyROI": ["Left-Hippocampus", "Right-Hippocampus"]}],
            "MyROI",
            ("Left-Hippocampus", "Right-Hippocampus"),
            id="mapping",
        ),
    ],
)
def test_resolve_rois(fake_atlas, rois, name, members):
    (roi,) = resolve_rois(rois, atlas="aparc+aseg", subjects_dir="/x")
    assert (roi.name, roi.members, roi.kind) == (name, members, "volume")


@pytest.mark.parametrize(
    "args, kwargs, match",
    [
        pytest.param(
            (["Hippocampus"],),
            {"atlas": "aparc+aseg", "subjects_dir": "/x"},
            "Hippocampus",
            id="unknown_label",
        ),
        pytest.param(
            (["Broca", "Broca"],),
            {"atlas": "aparc+aseg", "subjects_dir": "/x"},
            "Duplicate",
            id="duplicate_names",
        ),
    ],
)
def test_invalid_arguments_raise(fake_atlas, args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        resolve_rois(*args, **kwargs)


def test_resolve_rois_surface_kind(monkeypatch):
    import mne_rt.source as source

    monkeypatch.setattr(source, "_atlas_label_names", lambda **kw: ["parsopercularis-lh"])
    (roi,) = resolve_rois(["parsopercularis-lh"], atlas="aparc", subjects_dir="/x")
    assert roi.kind == "surface"


# SourceModel — operators


def test_source_model_requires_an_inverse_or_filters():
    with pytest.raises(ValueError, match="filters.*inverse|inverse.*filters"):
        SourceModel(src=_FakeSrc([[0, 1]]), atlas="aparc+aseg")


def test_source_operator_equals_weights_times_whitener():
    src = _FakeSrc([np.arange(6)])
    filters = _fake_filters(6, 4)
    model = SourceModel(src=src, atlas="aparc+aseg", filters=filters)
    np.testing.assert_allclose(model.source_operator(), filters["weights"] @ filters["whitener"])


def test_source_operator_falls_back_to_proj_without_whitener():
    src = _FakeSrc([np.arange(6)])
    filters = _fake_filters(6, 4, whitener=False)
    model = SourceModel(src=src, atlas="aparc+aseg", filters=filters)
    np.testing.assert_allclose(model.source_operator(), filters["weights"] @ filters["proj"])


def test_free_orientation_refuses_the_kernel_path():
    """A norm-combined free-ori solution is non-linear and destroys phase."""
    src = _FakeSrc([np.arange(6)])
    model = SourceModel(src=src, atlas="aparc+aseg", filters=_fake_filters(6, 4, free_ori=True))
    assert model.supports_kernel is False
    with pytest.raises(RuntimeError, match="Free-orientation"):
        model.source_operator()


def test_supports_kernel_false_for_minimum_norm():
    model = SourceModel(src=_FakeSrc([np.arange(6)]), atlas="aparc+aseg", inverse=object())
    assert model.supports_kernel is False


def test_n_sources_sums_over_source_spaces():
    model = SourceModel(
        src=_FakeSrc([np.arange(4), np.arange(6)]),
        atlas="aparc+aseg",
        filters=_fake_filters(10, 3),
    )
    assert model.n_sources == 10


# Label operator merging


def test_merge_rows_weights_members_by_size():
    """A 2-label ROI must equal the mean over all its source points.

    Label A has 3 points, label B has 1, so a plain average of the two label
    means would over-weight B four-fold.
    """
    n_src = 4
    rows = {
        "A": np.array([1 / 3, 1 / 3, 1 / 3, 0.0]),
        "B": np.array([0.0, 0.0, 0.0, 1.0]),
    }
    counts = {"A": 3, "B": 1}
    roi = ROI(name="AB", members=("A", "B"), kind="volume")
    op = SourceModel._merge_rows([roi], rows, counts, n_src)
    np.testing.assert_allclose(op[0], np.full(n_src, 0.25))


def test_merge_rows_single_member_is_unchanged():
    rows = {"A": np.array([0.5, 0.5, 0.0])}
    counts = {"A": 2}
    roi = ROI(name="A", members=("A",), kind="volume")
    op = SourceModel._merge_rows([roi], rows, counts, 3)
    np.testing.assert_allclose(op[0], rows["A"])


def test_merge_rows_empty_roi_warns_and_is_zero():
    roi = ROI(name="Tiny", members=("A",), kind="volume")
    with pytest.warns(RuntimeWarning, match="no source points"):
        op = SourceModel._merge_rows([roi], {"A": np.zeros(3)}, {"A": 0}, 3)
    np.testing.assert_allclose(op[0], np.zeros(3))


def test_roi_kernel_is_label_operator_times_source_operator(monkeypatch):
    src = _FakeSrc([np.arange(5)])
    filters = _fake_filters(5, 3)
    model = SourceModel(src=src, atlas="aparc+aseg", filters=filters)
    label_op = np.array([[0.5, 0.5, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.5, 0.5]])
    monkeypatch.setattr(model, "label_operator", lambda *a, **k: label_op)
    np.testing.assert_allclose(model.roi_kernel([]), label_op @ model.source_operator())


def test_apply_uses_kernel_when_given():
    model = SourceModel(
        src=_FakeSrc([np.arange(4)]), atlas="aparc+aseg", filters=_fake_filters(4, 2)
    )
    kernel = np.array([[1.0, 0.0], [0.0, 1.0]])
    data = np.arange(8, dtype=float).reshape(2, 4)
    picks = np.array([0, 1])
    np.testing.assert_allclose(model.apply(data, kernel=kernel, ch_picks=picks), data)


def test_apply_with_kernel_requires_ch_picks():
    model = SourceModel(
        src=_FakeSrc([np.arange(4)]), atlas="aparc+aseg", filters=_fake_filters(4, 2)
    )
    with pytest.raises(ValueError, match="ch_picks"):
        model.apply(np.zeros((2, 4)), kernel=np.eye(2))


def test_channel_picks_reorders_to_operator_order():
    filters = _fake_filters(4, 2)
    filters["ch_names"] = ["B", "A"]
    model = SourceModel(src=_FakeSrc([np.arange(4)]), atlas="aparc+aseg", filters=filters)
    np.testing.assert_array_equal(model.channel_picks(["A", "B", "C"]), [1, 0])


def test_channel_picks_reports_a_missing_channel():
    filters = _fake_filters(4, 2)
    filters["ch_names"] = ["A", "Z"]
    model = SourceModel(src=_FakeSrc([np.arange(4)]), atlas="aparc+aseg", filters=filters)
    with pytest.raises(ValueError, match="Z"):
        model.channel_picks(["A", "B"])


def test_apply_without_kernel_or_label_operator_raises():
    model = SourceModel(
        src=_FakeSrc([np.arange(4)]), atlas="aparc+aseg", filters=_fake_filters(4, 2)
    )
    with pytest.raises(ValueError, match="label_operator"):
        model.apply(np.zeros((2, 4)))


# Tier 2 — needs fsaverage anatomy


@pytest.fixture(scope="module")
def fsaverage_volume_model():
    """A real volumetric LCMV SourceModel on fsaverage (~6 s, built once).

    Module-scoped rather than session-scoped on purpose. Every consumer lives in
    this file, so it is still constructed exactly once — but a whole-brain 5 mm
    volume source space carries an interpolator with ~17 M non-zeros over the
    256³ MRI grid, and together with the forward solution and the beamformer
    this fixture retains well over 1 GB. Session scope would hold that for the
    rest of the run, including the Qt visualisation tests, which are already
    fragile under headless Xvfb.
    """
    mne = pytest.importorskip("mne")
    try:
        fs_dir = mne.datasets.fetch_fsaverage(verbose=False)
    except Exception as exc:  # pragma: no cover - network/OSF dependent
        pytest.skip(f"fsaverage unavailable: {exc}")

    import os.path as op

    subjects_dir = op.dirname(fs_dir)
    sfreq = 250.0
    from mne_rt._montage import make_standard_montage

    montage = make_standard_montage("colin27_1020")  # standard_1020 before MNE 1.13
    ch_names = [c for c in montage.ch_names if c not in ("T3", "T4", "T5", "T6")][:32]
    info = mne.create_info(ch_names, sfreq, "eeg")
    info.set_montage(montage)

    rng = np.random.default_rng(0)
    raw = mne.io.RawArray(
        rng.standard_normal((len(ch_names), int(sfreq * 10))) * 1e-6, info, verbose=False
    )
    raw.set_eeg_reference("average", projection=True, verbose=False)

    src = mne.read_source_spaces(op.join(fs_dir, "bem", "fsaverage-vol-5-src.fif"), verbose=False)
    bem = op.join(fs_dir, "bem", "fsaverage-5120-5120-5120-bem-sol.fif")
    fwd = mne.make_forward_solution(
        raw.info, trans="fsaverage", src=src, bem=bem, eeg=True, meg=False, verbose=False
    )
    data_cov = mne.compute_raw_covariance(raw, method="empirical", verbose=False)
    filters = mne.beamformer.make_lcmv(
        raw.info,
        fwd,
        data_cov,
        reg=0.05,
        pick_ori="max-power",
        weight_norm="unit-noise-gain",
        rank=None,
        verbose=False,
    )
    model = SourceModel(
        src=fwd["src"],
        atlas="aparc+aseg",
        subject="fsaverage",
        subjects_dir=subjects_dir,
        filters=filters,
    )
    return model, raw, subjects_dir


@pytest.mark.slow
def test_aparc_aseg_carries_cortical_and_subcortical(fsaverage_volume_model):
    """The premise of the single-volume design: one atlas covers both."""
    _, _, subjects_dir = fsaverage_volume_model
    from mne_rt.source import list_rois

    names = set(list_rois(atlas="aparc+aseg", subjects_dir=subjects_dir))
    assert "ctx-lh-parsopercularis" in names  # cortical
    assert "Left-Hippocampus" in names  # subcortical


@pytest.mark.slow
def test_resolve_language_rois_on_fsaverage(fsaverage_volume_model):
    _, _, subjects_dir = fsaverage_volume_model
    rois = resolve_rois(
        ["Broca", "Wernicke", "Hippocampus-lh"],
        atlas="aparc+aseg",
        subjects_dir=subjects_dir,
    )
    assert [r.name for r in rois] == ["Broca", "Wernicke", "Hippocampus-lh"]
    assert all(r.kind == "volume" for r in rois)


@pytest.mark.slow
def test_roi_kernel_shape_and_finiteness(fsaverage_volume_model):
    model, raw, subjects_dir = fsaverage_volume_model
    rois = resolve_rois(["Broca", "Hippocampus-lh"], atlas="aparc+aseg", subjects_dir=subjects_dir)
    kernel = model.roi_kernel(rois)
    assert kernel.shape == (2, len(raw.ch_names))
    assert np.all(np.isfinite(kernel))
    assert np.any(kernel != 0)


@pytest.mark.slow
@pytest.mark.parametrize("mri_resolution", [True, False])
def test_label_operator_matches_mne_extract_label_time_course(
    fsaverage_volume_model, mri_resolution
):
    """The cached label operator must equal mne's own label extraction."""
    import mne

    model, _, subjects_dir = fsaverage_volume_model
    names = ["ctx-lh-parsopercularis", "Left-Hippocampus"]
    rois = resolve_rois(names, atlas="aparc+aseg", subjects_dir=subjects_dir)

    n_src = model.n_sources
    rng = np.random.default_rng(1)
    data = rng.standard_normal((n_src, 20))
    vertno = [s["vertno"] for s in model.src]
    stc = mne.VolSourceEstimate(data, vertno, 0, 1 / 250.0)

    atlas_path = _volume_atlas_path("aparc+aseg", "fsaverage", subjects_dir)
    expected = np.asarray(
        mne.extract_label_time_course(
            stc,
            (str(atlas_path), names),
            src=model.src,
            mode="mean",
            allow_empty=True,
            mri_resolution=mri_resolution,
            verbose=False,
        )
    )
    got = model.label_operator(rois, mri_resolution=mri_resolution) @ data
    np.testing.assert_allclose(got, expected, atol=1e-12)


@pytest.mark.slow
def test_kernel_matches_full_mne_route(fsaverage_volume_model):
    """The headline claim: one matmul == apply_lcmv_raw + label extraction."""
    model, raw, subjects_dir = fsaverage_volume_model
    rois = resolve_rois(
        ["Broca", "Wernicke", "Hippocampus-lh"],
        atlas="aparc+aseg",
        subjects_dir=subjects_dir,
    )
    window = raw.get_data()[:, :250]

    picks = model.channel_picks(raw.ch_names)
    fast = model.apply(window, kernel=model.roi_kernel(rois), ch_picks=picks)
    slow = model.apply(window, label_operator=model.label_operator(rois), info=raw.info)
    assert fast.shape == (3, 250)
    denom = max(np.max(np.abs(slow)), 1e-30)
    assert np.max(np.abs(fast - slow)) / denom < 1e-10


@pytest.mark.slow
def test_multi_label_roi_equals_mean_over_all_its_sources(fsaverage_volume_model):
    """Broca = parsopercularis ∪ parstriangularis, weighted by source count."""
    model, _, subjects_dir = fsaverage_volume_model
    broca = resolve_rois(["Broca"], atlas="aparc+aseg", subjects_dir=subjects_dir)
    parts = resolve_rois(
        ["ctx-lh-parsopercularis", "ctx-lh-parstriangularis"],
        atlas="aparc+aseg",
        subjects_dir=subjects_dir,
    )
    merged = model.label_operator(broca, mri_resolution=False)[0]
    separate = model.label_operator(parts, mri_resolution=False)

    support = np.count_nonzero(separate, axis=1)
    weights = support / support.sum()
    np.testing.assert_allclose(merged, weights @ separate, atol=1e-12)


# Source modalities on ROIs (the configurations that used to be impossible)


def _modality_obj(tmp_path, params, **attrs):
    """A minimal _ModalityMixin carrying just what the source preps read."""
    import mne

    from mne_rt.modalities import _ModalityMixin

    class _Fake(_ModalityMixin):
        pass

    obj = _Fake()
    obj.params = params
    obj.winsize = 2.0
    obj._sfreq = 250.0
    obj.subject_fs_id = "fsaverage"
    obj.subjects_fs_dir = None
    obj.rec_info = mne.create_info(["a", "b"], 250.0, "eeg")
    for key, value in attrs.items():
        setattr(obj, key, value)
    return obj


def _prep_source(obj, name):
    """``name`` built from ``obj.params`` and prepared, as record_main does it.

    The class is called directly, so the deprecated label keys an old config
    file gave still reach it. What ``obj.params`` leaves out of the ROIs and
    pairs is unset, as in such a file's entry, and derived from the rest.
    """
    from mne_rt._modality import _REGISTRY, SessionContext

    unset = {"source_connectivity": ("rois", "pairs"), "source_graph": ("rois", "pair")}
    params = {**dict.fromkeys(unset.get(name, ("rois",))), **obj.params}
    modality = _REGISTRY[name](**params)
    ctx = SessionContext(
        name=name,
        base=name,
        params=params,
        sfreq=obj._sfreq,
        info=obj.rec_info,
        n_times=int(round(obj.winsize * obj._sfreq)),
        picks=None,
        stream=obj,
    )
    modality.prepare(ctx)
    return modality


class _StubModel:
    """Stands in for SourceModel so prep logic can be tested without anatomy."""

    def __init__(self, supports_kernel=True, n_roi=3):
        self.supports_kernel = supports_kernel
        self._n_roi = n_roi

    def roi_kernel(self, rois, mri_resolution=True):
        return np.eye(len(rois), 2)

    def label_operator(self, rois, mri_resolution=True):
        return np.eye(len(rois), 4)

    def channel_picks(self, ch_names):
        return np.arange(len(ch_names))

    def __repr__(self):
        return "<StubModel>"


@pytest.fixture()
def stub_source(monkeypatch):
    """Patch out SourceModel construction and ROI resolution."""
    import mne_rt.modalities as modalities

    model = _StubModel()
    monkeypatch.setattr(modalities._ModalityMixin, "_get_source_model", lambda self, **kw: model)
    monkeypatch.setattr(
        modalities,
        "resolve_rois",
        lambda names, **kw: [
            ROI(name=(n if isinstance(n, str) else next(iter(n))), members=("x",), kind="volume")
            for n in names
        ],
    )
    return model


def test_source_connectivity_accepts_two_left_hemisphere_rois(tmp_path, stub_source):
    """Broca-Wernicke: both -lh. The old prep rejected this outright."""
    obj = _modality_obj(
        tmp_path,
        {
            "rois": ["Broca", "Wernicke"],
            "atlas": "aparc+aseg",
            "frange": [8, 13],
            "method": "coh",
            "mode": "cwt_morlet",
            "inverse_method": "LCMV",
        },
    )
    conn = _prep_source(obj, "source_connectivity")
    np.testing.assert_array_equal(conn._indices[0], [0])
    np.testing.assert_array_equal(conn._indices[1], [1])


def test_source_connectivity_multiple_pairs(tmp_path, stub_source):
    """Broca-Wernicke and Broca-hippocampus in one modality."""
    obj = _modality_obj(
        tmp_path,
        {
            "rois": ["Broca", "Wernicke", "Hippocampus-lh"],
            "pairs": [["Broca", "Wernicke"], ["Broca", "Hippocampus-lh"]],
            "atlas": "aparc+aseg",
            "frange": [8, 13],
            "method": "imcoh",
            "mode": "cwt_morlet",
            "inverse_method": "LCMV",
        },
    )
    conn = _prep_source(obj, "source_connectivity")
    np.testing.assert_array_equal(conn._indices[0], [0, 0])
    np.testing.assert_array_equal(conn._indices[1], [1, 2])
    assert conn._method == "cohy" and conn._take_imag is True


def test_source_connectivity_requires_pairs_beyond_two_rois(tmp_path, stub_source):
    obj = _modality_obj(
        tmp_path,
        {
            "rois": ["A", "B", "C"],
            "atlas": "aparc+aseg",
            "frange": [8, 13],
            "method": "coh",
            "mode": "cwt_morlet",
            "inverse_method": "LCMV",
        },
    )
    with pytest.raises(ValueError, match="pairs"):
        _prep_source(obj, "source_connectivity")


def test_source_connectivity_unknown_pair_member(tmp_path, stub_source):
    obj = _modality_obj(
        tmp_path,
        {
            "rois": ["A", "B"],
            "pairs": [["A", "Nope"]],
            "atlas": "aparc+aseg",
            "frange": [8, 13],
            "method": "coh",
            "mode": "cwt_morlet",
            "inverse_method": "LCMV",
        },
    )
    with pytest.raises(ValueError, match="Nope"):
        _prep_source(obj, "source_connectivity")


def test_source_connectivity_rejects_bad_inverse_method(tmp_path, stub_source):
    obj = _modality_obj(
        tmp_path,
        {
            "rois": ["A", "B"],
            "atlas": "aparc+aseg",
            "frange": [8, 13],
            "method": "coh",
            "mode": "cwt_morlet",
            "inverse_method": "MAGIC",
        },
    )
    with pytest.raises(ValueError, match="inverse_method"):
        _prep_source(obj, "source_connectivity")


def test_phase_metric_refused_on_a_magnitude_estimate(tmp_path, monkeypatch):
    """imcoh on a free-orientation estimate is meaningless — refuse it."""
    import mne_rt.modalities as modalities

    model = _StubModel(supports_kernel=False)
    monkeypatch.setattr(modalities._ModalityMixin, "_get_source_model", lambda self, **kw: model)
    monkeypatch.setattr(
        modalities,
        "resolve_rois",
        lambda names, **kw: [ROI(name=n, members=("x",), kind="volume") for n in names],
    )
    obj = _modality_obj(
        tmp_path,
        {
            "rois": ["A", "B"],
            "atlas": "aparc+aseg",
            "frange": [8, 13],
            "method": "imcoh",
            "mode": "cwt_morlet",
            "inverse_method": "dSPM",
        },
    )
    with pytest.raises(ValueError, match="phase"):
        with pytest.warns(RuntimeWarning):
            _prep_source(obj, "source_connectivity")


def test_legacy_brain_labels_still_work(tmp_path, stub_source):
    """Old configs keep running, with a DeprecationWarning."""
    obj = _modality_obj(
        tmp_path,
        {
            "rois": None,  # what an old config file without rois now gives
            "brain_label_1": "transversetemporal-lh",
            "brain_label_2": "transversetemporal-rh",
            "atlas": "aparc",
            "frange": [8, 13],
            "method": "coh",
            "mode": "cwt_morlet",
            "inverse_method": "dSPM",
        },
    )
    with pytest.deprecated_call():
        conn = _prep_source(obj, "source_connectivity")
    np.testing.assert_array_equal(conn._indices[0], [0])
    np.testing.assert_array_equal(conn._indices[1], [1])


@pytest.mark.parametrize(
    "entry, overrides, expected",
    [
        ({"brain_label_1": "A", "brain_label_2": "B"}, {}, [("A", "B")]),  # the old labels
        ({}, {}, "No ROIs configured"),  # never the default ROIs
        # rois replace the labels, from the file or from modality_params.
        ({"rois": ["C", "D"], "brain_label_1": "A", "brain_label_2": "B"}, {}, [("C", "D")]),
        ({"brain_label_1": "A", "brain_label_2": "B"}, {"rois": ["C", "D"]}, [("C", "D")]),
    ],
)
def test_an_old_config_entry_keeps_its_labels_unless_rois_are_given(
    tmp_path, stub_source, entry, overrides, expected
):
    import warnings

    import yaml

    from mne_rt._params import get_params

    config = tmp_path / "config.yml"
    config.write_text(yaml.safe_dump({"NF_modality": {"source_connectivity": entry}}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", (FutureWarning, DeprecationWarning))
        params = get_params(config, "source_connectivity", overrides)
        obj = _modality_obj(tmp_path, params)
        if isinstance(expected, str):
            with pytest.raises(ValueError, match=expected):
                _prep_source(obj, "source_connectivity")
        else:
            assert _prep_source(obj, "source_connectivity")._labels == expected


def test_a_misspelt_or_old_source_parameter_is_refused():
    """The old label keys come only from a config file, which gives rois=None with them."""
    from mne_rt.modalities import SourceConnectivity, SourceGraph, SourcePower

    with pytest.raises(TypeError, match="unexpected parameter"):
        SourceConnectivity(roi=["A", "B"])
    for kwargs in ({"brain_label": "Broca"}, {"rois": ["A"], "brain_label": "Broca"}):
        with pytest.raises(TypeError, match="give the ROIs as 'rois'"):
            SourcePower(**kwargs)
    assert SourcePower(rois=None, brain_label="Broca").rois is None
    with pytest.raises(TypeError, match="give the edge as 'pair'"):
        SourceGraph(pairs=[["A", "B"]])
    assert SourceGraph(pair=None, pairs=[["A", "B"]]).pair is None


def test_an_old_source_graph_entry_s_pairs_give_way_to_its_pair(tmp_path):
    import yaml

    from mne_rt._params import get_params

    entry = {"rois": ["A", "B", "C"], "pair": ["A", "B"], "pairs": [["B", "C"]]}
    config = tmp_path / "config.yml"
    config.write_text(yaml.safe_dump({"NF_modality": {"source_graph": entry}}))
    with pytest.warns(FutureWarning, match="config_file"):
        with pytest.warns(DeprecationWarning, match="'pairs' is deprecated and ignored"):
            params = get_params(config, "source_graph", {})
    assert "pairs" not in params and params["pair"] == ["A", "B"]


@pytest.mark.parametrize("frange", [(10.2, 10.8), (13, 8), (200, 300)])
def test_a_source_power_band_with_no_bin_is_refused(tmp_path, stub_source, frange):
    """Every window's value would be the mean of nothing: NaN."""
    obj = _modality_obj(tmp_path, {"rois": ["A"], "frange": frange, "inverse_method": "LCMV"})
    obj.winsize = 1.0
    with pytest.raises(ValueError, match="holds no frequency bin"):
        _prep_source(obj, "source_power")


@pytest.mark.parametrize(
    "name, entry, expected",
    [
        # An old config file's entry replaces the defaults: what it leaves out is unset.
        ("source_connectivity", {"rois": ["Broca", "Wernicke"]}, [("Broca", "Wernicke")]),
        ("source_graph", {"rois": ["A", "B", "C", "D"], "pairs": [["C", "D"]]}, [("C", "D")]),
        ("source_graph", {"rois": ["A", "B", "C"]}, [("A", "B")]),
    ],
)
def test_an_old_config_entry_derives_what_it_leaves_out(
    tmp_path, stub_source, name, entry, expected
):
    obj = _modality_obj(tmp_path, dict(entry, inverse_method="LCMV"))
    modality = _prep_source(obj, name)
    assert modality._labels == expected
    # The report reads the pairs from the session's params: the derived ones too.
    resolved = modality._resolved_params()
    pairs = resolved["pairs"] or [resolved["pair"]]  # as the report reads them
    assert [tuple(p) for p in pairs] == expected


@pytest.mark.parametrize(
    "name, expected",
    [
        ("source_connectivity", [("transversetemporal-lh", "transversetemporal-rh")]),
        ("source_graph", [("transversetemporal-lh", "transversetemporal-rh")]),
    ],
)
def test_modality_params_keep_the_default_pair_whatever_the_rois_order(
    tmp_path, stub_source, name, expected
):
    """Derived from the ROIs, the pair would follow their order: another edge, or sign."""
    from mne_rt._params import get_params

    rois = ["superiortemporal-lh", "transversetemporal-rh", "transversetemporal-lh"]
    params = get_params(None, name, {"rois": rois[1:] if name == "source_connectivity" else rois})
    obj = _modality_obj(tmp_path, params)
    assert _prep_source(obj, name)._labels == expected


def test_source_modalities_refuse_picks(tmp_path, stub_source):
    """The head model's operator takes every channel it was built from."""
    from mne_rt._modality import SessionContext
    from mne_rt.modalities import SourcePower

    obj = _modality_obj(tmp_path, {})
    ctx = SessionContext("source_power", "source_power", {}, 250.0, obj.rec_info, 500, ["a"], obj)
    with pytest.raises(ValueError, match="'picks' must be None for source-space"):
        SourcePower(rois=["A"])._nf_for_session(ctx)


def test_a_source_subclass_may_fix_its_rois(tmp_path, stub_source):
    """Its __init__ need not take rois, nor pass them by keyword."""
    from mne_rt.modalities import SourcePower

    class Broca(SourcePower):
        def __init__(self, frange=(8, 13)):
            super().__init__(frange=frange, rois=["Broca"])

    class Passing(SourcePower):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)

    assert Broca().rois == ["Broca"]
    assert Passing(rois=["A"]).rois == ["A"]


def test_an_old_config_entry_s_stray_key_is_refused(tmp_path, stub_source):
    """As for every modality written as a class: a typo would run on the default."""
    from mne_rt._modality import make_modality

    obj = _modality_obj(tmp_path, {})
    with pytest.raises(TypeError, match=r"unexpected parameter\(s\) \['mode'\]"):
        make_modality(obj, "source_power", {"rois": ["A"], "mode": "cwt_morlet"})


def test_missing_rois_raises_actionable_error(tmp_path, stub_source):
    obj = _modality_obj(
        tmp_path,
        {
            "rois": None,
            "atlas": "aparc+aseg",
            "frange": [8, 13],
            "method": "coh",
            "mode": "cwt_morlet",
            "inverse_method": "LCMV",
        },
    )
    with pytest.raises(ValueError, match="list_rois"):
        _prep_source(obj, "source_connectivity")


def test_source_model_is_shared_across_modalities(tmp_path, monkeypatch):
    """Two bands of the same modality must not build two beamformers."""
    import mne_rt.modalities as modalities

    calls = []

    def _fake_from_stream(rt, *, method, atlas):
        calls.append((method, atlas))
        return _StubModel()

    monkeypatch.setattr(modalities.SourceModel, "from_stream", staticmethod(_fake_from_stream))
    obj = _modality_obj(tmp_path, {})
    # A head model is already present, so `_get_source_model` does not try to
    # build one -- this test is about the cache, not about construction.
    obj.src = object()
    for _ in range(3):
        obj._get_source_model(method="LCMV", atlas="aparc+aseg")
    obj._get_source_model(method="dSPM", atlas="aparc+aseg")
    assert calls == [("LCMV", "aparc+aseg"), ("dSPM", "aparc+aseg")]


def test_source_graph_needs_three_rois(tmp_path, stub_source):
    obj = _modality_obj(
        tmp_path,
        {
            "rois": ["Only"],
            "atlas": "aparc+aseg",
            "frange": [8, 13],
            "dist_type": "sqeuclidean",
            "alpha": 1,
            "beta": 1,
            "inverse_method": "LCMV",
        },
    )
    with pytest.raises(ValueError, match="at least three"):
        _prep_source(obj, "source_graph")


@pytest.mark.slow
def test_within_hemisphere_and_subcortical_connectivity_end_to_end(
    fsaverage_volume_model,
):
    """The Aphasia_NF configuration: Broca-Wernicke and Broca-hippocampus."""
    model, raw, subjects_dir = fsaverage_volume_model
    rois = resolve_rois(
        ["Broca", "Wernicke", "Hippocampus-lh"],
        atlas="aparc+aseg",
        subjects_dir=subjects_dir,
    )
    kernel = model.roi_kernel(rois)
    tcs = kernel @ raw.get_data()[:, :500]
    assert tcs.shape == (3, 500)
    assert np.all(np.isfinite(tcs))
    # each ROI must have its own signal, not a copy of a neighbour's
    assert not np.allclose(tcs[0], tcs[1])
    assert not np.allclose(tcs[0], tcs[2])


@pytest.mark.slow
def test_kernel_survives_a_bad_channel(baseline_raw, fs_subjects_dir):
    """Regression: one bad channel used to break every window.

    make_lcmv drops info["bads"], so the operator has fewer columns than the
    recording has rows. apply_lcmv_raw selects channels internally; the cached
    kernel must do the same, or `kernel @ data` fails on a shape mismatch.
    """
    import mne
    from mne.beamformer import make_lcmv

    from mne_rt._inverse import _compute_inv_operator

    raw = baseline_raw.copy()
    raw.info["bads"] = [raw.ch_names[5]]

    _, fwd, noise_cov, src, raw_fwd = _compute_inv_operator(
        raw, subjects_fs_dir=fs_subjects_dir, src_type="volume", make_inverse=False
    )
    data_cov = mne.compute_raw_covariance(raw_fwd, method="empirical", verbose=False)
    filters = make_lcmv(
        raw_fwd.info,
        fwd,
        data_cov,
        reg=0.05,
        noise_cov=noise_cov,
        pick_ori="max-power",
        weight_norm="unit-noise-gain",
        rank=None,
        verbose=False,
    )
    model = SourceModel(
        src=src,
        atlas="aparc+aseg",
        subject="fsaverage",
        subjects_dir=fs_subjects_dir,
        filters=filters,
        info=raw_fwd.info,
    )
    assert len(model.channel_names) < len(raw.ch_names)  # the bad one was dropped

    rois = resolve_rois(["Broca"], atlas="aparc+aseg", subjects_dir=fs_subjects_dir)
    kernel = model.roi_kernel(rois)
    picks = model.channel_picks(raw.ch_names)
    # the full window, exactly as record_main hands it over
    out = model.apply(raw.get_data()[:, :250], kernel=kernel, ch_picks=picks)
    assert out.shape == (1, 250)
    assert np.all(np.isfinite(out))


@pytest.mark.slow
def test_roi_restricted_volume_src_builds_a_usable_kernel(baseline_raw, fs_subjects_dir):
    """Regression: volume_label=[...] returned one SourceSpaces per label.

    The label operator reads a single interpolator/vertno, so a multi-space
    source space produced rows of the wrong length (or silent zeros).
    """
    import mne
    from mne.beamformer import make_lcmv

    from mne_rt._inverse import _compute_inv_operator

    labels = ["ctx-lh-parsopercularis", "ctx-lh-parstriangularis", "Left-Hippocampus"]
    _, fwd, noise_cov, src, raw_fwd = _compute_inv_operator(
        baseline_raw,
        subjects_fs_dir=fs_subjects_dir,
        src_type="volume",
        volume_labels=labels,
        make_inverse=False,
    )
    assert len(src) == 1, "volume_label must yield a single source space"

    data_cov = mne.compute_raw_covariance(raw_fwd, method="empirical", verbose=False)
    filters = make_lcmv(
        raw_fwd.info,
        fwd,
        data_cov,
        reg=0.05,
        noise_cov=noise_cov,
        pick_ori="max-power",
        weight_norm="unit-noise-gain",
        rank=None,
        verbose=False,
    )
    model = SourceModel(
        src=src,
        atlas="aparc+aseg",
        subject="fsaverage",
        subjects_dir=fs_subjects_dir,
        filters=filters,
        info=raw_fwd.info,
    )
    rois = resolve_rois(
        ["Broca", "Hippocampus-lh"], atlas="aparc+aseg", subjects_dir=fs_subjects_dir
    )
    kernel = model.roi_kernel(rois, mri_resolution=False)
    assert kernel.shape == (2, len(model.channel_names))
    assert np.all(np.isfinite(kernel))
    assert np.any(kernel[0] != 0) and np.any(kernel[1] != 0)


def test_empty_label_does_not_dilute_a_multi_label_roi():
    """A label with no source points must be dropped, not silently weighted.

    Counting atlas voxels rather than source points would give the empty label
    a share of the total and scale the surviving label's contribution below 1.
    """
    rows = {"A": np.array([0.5, 0.5, 0.0]), "Empty": np.zeros(3)}
    roi = ROI(name="AB", members=("A", "Empty"), kind="volume")
    from mne_rt.source import _row_supports

    op = SourceModel._merge_rows([roi], rows, _row_supports(rows), 3)
    np.testing.assert_allclose(op[0], rows["A"])
    assert op[0].sum() == pytest.approx(1.0)


def test_alias_inside_an_explicit_mapping(fake_atlas):
    """Aliases must work wherever a label name does, including in mappings."""
    (roi,) = resolve_rois(
        [{"Language": ["Broca", "ctx-lh-superiortemporal"]}],
        atlas="aparc+aseg",
        subjects_dir="/x",
    )
    assert roi.members == (
        "ctx-lh-parsopercularis",
        "ctx-lh-parstriangularis",
        "ctx-lh-superiortemporal",
    )


def test_two_bands_share_one_source_model_and_kernel(tmp_path, monkeypatch):
    """Two instances of a source modality must not rebuild the head model.

    This is the Aphasia_NF shape: one ROI set, one inverse method, several
    frequency bands. The forward model and the sensor-to-ROI operator depend
    on none of what differs between them.
    """
    import mne_rt.modalities as modalities

    model = _StubModel()
    n_model_builds = [0]
    n_kernel_builds = [0]

    def _fake_get_model(self, **kw):
        n_model_builds[0] += 1
        return model

    real_roi_kernel = model.roi_kernel

    def _counting_roi_kernel(rois, mri_resolution=True):
        n_kernel_builds[0] += 1
        return real_roi_kernel(rois, mri_resolution=mri_resolution)

    model.roi_kernel = _counting_roi_kernel
    monkeypatch.setattr(modalities._ModalityMixin, "_get_source_model", _fake_get_model)
    monkeypatch.setattr(
        modalities,
        "resolve_rois",
        lambda names, **kw: [
            ROI(name=(n if isinstance(n, str) else next(iter(n))), members=("x",), kind="volume")
            for n in names
        ],
    )

    base = {
        "rois": ["Broca", "Wernicke"],
        "atlas": "aparc+aseg",
        "method": "imcoh",
        "mode": "cwt_morlet",
        "inverse_method": "LCMV",
    }
    obj = _modality_obj(tmp_path, dict(base, frange=[4, 8]))

    # Two instances, exactly as record_main preps them: same object, params
    # swapped between prep calls.
    obj.params = dict(base, frange=[4, 8])
    theta = _prep_source(obj, "source_connectivity")
    obj.params = dict(base, frange=[8, 13])
    alpha = _prep_source(obj, "source_connectivity")

    # Each instance keeps its own band ...
    assert theta._freqs[0] != alpha._freqs[0]
    assert theta._freqs.max() <= 8 and alpha._freqs.min() >= 8
    # ... while the expensive, band-independent parts are built once.
    assert n_model_builds[0] == 2  # memoised inside _get_source_model itself
    assert n_kernel_builds[0] == 1
    assert theta._kernel is alpha._kernel


def test_the_viewer_circle_falls_back_to_the_rois_without_an_atlas(tmp_path):
    from mne_rt.source import atlas_nodes

    rois = [
        ROI("Broca", ("parsopercularis-lh",), "surface"),
        ROI("insula-rh", ("insula-rh",), "surface"),
    ]
    assert atlas_nodes(rois, atlas="aparc", subject="nobody", subjects_dir=tmp_path) == [
        "Broca",
        "insula-rh",
    ]


def test_the_viewer_circle_has_every_atlas_roi():
    """All of aparc, front to back, an alias beside its first label."""
    mne = pytest.importorskip("mne")
    try:
        subjects_dir = mne.datasets.fetch_fsaverage(verbose=False).parent
    except Exception as exc:  # pragma: no cover - network/OSF dependent
        pytest.skip(f"fsaverage unavailable: {exc}")
    from mne_rt.source import atlas_nodes

    rois = resolve_rois(
        ["Broca", "insula-lh"], atlas="aparc", subject="fsaverage", subjects_dir=subjects_dir
    )
    nodes = atlas_nodes(rois, atlas="aparc", subject="fsaverage", subjects_dir=subjects_dir)
    assert len(nodes) == 69  # aparc's 68 labels and Broca
    assert not any("unknown" in n for n in nodes)
    assert nodes[nodes.index("Broca") - 1] == "parsopercularis-lh"
    assert nodes.index("frontalpole-lh") < nodes.index("lateraloccipital-lh")


def test_an_roi_takes_its_labels_hemisphere_when_its_name_does_not_say():
    from mne_rt.source import _roi_sides

    rois = [
        ROI("LangL", ("parsopercularis-lh", "parstriangularis-lh"), "surface"),
        ROI("Both", ("insula-lh", "insula-rh"), "surface"),
        ROI("insula-rh", ("insula-rh",), "surface"),
    ]
    assert _roi_sides(rois) == {"LangL": -1}


@pytest.mark.slow
def test_a_volume_atlas_circle_runs_front_to_back(fsaverage_volume_model):
    _, _, subjects_dir = fsaverage_volume_model
    from mne_rt.source import atlas_nodes

    rois = resolve_rois(
        ["ctx-lh-insula"], atlas="aparc+aseg", subject="fsaverage", subjects_dir=subjects_dir
    )
    nodes = atlas_nodes(rois, atlas="aparc+aseg", subject="fsaverage", subjects_dir=subjects_dir)
    assert nodes.index("ctx-lh-frontalpole") < nodes.index("ctx-lh-lateraloccipital")
    assert not any("White-Matter" in n or "Ventricle" in n for n in nodes)
    assert "Left-VentralDC" in nodes  # the ventral diencephalon: grey matter


def test_source_connectivity_refuses_its_own_arguments_as_options(tmp_path, stub_source):
    """As sensor_connectivity's (whose tests try the options on a window too)."""
    base = {
        "rois": ["Broca", "Wernicke"],
        "atlas": "aparc+aseg",
        "method": "coh",
        "inverse_method": "LCMV",
    }
    for kw in ({"fmax": 30.0}, {"mode": "multitaper"}):
        with pytest.raises(TypeError, match="method_kw"):
            _prep_source(_modality_obj(tmp_path, {**base, "method_kw": kw}), "source_connectivity")


@pytest.mark.parametrize(
    "given",
    [
        {"source_power": {"method": "MNE"}},
        {"source_power@left": {"method": "MNE"}},
        {"method": "MNE"},  # the flat form
    ],
    ids=["nested", "instance", "flat"],
)
def test_source_power_s_method_is_now_inverse_method(given):
    """Deprecated until 1.6, as source_connectivity and source_graph name it."""
    from mne_rt._params import get_params

    instance = "source_power@left" if "source_power@left" in given else None
    with pytest.warns(FutureWarning, match="`method` is now `inverse_method`"):
        params = get_params(None, "source_power", given, instance=instance)
    assert params["inverse_method"] == "MNE" and "method" not in params


def test_source_power_s_method_in_a_config_file_or_the_class(tmp_path):
    from mne_rt._params import get_params
    from mne_rt.modalities import SourcePower

    config = tmp_path / "config.yml"
    config.write_text("NF_modality:\n  source_power:\n    rois: [A]\n    method: LCMV\n")
    with pytest.warns(FutureWarning, match="inverse_method"):
        params = get_params(config, "source_power", {})
    assert params["inverse_method"] == "LCMV" and "method" not in params
    with pytest.warns(FutureWarning, match="inverse_method"):
        mod = SourcePower(method="eLORETA")
    assert mod.inverse_method == "eLORETA"
    with pytest.warns(FutureWarning, match="inverse_method"):
        assert mod.method == "eLORETA"
    with pytest.raises(ValueError, match="same parameter"):
        get_params(None, "source_power", {"method": "MNE", "inverse_method": "dSPM"})


def test_source_power_refuses_both_names_and_feeds_an_old_prep_the_old_one(monkeypatch):
    """A 1.3 _source_power_prep on the stream read params['method']."""
    from mne_rt._modality import _MixinModality
    from mne_rt.modalities import SourcePower

    for args, kwargs in [
        ((), {"inverse_method": "MNE", "method": "sLORETA"}),
        ((), {"inverse_method": "dSPM", "method": "MNE"}),  # its default, given
        (((8, 13), ["A"], None, "dSPM"), {"method": "MNE"}),  # given by position
    ]:
        with pytest.raises(ValueError, match="same parameter"):
            SourcePower(*args, **kwargs)

    class _Stream:
        params = None

        def _source_power(self, window):
            return 0.0, 0.0

        def _source_power_prep(self):
            seen = self.params["method"]
            self.params["frange"] = [9, 11]  # what it works out, the report reads
            return {"seen": seen}

    params = {"inverse_method": "LCMV", "frange": [8, 13]}
    mod = _MixinModality(_Stream(), "source_power")
    mod.prepare(type("Ctx", (), {"params": params})())
    assert mod._kwargs == {"seen": "LCMV"}
    assert params == {"inverse_method": "LCMV", "frange": [9, 11]}


@pytest.mark.parametrize(
    "prep, expected",
    [
        (lambda p: p.pop("method"), "LCMV"),  # takes the old name out
        (lambda p: p.__setitem__("inverse_method", "MNE"), "MNE"),  # writes the new name
        (lambda p: p.__setitem__("method", "eLORETA"), "eLORETA"),  # writes the old name
    ],
    ids=["pop-old", "write-new", "write-old"],
)
def test_what_an_old_prep_does_with_its_params_is_kept(prep, expected):
    from mne_rt._modality import _MixinModality

    class _Stream:
        params = None

        def _source_power(self, window):
            return 0.0, 0.0

        def _source_power_prep(self):
            prep(self.params)
            return {}

    params = {"inverse_method": "LCMV"}
    _MixinModality(_Stream(), "source_power").prepare(type("Ctx", (), {"params": params})())
    assert params == {"inverse_method": expected}
