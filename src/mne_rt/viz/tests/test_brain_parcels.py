"""Tests for mne_rt.viz._brain_parcels: atlases on the brain display, no pyvista."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from mne_rt.viz._brain_data import N_ICO5, to_display
from mne_rt.viz._brain_parcels import (
    PARCELLATIONS,
    _locate,
    load_parcellation,
    vertex_normals,
)


pytestmark = pytest.mark.slow  # fsaverage


@pytest.fixture(scope="module")
def fs_dir():
    import mne

    try:
        return Path(mne.datasets.fetch_fsaverage(verbose=False))
    except Exception as exc:  # offline, or a failed download
        pytest.skip(f"fsaverage unavailable: {exc}")


@pytest.fixture(scope="module")
def aparc(fs_dir):
    return load_parcellation("aparc", fs_dir)


def test_parcel_values_with_empty_parcels_last():
    """A parcel without a display vertex, last, made reduceat raise on every frame."""
    from mne_rt.viz._brain_parcels import Parcellation

    empty = np.empty((0, 2), dtype=int)
    p = Parcellation(
        name="toy",
        names=["a", "b", "c", "d"],
        colors=np.zeros((4, 3)),
        vertex_parcel=np.array([0, 0, -1, 2, 2, 2]),
        seg_tri=empty,
        seg_bary=np.empty((0, 2, 3)),
        seg_parcels=empty,
    )
    values = np.array([1.0, 3.0, 9.0, 4.0, np.nan, 6.0])
    np.testing.assert_allclose(p.parcel_values(values), [2.0, np.nan, 5.0, np.nan])
    np.testing.assert_allclose(p.parcel_values(values, "max"), [3.0, np.nan, 6.0, np.nan])


def test_unknown_atlas_raises():
    with pytest.raises(ValueError, match="parc must be one of"):
        load_parcellation("aparc.DKTatlas40")


@pytest.mark.parametrize("parc", list(PARCELLATIONS))
def test_parcels_are_the_atlas_labels_without_the_medial_wall(parc, fs_dir):
    import mne

    p = load_parcellation(parc, fs_dir)
    labels = [
        lab.name
        for hemi in ("lh", "rh")
        for lab in mne.read_labels_from_annot(
            "fsaverage", parc, hemi=hemi, subjects_dir=fs_dir.parent, verbose=False
        )
    ]
    assert p.names == [n for n in labels if not n.lower().startswith("unknown")]
    assert p.colors.shape == (p.n_parcels, 3)
    assert p.vertex_parcel.shape == (2 * N_ICO5,)
    assert p.vertex_parcel.max() == p.n_parcels - 1
    # The right hemisphere's parcels come after the left's.
    n_lh = sum(n.endswith("-lh") for n in p.names)
    assert (p.vertex_parcel[N_ICO5:][p.vertex_parcel[N_ICO5:] >= 0] >= n_lh).all()


@pytest.mark.parametrize("mode", ["mean", "max"])
def test_parcel_values_match_mne_extract_label_time_course(mode, aparc, fs_dir):
    """MNE's own label extraction is the reference."""
    import mne

    src = mne.read_source_spaces(fs_dir / "bem" / "fsaverage-ico-5-src.fif", verbose=False)
    vertices = [s["vertno"] for s in src]
    data = np.random.default_rng(0).random((sum(len(v) for v in vertices), 2))
    stc = mne.SourceEstimate(data, vertices, 0.0, 1.0, subject="fsaverage")
    labels = [
        lab
        for hemi in ("lh", "rh")
        for lab in mne.read_labels_from_annot(
            "fsaverage", "aparc", hemi=hemi, subjects_dir=fs_dir.parent, verbose=False
        )
        if not lab.name.startswith("unknown")
    ]
    expected = mne.extract_label_time_course(stc, labels, src, mode=mode, verbose=False)
    for k in range(2):
        values = np.concatenate(to_display(data[:, k], vertices))
        np.testing.assert_allclose(aparc.parcel_values(values, mode), expected[:, k])


def test_parcel_values_leave_out_vertices_without_a_value(aparc):
    values = np.ones(2 * N_ICO5)
    first = np.flatnonzero(aparc.vertex_parcel == 0)
    values[first[0]] = np.nan
    values[first[1]] = 3.0
    mean = aparc.parcel_values(values)
    assert mean[0] == pytest.approx((len(first) - 2 + 3.0) / (len(first) - 1))
    values[first] = np.nan  # a parcel with no value at all
    assert np.isnan(aparc.parcel_values(values)[0])
    assert np.isnan(aparc.parcel_values(values, "max")[0])
    assert aparc.parcel_values(values, "max")[1] == 1.0
    with pytest.raises(ValueError, match="mode"):
        aparc.parcel_values(values, "pca_flip")


def test_index_names_a_parcel(aparc):
    assert aparc.names[aparc.index("precentral-rh")] == "precentral-rh"
    with pytest.raises(ValueError, match="no parcel"):
        aparc.index("precentral")


def test_borders_are_fine_and_unbroken(aparc, fs_dir):
    """On the ico-5 mesh they zig-zagged along its 4 mm triangle edges; they
    are traced on the full surface, and join up without gaps."""
    import mne
    from mne.surface import _get_ico_surface

    tris5 = _get_ico_surface(5)["tris"]
    sphere = np.concatenate(
        [mne.read_surface(fs_dir / "surf" / f"{h}.sphere")[0][:N_ICO5] for h in ("lh", "rh")]
    )
    sphere[N_ICO5:, 0] += 500  # the two hemispheres apart, as on the display
    faces = np.concatenate([tris5, tris5 + N_ICO5])
    ends = aparc.border_points(sphere, faces, lift=0.0).reshape(-1, 2, 3)
    lengths = np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
    assert lengths.max() < 1.2  # mm, on the 100 mm sphere: ico-7 steps, not ico-5's
    # Every point where a border crosses an edge is shared by the segments of
    # the two triangles on either side of it: no loose ends.
    _, counts = np.unique(np.round(ends.reshape(-1, 3), 4), axis=0, return_counts=True)
    assert set(counts) <= {2, 3}  # 3: where three parcels meet
    assert (aparc.seg_parcels[:, 0] != aparc.seg_parcels[:, 1]).all()


def test_border_points_follow_the_surface_shown(aparc):
    """Kept as positions in the display's triangles, the borders lie on any
    surface; lifted along its normals, they are drawn over it."""
    from mne.surface import _get_ico_surface

    ico = _get_ico_surface(5)
    tris5 = ico["tris"]
    faces = np.concatenate([tris5, tris5 + N_ICO5])
    points = np.concatenate([ico["rr"] * 80, ico["rr"] * 80 + [300, 0, 0]])
    on = aparc.border_points(points, faces, lift=0.0)
    lifted = aparc.border_points(points, faces, lift=0.5)
    centre = np.where(on[:, :1] > 150, [[300, 0, 0]], 0.0)
    r_on = np.linalg.norm(on - centre, axis=1)
    assert r_on.max() <= 80 + 1e-6 and r_on.min() > 79  # on the chords of the 80 mm sphere
    r_lifted = np.linalg.norm(lifted - centre, axis=1)
    np.testing.assert_allclose(r_lifted - r_on, 0.5, atol=0.01)


def test_locate_recovers_barycentric_coordinates():
    from mne.surface import _get_ico_surface

    ico = _get_ico_surface(3)
    rng = np.random.default_rng(1)
    tri = rng.integers(len(ico["tris"]), size=200)
    w = rng.dirichlet([2, 2, 2], size=200)
    pts = (ico["rr"][ico["tris"][tri]] * w[:, :, None]).sum(axis=1)
    found, bary = _locate(pts, ico["rr"], ico["tris"])
    np.testing.assert_array_equal(found, tri)
    np.testing.assert_allclose(bary, w, atol=1e-9)


def test_vertex_normals_point_out_of_a_sphere():
    from mne.surface import _get_ico_surface

    ico = _get_ico_surface(2)
    n = vertex_normals(ico["rr"], ico["tris"])
    np.testing.assert_allclose((n * ico["rr"]).sum(axis=1), 1.0, atol=0.02)
