"""Cortical parcellations on the brain display, without pyvista or Qt.

An atlas's parcels on the display's ico-5 cortex: which parcel each vertex is
in, the parcels' borders, and each parcel's value in a frame.

The borders are traced on fsaverage's full surface (163 842 vertices per
hemisphere), not on the ico-5 one the display draws: traced on the coarse mesh,
they zig-zagged along its triangle edges, about 4 mm long. fsaverage is an
ico-7 subdivision, so each point of a fine border lies in one of the ico-5
triangles; kept as a position within that triangle, it is on the displayed
surface whichever surface (inflated, pial, white, sphere) is shown.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mne_rt.viz._brain_data import N_ICO5

#: The atlases fsaverage comes with, by annotation name.
PARCELLATIONS = {"aparc": "Desikan-Killiany", "aparc.a2009s": "Destrieux"}

#: How the parcel's value in a frame is taken from its vertices', as MNE's
#: ``extract_label_time_course`` modes of the same names.
EXTRACT_MODES = ("mean", "max")


@dataclass
class Parcellation:
    """One atlas on the display's two ico-5 hemispheres, ``lh`` first.

    Attributes
    ----------
    name : str
        The annotation, e.g. ``"aparc"``.
    names : list of str
        Each parcel's label name, e.g. ``"precentral-lh"``.
    colors : ndarray, shape (n_parcels, 3)
        Each parcel's colour in the atlas, RGB in ``[0, 1]``.
    vertex_parcel : ndarray of int, shape (2 * N_ICO5,)
        The parcel of each display vertex; -1 for none (the medial wall).
    seg_tri : ndarray of int, shape (n_segments, 2)
        For both ends of each border segment, the display triangle it lies in
        (the right hemisphere's numbered after the left's).
    seg_bary : ndarray, shape (n_segments, 2, 3)
        Each end's barycentric coordinates in that triangle.
    seg_parcels : ndarray of int, shape (n_segments, 2)
        The parcels on the two sides of each segment (-1 for none).
    """

    name: str
    names: list
    colors: np.ndarray
    vertex_parcel: np.ndarray
    seg_tri: np.ndarray
    seg_bary: np.ndarray
    seg_parcels: np.ndarray

    def __post_init__(self) -> None:
        # The vertices of every parcel, contiguous, for parcel_values.
        member = np.flatnonzero(self.vertex_parcel >= 0)
        order = np.argsort(self.vertex_parcel[member], kind="stable")
        self._members = member[order]
        counts = np.bincount(self.vertex_parcel[member], minlength=len(self.names))
        # Where each parcel with a vertex starts; one without has none to reduce
        # (and, last, would start past the end, which reduceat refuses).
        self._nonempty = counts > 0
        self._starts = (np.cumsum(counts) - counts)[self._nonempty]

    @property
    def n_parcels(self) -> int:
        """The number of parcels, both hemispheres."""
        return len(self.names)

    def index(self, name: str) -> int:
        """The parcel called ``name``."""
        try:
            return self.names.index(name)
        except ValueError:
            raise ValueError(f"{self.name} has no parcel {name!r}.") from None

    def parcel_values(self, values: np.ndarray, mode: str = "mean") -> np.ndarray:
        """Every parcel's value from one value per display vertex.

        Parameters
        ----------
        values : ndarray, shape (2 * N_ICO5,)
            ``lh`` then ``rh``; NaN where there is no value, which is left out.
        mode : {"mean", "max"}
            Over the parcel's vertices.

        Returns
        -------
        ndarray, shape (n_parcels,)
            NaN for a parcel with no value.
        """
        if mode not in EXTRACT_MODES:
            raise ValueError(f"mode must be one of {EXTRACT_MODES}, got {mode!r}.")
        v = np.asarray(values, dtype=float)[self._members]
        finite = np.isfinite(v)
        out = np.full(self.n_parcels, np.nan)
        if not len(self._starts):
            return out
        if mode == "mean":
            sums = np.add.reduceat(np.where(finite, v, 0.0), self._starts)
            n = np.add.reduceat(finite.astype(float), self._starts)
            with np.errstate(invalid="ignore", divide="ignore"):
                part = sums / n
        else:
            part = np.maximum.reduceat(np.where(finite, v, -np.inf), self._starts)
            part[~np.isfinite(part)] = np.nan
        out[self._nonempty] = part
        return out

    def border_points(
        self,
        points: np.ndarray,
        faces: np.ndarray,
        lift: float = 0.3,
        segments: np.ndarray | None = None,
        normals: np.ndarray | None = None,
    ):
        """Both ends of border segments, on a display surface.

        Parameters
        ----------
        points : ndarray, shape (2 * N_ICO5, 3)
            The display's vertices, on whichever surface it shows.
        faces : ndarray of int, shape (n_triangles, 3)
            Its triangles.
        lift : float
            Millimetres off the surface along its normals, so that the lines
            are drawn over it rather than flickering through it.

        segments : ndarray of int | None
            Only these segments; ``None`` for all.
        normals : ndarray, shape (2 * N_ICO5, 3) | None
            The surface's :func:`vertex_normals`, if already computed.

        Returns
        -------
        ndarray, shape (2 * n_segments, 3)
            Segment ``i`` runs from row ``2 i`` to row ``2 i + 1``.
        """
        if normals is None:
            normals = vertex_normals(points, faces)
        seg = slice(None) if segments is None else segments
        tri = faces[self.seg_tri[seg].ravel()]  # (2 n, 3) vertex indices
        w = self.seg_bary[seg].reshape(-1, 3, 1)
        pos = (points[tri] * w).sum(axis=1)
        nrm = (normals[tri] * w).sum(axis=1)
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
        return pos + lift * nrm


def vertex_normals(points: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Unit normals at the vertices, the area-weighted mean of their triangles'."""
    p0, p1, p2 = (points[faces[:, i]] for i in range(3))
    face_n = np.cross(p1 - p0, p2 - p0)  # length: twice the area
    normals = np.zeros_like(points, dtype=float)
    for i in range(3):
        np.add.at(normals, faces[:, i], face_n)
    return normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12)


def load_parcellation(parc: str, fs_dir: Path | str | None = None) -> Parcellation:
    """An fsaverage atlas, ready for the display.

    Parameters
    ----------
    parc : str
        One of :data:`PARCELLATIONS`.
    fs_dir : path-like | None
        fsaverage's directory; ``None`` fetches MNE's.
    """
    import mne
    from mne.surface import _get_ico_surface

    if parc not in PARCELLATIONS:
        raise ValueError(f"parc must be one of {list(PARCELLATIONS)}, got {parc!r}.")
    fs_dir = Path(fs_dir if fs_dir is not None else mne.datasets.fetch_fsaverage(verbose=False))
    tris5 = _get_ico_surface(5)["tris"]

    names, colors, vertex_parcel = [], [], []
    seg_tri, seg_bary, seg_parcels = [], [], []
    for h, hemi in enumerate(("lh", "rh")):
        labels = mne.read_labels_from_annot(
            fs_dir.name, parc, hemi=hemi, subjects_dir=fs_dir.parent, verbose=False
        )
        # The medial wall is not a parcel: no value, nothing to pick.
        labels = [lab for lab in labels if lab.name.rsplit("-", 1)[0].lower() != "unknown"]
        sphere, fine_tris = mne.read_surface(fs_dir / "surf" / f"{hemi}.sphere")
        ids = np.full(len(sphere), -1)
        for i, lab in enumerate(labels):
            ids[lab.vertices] = len(names) + i
        names += [lab.name for lab in labels]
        colors += [lab.color[:3] for lab in labels]
        vertex_parcel.append(ids[:N_ICO5])  # fsaverage's first vertices are ico-5's

        ends, sides = _border_segments(sphere, fine_tris, ids)
        tri, bary = _locate(ends.reshape(-1, 3), sphere[:N_ICO5], tris5)
        seg_tri.append(tri.reshape(-1, 2) + h * len(tris5))
        seg_bary.append(bary.reshape(-1, 2, 3))
        seg_parcels.append(sides)

    return Parcellation(
        name=parc,
        names=names,
        colors=np.asarray(colors, dtype=float),
        vertex_parcel=np.concatenate(vertex_parcel),
        seg_tri=np.concatenate(seg_tri),
        seg_bary=np.concatenate(seg_bary),
        seg_parcels=np.concatenate(seg_parcels),
    )


def _border_segments(points, tris, ids):
    """Where the parcels meet, as segments across the triangles they share.

    A triangle with two parcels gets one segment, between the midpoints of the
    two edges that cross from one to the other; one with three gets three,
    from its centroid to each edge's midpoint. Together the segments join up
    into lines halfway between the parcels' vertices.

    Returns
    -------
    ends : ndarray, shape (n_segments, 2, 3)
    sides : ndarray of int, shape (n_segments, 2)
        The parcels on either side of each.
    """
    t = tris
    a, b, c = ids[t[:, 0]], ids[t[:, 1]], ids[t[:, 2]]
    ends, sides = [], []

    # Two parcels: turn each triangle so that its odd vertex comes last.
    two = []
    for odd, (i, j, k) in ((2, (0, 1, 2)), (0, (1, 2, 0)), (1, (2, 0, 1))):
        ids_t = (a, b, c)
        sel = (ids_t[i] == ids_t[j]) & (ids_t[j] != ids_t[k])
        two.append(t[sel][:, [i, j, k]])
    two = np.concatenate(two)
    p, q, r = (points[two[:, i]] for i in range(3))
    ends.append(np.stack([(p + r) / 2, (q + r) / 2], axis=1))
    sides.append(np.stack([ids[two[:, 0]], ids[two[:, 2]]], axis=1))

    # Three parcels: a Y from the centroid.
    three = t[(a != b) & (b != c) & (a != c)]
    p, q, r = (points[three[:, i]] for i in range(3))
    g = (p + q + r) / 3
    for (u, iu), (v, iv) in (((p, 0), (q, 1)), ((q, 1), (r, 2)), ((r, 2), (p, 0))):
        ends.append(np.stack([g, (u + v) / 2], axis=1))
        sides.append(np.stack([ids[three[:, iu]], ids[three[:, iv]]], axis=1))
    return np.concatenate(ends), np.concatenate(sides)


def _locate(pts, verts, tris):
    """The triangle of ``tris`` each point is on, and its barycentric coordinates.

    For points on (or just off) the surface ``verts``/``tris``: of the triangles
    around the three nearest vertices, the one the point projects into, or
    nearest to it.
    """
    from scipy.spatial import cKDTree

    # Triangles around each vertex, padded with -1 (at most 6 on an icosahedron's).
    order = np.argsort(tris.ravel(), kind="stable")
    vert_of = tris.ravel()[order]
    counts = np.bincount(vert_of, minlength=len(verts))
    width = counts.max()
    around = np.full((len(verts), width), -1)
    slot = np.arange(len(order)) - np.repeat(np.cumsum(counts) - counts, counts)
    around[vert_of, slot] = order // 3

    _, near = cKDTree(verts).query(pts, k=3)
    cand = around[near].reshape(len(pts), -1)  # (n, 3 * width)
    valid = cand >= 0
    cand = np.where(valid, cand, 0)

    v0, v1, v2 = (verts[tris[cand, i]] for i in range(3))
    e0, e1, d = v1 - v0, v2 - v0, pts[:, None, :] - v0
    d00 = (e0 * e0).sum(-1)
    d01 = (e0 * e1).sum(-1)
    d11 = (e1 * e1).sum(-1)
    d20 = (d * e0).sum(-1)
    d21 = (d * e1).sum(-1)
    den = d00 * d11 - d01 * d01
    w1 = (d11 * d20 - d01 * d21) / den
    w2 = (d00 * d21 - d01 * d20) / den
    w0 = 1.0 - w1 - w2
    # Inside, or least outside: the largest smallest coordinate.
    score = np.where(valid, np.minimum(np.minimum(w0, w1), w2), -np.inf)
    best = score.argmax(axis=1)
    rows = np.arange(len(pts))
    bary = np.stack([w0[rows, best], w1[rows, best], w2[rows, best]], axis=1)
    # A point a hair outside (rounding, the sphere's curvature) is moved onto it.
    bary = np.clip(bary, 0.0, None)
    bary /= bary.sum(axis=1, keepdims=True)
    return cand[rows, best], bary
