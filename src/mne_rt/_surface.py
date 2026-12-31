"""fsaverage surfaces and flat maps for the brain viewers."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mne import (
    read_labels_from_annot,
)
from mne.datasets import fetch_fsaverage
from mne.surface import read_surface
from mne.viz import create_3d_figure, get_brain_class, set_3d_backend
from nibabel.freesurfer import read_morph_data

from mne_rt._logging import logger


def plot_glass_brain(bl1, bl2=None):
    """Plot one or two brain labels on an fsaverage glass brain.

    Parameters
    ----------
    bl1 : str
            Name of the first brain label (must exist in the 'aparc' parcellation).
    bl2 : str | None, optional
            Name of the second brain label. If None (default), only ``bl1`` is
            displayed.

    Returns
    -------
    fig_brain : matplotlib.figure.Figure
            Figure containing the glass brain plots with highlighted labels.

    Notes
    -----
    This function uses the ``fsaverage`` subject and the ``aparc`` parcellation
    from FreeSurfer. The labels are displayed on a cortical surface rendering
    using four different views (frontal, dorsal, frontal, lateral).
    """
    brain_kwargs = dict(alpha=0.15, background="white", cortex="low_contrast", size=(800, 600))
    brain_labels = read_labels_from_annot(subject="fsaverage", parc="aparc")
    bl_names = [bl.name for bl in brain_labels]
    views = ["frontal", "dorsal", "frontal", "frontal"]
    azimuths = [180, 0, 0, -90]
    fig_brain, axs = plt.subplots(1, 4, figsize=(12, 3))

    for view, azimuth, ax in zip(views, azimuths, axs):
        create_3d_figure(size=(100, 100), bgcolor=(0, 0, 0))
        Brain = get_brain_class()
        brain = Brain("fsaverage", hemi="both", surf="pial", **brain_kwargs)

        if bl2 is None:
            idx = bl_names.index(bl1)
            brain.add_label(
                brain_labels[idx], hemi="both", color="#d62728", borders=False, alpha=0.8
            )

        if bl2 is not None:
            for bl, color in zip([bl1, bl2], ["#1f77b4", "#d62728"]):
                idx = bl_names.index(bl)
                brain.add_label(
                    brain_labels[idx], hemi="both", color=color, borders=False, alpha=0.8
                )

        brain.show_view(view=view, azimuth=azimuth)
        img = brain.screenshot()
        ax.imshow(img)
        ax.axis("off")
    fig_brain.tight_layout()

    return fig_brain


def _fsaverage_dir(subjects_dir=None) -> Path:
    """The ``fsaverage`` directory to draw: the one in ``subjects_dir``, if any.

    Otherwise MNE's copy, which :func:`mne.datasets.fetch_fsaverage` downloads
    on first use (about 700 MB).

    Parameters
    ----------
    subjects_dir : str | Path | None
        A FreeSurfer subjects directory, such as ``$FREESURFER_HOME/subjects``
        or MNE's sample dataset's ``subjects``; or its ``fsaverage``.

    Returns
    -------
    fs_dir : Path
        The ``fsaverage`` subject's directory.
    """
    if subjects_dir is not None:
        subjects_dir = Path(subjects_dir).expanduser()
        for fs_dir in (subjects_dir / "fsaverage", subjects_dir):  # or fsaverage itself
            if fs_dir.name == "fsaverage" and (fs_dir / "surf").is_dir():
                return fs_dir
        # Loud: a mistyped directory would otherwise cost a silent 700 MB download.
        logger.warning("No fsaverage in %s: drawing MNE's, downloaded on first use.", subjects_dir)
    return Path(fetch_fsaverage(verbose=False))


def _centre_hemi(verts: np.ndarray, hemi: str, hemi_distance: float) -> np.ndarray:
    """Move a hemisphere, in place, so its medial wall sits at ±hemi_distance/2."""
    if hemi == "lh":
        verts[:, 0] -= verts[:, 0].max() + hemi_distance / 2
    else:
        verts[:, 0] -= verts[:, 0].min() - hemi_distance / 2
    return verts


def _surface_points(subjects_dir, surf: str, hemi_distance=20.0, grade=None) -> np.ndarray:
    """Both hemispheres' vertices only, placed as :func:`setup_surface` places them."""
    if surf == "flat":
        return _flat_points(subjects_dir, hemi_distance, grade)[0]
    fs_dir = _fsaverage_dir(subjects_dir)
    points = []
    for hemi in ("lh", "rh"):
        verts, _ = read_surface(fs_dir / "surf" / f"{hemi}.{surf}")
        if grade is not None:
            from mne.surface import _get_ico_surface

            verts = verts[: _get_ico_surface(grade)["tris"].max() + 1]
        points.append(_centre_hemi(verts, hemi, hemi_distance))
    return np.vstack(points)


def _has_flat_patch(subjects_dir=None) -> bool:
    """Whether fsaverage has the flat patches, ``?h.cortex.patch.flat``."""
    fs_dir = _fsaverage_dir(subjects_dir)
    return all((fs_dir / "surf" / f"{h}.cortex.patch.flat").is_file() for h in ("lh", "rh"))


def _flat_points(subjects_dir, hemi_distance=20.0, grade=None):
    """fsaverage's flat patches, placed as :func:`setup_surface` places a surface.

    Returns
    -------
    points : ndarray, shape (n_vertices, 3)
        Both hemispheres' vertices, in the plane ``z = 0``, seen from ``+z``. A
        vertex the patch leaves out (the medial wall) is put on its nearest
        neighbour in the patch, so that it stays inside the map.
    in_patch : ndarray of bool, shape (n_vertices,)
        Whether the patch has the vertex.
    """
    from mne.surface import _read_patch
    from scipy.spatial import cKDTree

    fs_dir = _fsaverage_dir(subjects_dir)
    points, in_patch = [], []
    for hemi in ("lh", "rh"):
        coords, tris, _ = _read_patch(str(fs_dir / "surf" / f"{hemi}.cortex.patch.flat"))
        inside = np.zeros(len(coords), bool)
        inside[np.unique(tris)] = True
        # As MNE's Brain turns it: hemispheres side by side along x, front up.
        coords = coords[:, [1, 0, 2]]
        coords[:, 1] *= -1
        if grade is not None:
            from mne.surface import _get_ico_surface

            n = _get_ico_surface(grade)["tris"].max() + 1
            coords, inside = coords[:n], inside[:n]
        if not inside.all():
            infl, _ = read_surface(fs_dir / "surf" / f"{hemi}.inflated")
            infl = infl[: len(coords)]
            near = cKDTree(infl[inside]).query(infl[~inside])[1]
            coords[~inside] = coords[inside][near]
        points.append(_centre_hemi(coords, hemi, hemi_distance))
        in_patch.append(inside)
    return np.vstack(points), np.concatenate(in_patch)


def setup_surface(subjects_dir=None, hemi_distance=20.0, surf="inflated", grade=None):
    """Prepare a PyVista mesh of the fsaverage brain for both hemispheres.

    Draws the ``fsaverage`` of ``subjects_dir`` if it has one, else MNE's,
    which :func:`mne.datasets.fetch_fsaverage` downloads on first use.

    Parameters
    ----------
    subjects_dir : str | Path | None
            A FreeSurfer subjects directory holding ``fsaverage``.

            .. versionchanged:: 1.4.0
               Used: MNE's fsaverage was fetched and drawn whatever it was.
    hemi_distance : float, default 20.0
            Gap in mm between the medial walls of the two hemispheres.
            Each hemisphere is centred so that its medial face sits at
            ±hemi_distance/2, giving a consistent gap across all surfaces.
    surf : str, default "inflated"
            Surface geometry to load.  One of ``"inflated"``, ``"pial"``,
            ``"white"``, ``"sphere"``.
    grade : int | None, default None
            Build the mesh of the ico-``grade`` subdivision instead of the full
            surface. fsaverage numbers its vertices hierarchically, so those
            are its first vertices and MNE's icosahedron triangles join them.
            ``5`` gives exactly the 10 242 vertices per hemisphere of an ico-5
            source space, so ``nn_map`` is then the identity.

            .. versionadded:: 1.3.0

    Returns
    -------
    hemi_offsets : dict
            Mapping ``{"lh": 0, "rh": n_lh_vertices}``.
    scalars_full : ndarray, shape (n_total_vertices,)
            Zero-initialised activity array covering both hemispheres.
    mesh : pyvista.PolyData
            Combined bilateral mesh with ``"base"`` (sulcal depth) and
            ``"activity"`` scalar arrays.
    verts_stc : dict
            Mapping ``{"lh": ndarray, "rh": ndarray}`` of ico-5 source
            vertex indices (0..10241 for each hemisphere).
    nn_map : dict
            Mapping ``{"lh": ndarray, "rh": ndarray}``.  For each full-
            surface vertex, the index of the nearest ico-5 source vertex.
            Used to spread source-space values to the full mesh so that
            the activity overlay looks smooth rather than point-like.
    """
    try:  # here, not with mne_rt: it loads VTK, and Qt through pyvistaqt
        import pyvista as pv
    except ImportError as exc:
        raise ImportError(
            "pyvista is required for brain surface visualisation. "
            "Install it with:  pip install 'mne-rt[viz]'"
        ) from exc
    from scipy.spatial import cKDTree

    fs_dir = _fsaverage_dir(subjects_dir)
    set_3d_backend("pyvistaqt")

    lh_sulc = read_morph_data(fs_dir / "surf" / "lh.sulc")
    rh_sulc = read_morph_data(fs_dir / "surf" / "rh.sulc")
    sulc_all = np.hstack([lh_sulc, rh_sulc])

    n_src_verts = 10242  # ico-5 source space vertices per hemisphere
    verts_all = []
    faces_all = []
    offset = 0
    hemi_offsets = {}
    nn_map = {}

    # Load surfaces, build nn_map, then centre each hemisphere symmetrically
    for hemi in ["lh", "rh"]:
        surf_path = fs_dir / "surf" / f"{hemi}.{surf}"
        verts_surf, faces_surf = read_surface(surf_path)
        if grade is not None:
            from mne.surface import _get_ico_surface

            faces_surf = _get_ico_surface(grade)["tris"]
            verts_surf = verts_surf[: faces_surf.max() + 1]

        # Nearest-neighbour map: index of closest source vertex for every
        # full-surface vertex (computed before translation, same coord frame)
        _, nn = cKDTree(verts_surf[:n_src_verts]).query(verts_surf)
        nn_map[hemi] = nn  # shape (n_hemi_verts,), values in [0, n_src_verts)

        _centre_hemi(verts_surf, hemi, hemi_distance)
        hemi_offsets[hemi] = offset
        verts_all.append(verts_surf)

        faces_pv = (
            np.hstack([np.full((faces_surf.shape[0], 1), 3), faces_surf + offset])
            .astype(np.int64)
            .ravel()
        )
        faces_all.append(faces_pv)

        offset += verts_surf.shape[0]

    verts_all = np.vstack(verts_all)
    faces_all = np.hstack(faces_all)

    mesh = pv.PolyData(verts_all, faces_all)
    if grade is not None:
        n = hemi_offsets["rh"]
        sulc_all = np.hstack([lh_sulc[:n], rh_sulc[:n]])
    mesh["base"] = sulc_all

    verts_stc = {
        "lh": np.arange(n_src_verts),
        "rh": np.arange(n_src_verts),
    }
    scalars_full = np.zeros(mesh.n_points)
    mesh["activity"] = scalars_full

    return hemi_offsets, scalars_full, mesh, verts_stc, nn_map


def setup_plotter(mesh, clim=[0, 0.6], camera_position="yz", azimuth=45):
    """Initialize PyVista plotter, add mesh, and set camera."""
    import pyvista as pv

    plotter = pv.Plotter(window_size=(1800, 1200), lighting="three lights")
    plotter.set_background("black")

    # Add base mesh (sulcal depth)
    plotter.add_mesh(mesh, scalars="base", cmap="Greys", smooth_shading=True, show_scalar_bar=False)

    # Add activity overlay as semi-transparent layer
    plotter.add_mesh(
        mesh,
        scalars="activity",
        cmap="hot",
        opacity=0.6,
        clim=clim,
        smooth_shading=True,
        show_scalar_bar=False,
        interpolate_before_map=True,
    )
    plotter.add_scalar_bar(
        title="Activity",
        italic=True,
        vertical=True,
        position_x=0.85,
        position_y=0.1,
        height=0.8,
        color="white",
        title_font_size=16,
        label_font_size=14,
    )
    plotter.enable_eye_dome_lighting()

    plotter.camera_position = camera_position
    plotter.camera.azimuth = azimuth
    plotter.show(interactive_update=True, auto_close=False)

    return plotter
