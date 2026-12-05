"""The brain display's vertices, without pyvista or Qt.

The acquisition loop maps source values onto them for the display, and must
import without the display's dependencies.
"""

from __future__ import annotations

import numpy as np

#: Vertices per hemisphere of the ico-5 cortex the display draws.
N_ICO5 = 10242


def to_display(values: np.ndarray, vertices: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """One value per source, as ``(lh, rh)`` arrays over the display's vertices.

    ``vertices`` are the source estimate's vertex numbers per hemisphere; a
    display vertex without a source is NaN, drawn without activity.
    """
    n_lh = len(vertices[0])
    out = []
    for vertno, part in zip(vertices, (values[:n_lh], values[n_lh:])):
        full = np.full(N_ICO5, np.nan)
        full[vertno] = part
        out.append(full)
    return out[0], out[1]


def source_kernel(
    inverse_operator,
    ch_names: list[str],
    *,
    lambda2: float = 1.0 / 9.0,
    method: str = "dSPM",
    subjects_dir=None,
) -> tuple[np.ndarray, bool]:
    """An inverse operator as one matrix, from channels to the display's vertices.

    ``kernel @ evoked`` is what :func:`mne.minimum_norm.apply_inverse` gives
    for an average of one epoch, with ``pick_ori="normal"``, morphed to
    fsaverage's ico-5 vertices when the inverse is on another subject or
    source space. The inverse is linear, so applying it once to an identity
    "evoked" (one sample per channel, the projections included) gives it.

    Parameters
    ----------
    inverse_operator : mne.minimum_norm.InverseOperator
        On a surface source space.
    ch_names : list of str
        The channels the data will have, in their order: the kernel's
        columns. Those the inverse does not use get zeros.
    lambda2, method
        As for :func:`~mne.minimum_norm.apply_inverse`.
    subjects_dir : path-like | None
        Where the inverse's subject and ``fsaverage`` are, to morph from one
        to the other; MNE's default when ``None``.

    Returns
    -------
    kernel : ndarray, shape (2 * N_ICO5, len(ch_names))
        ``lh`` then ``rh``; NaN rows for vertices without a source.
    noise_normalized : bool
        ``True`` for dSPM and sLORETA, whose values for an average of ``n``
        epochs are ``sqrt(n)`` times those of one: MNE scales the noise
        covariance by ``1 / nave``.
    """
    import mne
    from mne.io.constants import FIFF
    from mne.minimum_norm import apply_inverse

    from mne_rt.source import _with_average_reference

    if inverse_operator["src"].kind != "surface":
        raise ValueError(
            "The brain view draws the cortex: it needs an inverse on a surface "
            f"source space, not a {inverse_operator['src'].kind} one."
        )
    used = list(inverse_operator["noise_cov"]["names"])
    used = [c for c in inverse_operator["info"]["ch_names"] if c in used]
    used = [c for c in used if c not in inverse_operator["info"]["bads"]]
    missing = [c for c in used if c not in ch_names]
    if missing:
        raise ValueError(
            f"The inverse uses {len(missing)} channel(s) the data does not have: "
            f"{missing[:5]}{' …' if len(missing) > 5 else ''}."
        )
    # The inverse applies its own projectors; the identity "evoked" needs only
    # its channels, and the average reference that apply_inverse insists on.
    inv_info = inverse_operator["info"]
    types = [mne.channel_type(inv_info, inv_info["ch_names"].index(c)) for c in used]
    info = _with_average_reference(mne.create_info(used, 1.0, types))
    eye = mne.EvokedArray(np.eye(len(used)), info, tmin=0.0, nave=1, verbose=False)
    fixed = inverse_operator["source_ori"] == FIFF.FIFFV_MNE_FIXED_ORI
    stc = apply_inverse(
        eye, inverse_operator, lambda2, method, pick_ori=None if fixed else "normal", verbose=False
    )
    rows, vertices = stc.data, stc.vertices
    subject = inverse_operator["src"][0].get("subject_his_id")
    if not subject:  # where its vertices are is then unknown: not drawn anywhere
        raise ValueError(
            "The inverse's source space does not name its subject (subject_his_id): "
            "its sources cannot be placed on fsaverage."
        )
    if subject != "fsaverage" or max(v.max() for v in vertices) >= N_ICO5:
        morph = mne.compute_source_morph(
            stc,
            subject_from=subject,
            subject_to="fsaverage",
            spacing=5,
            subjects_dir=subjects_dir,
            verbose=False,
        )
        rows, vertices = morph.morph_mat @ rows, morph.vertices_to

    kernel = np.full((2 * N_ICO5, len(ch_names)), np.nan)
    cols = [ch_names.index(c) for c in used]
    targets = np.concatenate([vertices[0], N_ICO5 + vertices[1]])
    kernel[targets] = 0.0
    kernel[np.ix_(targets, cols)] = rows
    return kernel, method in ("dSPM", "sLORETA")
