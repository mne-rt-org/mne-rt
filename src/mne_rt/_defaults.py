"""Each modality's default parameters.

The modalities still written as ``_<name>`` methods of ``ModalityMixin``,
keyed by that name. A modality written as a class takes its defaults from its
constructor's signature instead (see ``mne_rt._modality.modality_defaults``).
:func:`~mne_rt.tools.get_params` starts from these and applies
``modality_params`` on top; the modalities page renders them as tables.
Frequency ranges are ``[low, high]`` in Hz.
"""

from __future__ import annotations

MODALITY_DEFAULTS: dict[str, dict] = {
    # Source space. ROIs may be aliases ("Broca"), atlas labels
    # ("superiortemporal-lh") or {name: [labels]}; mne_rt.list_rois lists them.
    # atlas=None takes the session's source_atlas.
    "source_power": {
        "frange": [8, 13],
        "rois": ["pericalcarine-lh"],
        "atlas": None,
        "method": "dSPM",  # "dSPM" | "MNE" | "sLORETA" | "eLORETA" | "LCMV"
        "mri_resolution": True,
    },
    "source_connectivity": {
        "frange": [8, 13],
        "rois": ["transversetemporal-lh", "transversetemporal-rh"],
        "pairs": [["transversetemporal-lh", "transversetemporal-rh"]],
        "atlas": None,
        "method": "coh",
        "inverse_method": "dSPM",  # "LCMV" for a volume source space
        "mode": "cwt_morlet",
        "n_cycles": 5,
        "n_freqs": 6,  # points across frange for the wavelets
        "signed": False,  # True keeps which ROI leads
        "mri_resolution": True,
    },
    "source_graph": {
        "frange": [8, 13],
        "rois": [
            "transversetemporal-lh",
            "transversetemporal-rh",
            "superiortemporal-lh",
            "superiortemporal-rh",
        ],
        "pair": ["transversetemporal-lh", "transversetemporal-rh"],
        "atlas": None,
        "inverse_method": "dSPM",
        "dist_type": "sqeuclidean",
        "alpha": 1,
        "beta": 1,
        "mri_resolution": True,
    },
    # Decoding: the probability of decoder.classes_[class_index]
    "decode": {
        "class_index": 1,
    },
}
