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
    # Sensor-space connectivity
    "sensor_connectivity": {
        "frange": [8, 13],
        "channels": [["C3", "C4"], ["F3", "F4"]],
        # "corr" | "coh" | "imcoh" | "mic" | "mim" | "plv" | "ciplv" | "pli"
        # | "wpli" | "gc" | "gc_tr"
        "method": "coh",
        "mode": "cwt_morlet",  # "multitaper" | "cwt_morlet"
        # A wavelet spans n_cycles / freq seconds and must fit in the window:
        # 5 cycles at 4 Hz need 1.25 s. "auto" scales with the window.
        "n_cycles": 5,
    },
    "connectivity_ratio": {
        "frange": [8, 13],
        "channels_num": ["C3", "C4"],
        "channels_den": ["F3", "F4"],
        "method": "coh",
        "mode": "cwt_morlet",
        "n_cycles": 5,
    },
    "cfc_sensor": {
        "frange_1": [8, 13],  # phase band
        "frange_2": [30, 45],  # amplitude band
        "method": "tort",
    },
    # Sensor-space graph
    "sensor_graph": {
        "frange": [8, 13],
        "channels": [["C3", "C4"], ["F3", "F4"]],
        "dist_type": "sqeuclidean",  # scipy.spatial.distance metric
        "alpha": 1,  # log-degree barrier
        "beta": 1,  # degree-density regularisation
    },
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
