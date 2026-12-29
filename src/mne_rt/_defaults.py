"""Each modality's default parameters.

:func:`~mne_rt.tools.get_params` starts from these and applies
``modality_params`` on top; the modalities page renders them as tables. A new
modality gets an entry here, keyed by the name of its ``_<name>`` method.
Frequency ranges are ``[low, high]`` in Hz.
"""

from __future__ import annotations

MODALITY_DEFAULTS: dict[str, dict] = {
    # Sensor-space power
    "sensor_power": {
        "frange": [8, 13],
        "method": "welch",  # "welch" | "fft" | "multitaper"
        "relative": False,  # True: power / total power
    },
    "band_ratio": {
        "frange_1": [8, 13],  # numerator band
        "frange_2": [4, 8],  # denominator band
        "method": "welch",
    },
    "erd_ers": {
        "frange": [8, 13],
        "method": "welch",
    },
    "laterality": {
        "frange": [8, 13],
        "method": "welch",
    },
    "laterality_erd_ers": {
        "frange": [8, 13],
        "method": "welch",
    },
    "hjorth": {
        "frange": [8, 13],  # band-pass before the computation
        "measure": "complexity",  # "complexity" | "mobility"
    },
    "spectral_centroid": {
        "frange": [8, 13],
    },
    "argmax_freq": {
        "frange": [8, 13],
        "method": "welch",  # "welch" | "multitaper"
    },
    "individual_peak_power": {
        "frange": [8, 13],  # search window for the peak
        "method": "welch",
    },
    "peak_alpha_freq": {
        "frange": [7, 13],
        "method": "welch",  # "welch" | "fft"
        "smoothing": 0.85,  # EMA coefficient: 0 instantaneous, 0.99 very slow
    },
    "scp": {
        "highpass": 0.0,  # 0.0: DC-coupled
        "lowpass": 1.0,
        "reference": "mean",  # "mean" | "median"
        "baseline": None,  # None: the level; "trial": its shift since the latest marker
    },
    "entropy": {
        "frange": [8, 13],
        "method": "Spectral",  # "AppEn" | "SampEn" | "Spectral" | "SVD"
        "psd_method": "welch",  # with method="Spectral"
    },
    "instantaneous_phase": {
        "frange": [8, 13],
        "channel_indices": None,  # None: the mean of all channels
    },
    # Sensor-space microstates
    "microstates": {
        # (n_states, n_channels) or (n_channels, n_states), or a fitted
        # pycrostates ModKMeans
        "templates": None,
        "template_ch_names": None,  # not needed for a ModKMeans
        "state_names": None,  # taken from a ModKMeans if given
        "target_state": 0,  # index or name of the state fed back
        "metric": "timecov",  # "timecov" | "meandurs" | "occurrences" | "gev" | "mean_corr"
        "frange": [2, 20],  # the band the templates were fitted on; None: demean only
        # True drops each window's first and last segment, as pycrostates does;
        # a 1 s window that is one segment would then be rejected entirely.
        "reject_edges": False,
    },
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
