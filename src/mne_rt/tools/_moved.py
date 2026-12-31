"""What ``mne_rt.tools`` still answers for names that went elsewhere, until 1.6."""

from __future__ import annotations

import importlib
from warnings import warn

# The classes that moved to mne_rt.preprocessing, by the module they are in.
PREPROCESSING = {
    "AdaptiveMultibandGEDAIDenoiser": "adaptive_gedai",
    "ASRDenoiser": "asr",
    "BadChannelDetector": "bad_channel_detector",
    "GEDAIDenoiser": "gedai",
    "AdaptiveLMSFilter": "lms",
    "RTMaxwellFilter": "maxwell",
    "ORICA": "orica",
    "RiemannianPotatoDetector": "riemannian_potato",
}

# The functions that moved to mne_rt.io, by the module they are in there.
IO = {"save_as_bids": "bids"}

# Every name mne_rt.tools.tools had, and so mne_rt.tools through its star
# import, and the module it is in now: MNE-RT's own are internal, the others
# were another package's all along.
TOOLS = {
    "butter": "scipy.signal",
    "butter_bandpass": "mne_rt._spectral",
    "compute_bandpower": "mne_rt._spectral",
    "compute_fft": "mne_rt._spectral",
    "compute_instantaneous_phase": "mne_rt._spectral",
    "compute_raw_covariance": "mne",
    "Coregistration": "mne.coreg",
    "create_3d_figure": "mne.viz",
    "create_blink_template": "mne_rt.preprocessing._blinks",
    "deepcopy": "copy",
    "estimate_aperiodic_component": "mne_rt._spectral",
    "fetch_fsaverage": "mne.datasets",
    "get_brain_class": "mne.viz",
    "get_canonical_freqs": "mne_rt._spectral",
    "get_params": "mne_rt._params",
    "get_window": "scipy.signal",
    "ICA": "mne.preprocessing",
    "label_components": "mne_icalabel",
    "learn_graph": "mne_rt._graph",
    "log_degree_barrier": "mne_rt._graph",
    "logger": "mne_rt._logging",
    "make_bem_model": "mne",
    "make_bem_solution": "mne",
    "make_forward_solution": "mne",
    "make_inverse_operator": "mne.minimum_norm",
    "Path": "pathlib",
    "pdist": "scipy.spatial.distance",
    "periodogram": "scipy.signal",
    "plot_glass_brain": "mne_rt._surface",
    "psd_array_multitaper": "mne.time_frequency",
    "read_labels_from_annot": "mne",
    "read_morph_data": "nibabel.freesurfer",
    "read_surface": "mne.surface",
    "remove_blinks_lms": "mne_rt.preprocessing._blinks",
    "resolve_connectivity_method": "mne_rt._spectral",
    "resolve_n_cycles": "mne_rt._spectral",
    "set_3d_backend": "mne.viz",
    "setup_plotter": "mne_rt._surface",
    "setup_source_space": "mne",
    "setup_surface": "mne_rt._surface",
    "setup_volume_source_space": "mne",
    "split_modality": "mne_rt._naming",
    "squareform": "scipy.spatial.distance",
    "timed": "mne_rt._timing",
    "warn": "warnings",
    "weight_to_degree_map": "mne_rt._graph",
    "welch": "scipy.signal",
    "wraps": "functools",
}

# The modules it had under a name, as ``np`` for numpy.
TOOLS_MODULES = {
    "functions": "pyunlocbox.functions",
    "functools": "functools",
    "importlib": "importlib",
    "mne": "mne",
    "np": "numpy",
    "op": "os.path",
    "plt": "matplotlib.pyplot",
    "sparse": "scipy.sparse",
    "time": "time",
}

# The old modules of mne_rt.tools, each now a shim: of its new module, or of
# TOOLS for tools.tools.
OLD_MODULES = {
    **{m: f"mne_rt.preprocessing.{m}" for m in PREPROCESSING.values()},
    "bids_io": "mne_rt.io.bids",
    "microstates": "mne_rt._microstates",
    "tools": TOOLS,
}

# What MNE keeps where, said in the warning for a public new home.
_WHY = {
    "mne_rt.preprocessing": "artifact correction in mne.preprocessing",
    "mne_rt.io": "file I/O in mne.io",
}

_HINTS = {"compute_bandpower": " For band power offline, use mne.time_frequency.psd_array_welch."}


def _private(module: str) -> bool:
    return any(part.startswith("_") for part in module.split("."))


def moved(old: str, new: str, name: str, *, module: bool = False):
    """``name`` from ``new`` (or the module ``new`` itself), with a FutureWarning."""
    if module and name not in importable({name: new}):
        # pyunlocbox failing to import (by any error) leaves it unbound, as before.
        raise AttributeError(name)
    value = importlib.import_module(new) if module else getattr(importlib.import_module(new), name)
    head = f"{old}.{name} is deprecated and will be removed in 1.6"
    package = ".".join(new.split(".")[:2])
    if new.startswith("mne_rt") and _private(new):  # before _WHY: never a private path
        text = f"{head}: it is internal to MNE-RT now.{_HINTS.get(name, '')}"
    elif package in _WHY:
        text = f"{head}: use {new}.{name}, as MNE keeps {_WHY[package]}."
    elif module:
        text = f"{head}: import {new} instead."
    else:
        text = f"{head}: import it from {new} instead."
    warn(text, FutureWarning, stacklevel=3)
    return value


def importable(modules: dict) -> list:
    """The names in ``modules`` a star import can take: pyunlocbox's ``functions``
    only where mne_rt._graph could import it, as before, when it was bound
    only then."""
    from mne_rt._graph import _pyunlocbox_available

    return [n for n in modules if n != "functions" or _pyunlocbox_available]


def _public(module) -> list:
    return list(getattr(module, "__all__", [n for n in vars(module) if not n.startswith("_")]))


def shim(old: str, new, modules: dict | None = None):
    """``__getattr__`` and ``__dir__`` for an old module whose names went elsewhere.

    ``new`` is the module they all went to, or a mapping of each name to its
    module; ``modules`` maps the names that were modules themselves. ``__all__``
    is those names, so a star import takes each of them through
    ``__getattr__``, and warns.
    """
    modules = modules or {}

    def _names():
        names = list(new) if isinstance(new, dict) else _public(importlib.import_module(new))
        return names + importable(modules)

    def __getattr__(name: str):
        if name == "__all__":
            return _names()
        if name.startswith("__"):
            raise AttributeError(name)
        if name in modules:
            return moved(old, modules[name], name, module=True)
        if isinstance(new, dict):
            if name not in new:
                raise AttributeError(f"module {old!r} has no attribute {name!r}")
            return moved(old, new[name], name)
        return moved(old, new, name)

    def __dir__():
        return _names()

    return __getattr__, __dir__
