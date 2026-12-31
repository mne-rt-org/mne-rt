"""What ``mne_rt.tools`` still answers for names that moved, until 1.6."""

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

# The old modules of mne_rt.tools, each now a shim of its new module.
OLD_MODULES = {
    **{m: f"mne_rt.preprocessing.{m}" for m in PREPROCESSING.values()},
    "bids_io": "mne_rt.io.bids",
}

# What MNE keeps where, said in each warning.
_WHY = {
    "mne_rt.preprocessing": "artifact correction in mne.preprocessing",
    "mne_rt.io": "file I/O in mne.io",
}


def moved(old: str, new: str, name: str):
    """``name`` from module ``new``, with a FutureWarning naming ``old``'s replacement."""
    value = getattr(importlib.import_module(new), name)  # a missing name raises, unwarned
    warn(
        f"{old}.{name} is deprecated and will be removed in 1.6: use {new}.{name}, as MNE "
        f"keeps {_WHY['.'.join(new.split('.')[:2])]}.",
        FutureWarning,
        stacklevel=3,
    )
    return value


def _public(module) -> list:
    return list(getattr(module, "__all__", [n for n in vars(module) if not n.startswith("_")]))


def shim(old: str, new: str):
    """``__getattr__`` and ``__dir__`` for a module whose names all moved to ``new``.

    ``__all__`` is ``new``'s public names, so a star import takes each of them
    through ``__getattr__``, and warns.
    """

    def __getattr__(name: str):
        if name == "__all__":
            return _public(importlib.import_module(new))
        if name.startswith("__"):
            raise AttributeError(name)
        return moved(old, new, name)

    def __dir__():
        return _public(importlib.import_module(new))

    return __getattr__, __dir__
