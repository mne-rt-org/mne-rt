"""Deprecated: :class:`~mne_rt.viz.SessionMonitor` is in :mod:`mne_rt.viz`, and this goes in 1.6."""

import importlib as _importlib
import sys as _sys
import types as _types
from warnings import warn as _warn

# What the old module had that users took: answered by __getattr__, warning,
# as is a star import of it.
_MOVED = ("SessionMonitor",)
__all__ = list(_MOVED)


def _new():
    return _importlib.import_module("mne_rt.viz.monitor")


def __getattr__(name: str):
    if name.startswith("__"):
        raise AttributeError(name)
    value = getattr(_new(), name)  # a missing name raises, unwarned
    _warn(
        f"mne_rt.monitor.{name} is deprecated and will be removed in 1.6: use "
        f"mne_rt.viz.monitor.{name}, as MNE keeps its viewers in mne.viz.",
        FutureWarning,
        stacklevel=2,
    )
    return value


def __dir__():
    return list(__all__)


class _Forwarding(_types.ModuleType):
    """Patches of the old module reach the new one, which is what runs."""

    def __setattr__(self, name, value):
        if name.startswith("__"):
            super().__setattr__(name, value)
        else:
            setattr(_new(), name, value)

    def __delattr__(self, name):
        if name.startswith("__"):
            super().__delattr__(name)
        else:
            delattr(_new(), name)


_sys.modules[__name__].__class__ = _Forwarding
