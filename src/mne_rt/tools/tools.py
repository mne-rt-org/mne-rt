"""Deprecated: its helpers are internal now, and it goes in 1.6."""

from mne_rt.tools._moved import TOOLS as _TOOLS
from mne_rt.tools._moved import TOOLS_MODULES as _TOOLS_MODULES
from mne_rt.tools._moved import shim as _shim

__getattr__, __dir__ = _shim(__name__, _TOOLS, _TOOLS_MODULES)
