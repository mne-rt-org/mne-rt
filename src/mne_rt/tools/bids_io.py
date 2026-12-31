"""Deprecated: moved to :mod:`mne_rt.io.bids` (until 1.6)."""

from mne_rt.tools._moved import shim as _shim

__getattr__, __dir__ = _shim(__name__, "mne_rt.io.bids")
