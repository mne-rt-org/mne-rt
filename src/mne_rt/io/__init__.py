"""Writing a session's recording and values to files, as MNE's :mod:`mne.io`."""

from .bids import save_as_bids

__all__ = ["save_as_bids"]
