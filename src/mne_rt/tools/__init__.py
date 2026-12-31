from ._moved import IO as _IO
from ._moved import OLD_MODULES as _OLD_MODULES
from ._moved import PREPROCESSING as _PREPROCESSING
from .simulation import simulate_nf_session, simulate_raw
from .tools import *
from .tools import _compute_inv_operator

# Without an __all__, a star import took every public name here, the moved
# classes and their modules included: they stay in it, through __getattr__.
__all__ = [n for n in globals() if not n.startswith("_")]
__all__ += [*_PREPROCESSING, *_IO, *_OLD_MODULES]


def __getattr__(name: str):
    # The artifact correctors moved to mne_rt.preprocessing, save_as_bids to
    # mne_rt.io (until 1.6).
    from ._moved import moved

    if name in _PREPROCESSING:
        return moved(__name__, "mne_rt.preprocessing", name)
    if name in _IO:
        return moved(__name__, "mne_rt.io", name)
    if name in _OLD_MODULES:
        # The old module, imported on first use as it once was here: its
        # names warn when asked for.
        import importlib

        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
