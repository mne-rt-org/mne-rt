"""Deprecated: everything ``mne_rt.tools`` had is elsewhere, and it goes in 1.6.

Artifact correction is in :mod:`mne_rt.preprocessing`, ``save_as_bids`` in
:mod:`mne_rt.io`, the simulations in :mod:`mne_rt.simulation`; its helpers are
internal. Each name still answers here, with a FutureWarning.
"""

from ._moved import IO as _IO
from ._moved import OLD_MODULES as _OLD_MODULES
from ._moved import PREPROCESSING as _PREPROCESSING
from ._moved import TOOLS as _TOOLS
from ._moved import TOOLS_MODULES as _TOOLS_MODULES
from .simulation import simulate_nf_session, simulate_raw


def _all() -> list:
    # Without an __all__, a star import took every public name here: they stay
    # in it, and come through __getattr__, warning. Answered by __getattr__, as
    # pyunlocbox's ``functions`` is in it only where it can be imported.
    from ._moved import importable

    return [
        *_TOOLS,
        *importable(_TOOLS_MODULES),
        *_PREPROCESSING,
        *_IO,
        *_OLD_MODULES,
        "simulate_nf_session",
        "simulate_raw",
        "simulation",
    ]


def __dir__():
    return sorted({*globals(), *_all()})


def __getattr__(name: str):
    from ._moved import moved

    if name == "__all__":
        return _all()
    if name in _PREPROCESSING:
        return moved(__name__, "mne_rt.preprocessing", name)
    if name in _IO:
        return moved(__name__, "mne_rt.io", name)
    if name in _TOOLS:
        return moved(__name__, _TOOLS[name], name)
    if name in _TOOLS_MODULES:
        return moved(__name__, _TOOLS_MODULES[name], name, module=True)
    if name in _OLD_MODULES:
        # The old module, imported on first use as it once was here: its
        # names warn when asked for.
        import importlib

        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
