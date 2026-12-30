"""A neurofeedback modality as an object: what it needs, its preparation, its window.

:class:`Modality` is the contract the session loop runs: :meth:`~Modality.prepare`
once, before the session, with a :class:`SessionContext`; then one call per
analysis window, bounded in cost. The built-in modalities still live as
``_<name>`` / ``_<name>_prep`` methods on :class:`~mne_rt.modalities.ModalityMixin`
and reach the loop through :class:`_MixinModality`; they move to classes of their
own group by group, registered here by name.
"""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from typing import Any, Optional

# What a modality can declare it needs; checked once, before the session.
_NEEDS = {
    "baseline": "a baseline recording: call record_baseline() first",
    "marker_stream": "a marker stream: call connect_marker_stream() (or connect_marker_array()) first",
}


@dataclass(frozen=True)
class SessionContext:
    """What a modality is prepared with, before the session.

    Attributes
    ----------
    name : str
        The modality's name in this session, its instance label included
        (``"sensor_power@alpha"``).
    base : str
        The name without the label (``"sensor_power"``).
    params : dict
        Its parameters, defaults merged with the session's ``modality_params``.
    sfreq : float
        The sampling rate of the windows, in Hz.
    info : mne.Info
        The windows' channels, in the order of their rows: the recording's
        info without its bad channels, cut to ``picks``.
    n_times : int
        Samples per analysis window.
    picks : list | None
        The channels analysed, as ``record_main``'s ``picks``.
    stream : RTStream
        The session itself, for what the context does not carry yet.
    """

    name: str
    base: str
    params: dict
    sfreq: float
    info: Any
    n_times: int
    picks: Any
    stream: Any


class Modality:
    """A neurofeedback modality: what it needs, its preparation, its window.

    Subclasses set :attr:`name`, take their parameters (each with a default) in
    ``__init__``, compute what they can in :meth:`prepare`, and keep
    :meth:`__call__` to the bounded work of one window.
    """

    #: The name sessions select it by, as ``modality="..."``.
    name: str = ""
    #: What it needs before the session: keys of ``"baseline"``, ``"marker_stream"``.
    needs: tuple = ()

    def prepare(self, ctx: SessionContext) -> None:
        """Precompute, and refuse what cannot work, before the session."""

    def __call__(self, window):
        """One window's value: ``window`` is ``(n_channels, n_times)``."""
        raise NotImplementedError

    def timed(self, window) -> tuple:
        """``(value, seconds)``: the window's value and the time it took."""
        tic = time.perf_counter()
        value = self(window)
        return value, time.perf_counter() - tic

    def fork(self) -> "Modality":
        """A copy whose per-window state is its own, to run apart from the session.

        Shallow by default: override where :meth:`__call__` changes state in place.
        """
        import copy

        return copy.copy(self)


class _MixinModality(Modality):
    """A built-in modality still written as ``_<name>`` and ``_<name>_prep`` methods.

    Looked up on the stream when the session starts, as before, so a method set on
    the instance (a test's stand-in, a subclass's own modality) is the one run.
    """

    def __init__(self, stream, base: str) -> None:
        fn = getattr(stream, f"_{base}", None)
        if not callable(fn):
            raise NotImplementedError(f"Modality '{base}' is not implemented.")
        self.name = base
        self._stream = stream
        self._fn = fn
        self._prep = getattr(stream, f"_{base}_prep", None)
        self._kwargs: dict = {}

    def prepare(self, ctx: SessionContext) -> None:
        # The prep methods read their parameters from `stream.params`.
        self._stream.params = ctx.params
        try:
            self._kwargs = self._prep() if callable(self._prep) else {}
        finally:
            self._stream.params = None

    def __call__(self, window):
        return self._fn(window, **self._kwargs)[0]

    def timed(self, window) -> tuple:
        # The methods are @timed: their own measure, as the loop always used.
        return self._fn(window, **self._kwargs)

    def fork(self) -> "_MixinModality":
        # A prep's state cells (lists) are copied: the session keeps its own.
        twin = super().fork()
        twin._kwargs = {k: list(v) if isinstance(v, list) else v for k, v in self._kwargs.items()}
        return twin


# Modalities written as classes, by name. Built-ins join as they move out of the mixin.
_REGISTRY: dict[str, type] = {}


def _defaults_of(cls: type) -> dict:
    """The parameters ``cls`` takes and their defaults, from its signature."""
    out = {}
    for p in list(inspect.signature(cls.__init__).parameters.values())[1:]:
        if p.kind in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
            continue
        if p.default is p.empty:
            raise TypeError(
                f"{cls.__name__}'s parameter {p.name!r} has no default: a modality "
                "must run with its defaults, and be changed through modality_params."
            )
        out[p.name] = p.default
    return out


def register_modality(cls: type) -> type:
    """Make ``cls`` selectable as ``modality=cls.name``. Usable as a decorator."""
    from mne_rt._defaults import MODALITY_DEFAULTS

    if not (isinstance(cls, type) and issubclass(cls, Modality)):
        raise TypeError(f"A modality must subclass Modality, got {cls!r}.")
    name = cls.name
    if not name or not name.replace("_", "").isalnum() or name.startswith("_"):
        raise ValueError(f"{cls.__name__}.name must be a plain name, got {name!r}.")
    if name in MODALITY_DEFAULTS or name in _REGISTRY and _REGISTRY[name] is not cls:
        raise ValueError(f"A modality named {name!r} exists already.")
    unknown = sorted(set(cls.needs) - set(_NEEDS))
    if unknown:
        raise ValueError(f"{cls.__name__}.needs has {unknown}; known: {sorted(_NEEDS)}.")
    _defaults_of(cls)  # refused here, not when a session starts
    _REGISTRY[name] = cls
    return cls


def registered_defaults() -> dict:
    """Each registered modality's parameters and defaults, by name."""
    return {name: _defaults_of(cls) for name, cls in _REGISTRY.items()}


def make_modality(stream, base: str, params: dict) -> Modality:
    """The modality ``base`` names: a registered class, else the mixin's methods."""
    cls = _REGISTRY.get(base)
    if cls is not None:
        return cls(**params)
    return _MixinModality(stream, base)


def check_needs(modality: Modality, ctx: SessionContext) -> None:
    """Refuse, before the session, a modality whose needs the session lacks."""
    stream = ctx.stream
    have = {
        "baseline": getattr(stream, "raw_baseline", None) is not None,
        "marker_stream": getattr(stream, "marker_stream", None) is not None,
    }
    missing = [need for need in modality.needs if not have.get(need, False)]
    if missing:
        raise RuntimeError(
            f"Modality {ctx.name!r} needs " + "; and ".join(_NEEDS[m] for m in missing) + "."
        )


def prepared(stream, specs, params_by_name: dict, *, picks: Optional[Any] = None) -> list:
    """The session's modalities, each checked and prepared, in the order of ``specs``."""
    # The window's rows: bads are left out of the acquired data, and picks cut it.
    acquired = getattr(stream, "_acquired_info", None)
    info = acquired() if callable(acquired) else stream.rec_info
    n_times = int(getattr(stream, "window_size_s", 0) or 0)
    out = []
    for s in specs:
        modality = make_modality(stream, s.base, params_by_name[s.name])
        ctx = SessionContext(
            name=s.name,
            base=s.base,
            params=params_by_name[s.name],
            sfreq=float(info["sfreq"]),
            info=info,
            n_times=n_times,
            picks=picks,
            stream=stream,
        )
        check_needs(modality, ctx)
        modality.prepare(ctx)
        out.append(modality)
    return out
