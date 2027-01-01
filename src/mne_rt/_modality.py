"""A neurofeedback modality as an object: what it needs, its preparation, its window.

:class:`Modality` is the contract the session loop runs: :meth:`~Modality.prepare`
once, before the session, with a :class:`SessionContext`; then one call per
analysis window, bounded in cost. The built-in modalities are classes in
:mod:`mne_rt.modalities`, registered here by name. A ``_<name>`` method on the
stream still runs through :class:`_MixinModality`, deprecated until 1.6.
"""

from __future__ import annotations

import inspect
import time
from dataclasses import dataclass
from typing import Any, Optional
from warnings import warn

from mne_rt._logging import logger, verbose

# What a modality can declare it needs; checked once, before the session.
_NEEDS = {
    "baseline": "a baseline recording: call record_baseline() first",
    "marker_stream": "a marker stream: call connect_marker_stream() (or connect_marker_array()) first",
}


@dataclass(frozen=True)
class SessionContext:
    """What a modality is prepared with, before the session.

    The session makes one for each of its modalities, once, after checking the
    modality's :attr:`Modality.needs` and before calling
    :meth:`Modality.prepare` with it; each block of
    :meth:`~mne_rt.RTStream.run_blocks` makes its own. Its attributes cannot be
    set, and it is not made by hand.

    .. versionadded:: 1.4.0

    Attributes
    ----------
    name : str
        The modality's name in this session, its instance label included
        (``"sensor_power@alpha"``). Two instances of one modality in a session
        each get their own context, told apart by it; it is also the name the
        values are plotted, sent and saved under.
    base : str
        The name without the label (``"sensor_power"``): the registered modality
        it runs.
    params : dict
        The parameters this run uses. For a name, the class's defaults updated
        with the session's ``modality_params`` for it; for an instance given to
        ``record_main``, its constructor's parameters as the instance holds them,
        in attributes of the same names. It is the session's own record, which
        its report and viewers read: read it, and keep any value worked out
        from it on the modality instead of in it.
    sfreq : float
        The sampling rate of the windows, in Hz.
    info : mne.Info
        The windows' channels, in the order of their rows: the recording's info
        without its bad channels, cut to ``picks``. Its channel names, types and
        (with a montage) positions are those of the rows a window holds, so
        index rows by ``info["ch_names"].index(name)`` and refuse, here, a
        channel the modality needs that is not there. Read the baseline's
        matching rows as ``stream.raw_baseline.get_data(picks=info["ch_names"])``.
    n_times : int
        Samples per analysis window, ``ceil(winsize * sfreq)``; every window has
        this many columns. Refuse a filter, spectrum or band too long for it in
        :meth:`Modality.prepare`, before the session, rather than compute it on
        too few samples.
    picks : list | None
        The channels analysed, as ``record_main``'s ``picks``; ``None`` is every
        good channel. ``info`` is already cut to them.
    stream : RTStream
        The session itself, for what the context does not carry: its baseline,
        ``stream.raw_baseline`` (:class:`mne.io.Raw`, every good channel, there
        when ``needs`` has ``"baseline"``), its ``data_type`` (``"eeg"`` or
        ``"meg"``) and its head model. Read it in :meth:`Modality.prepare`
        only: windows are computed on worker threads while the stream records.

    See Also
    --------
    Modality.prepare

    Examples
    --------
    A modality fitted on the baseline, on its own channels::

        needs = ("baseline",)  # else raw_baseline may be None

        def prepare(self, ctx):
            names = ctx.info["ch_names"]
            if "Cz" not in names:
                raise ValueError(f"{ctx.name} needs Cz, which is bad or not picked.")
            self._row = names.index("Cz")
            baseline = ctx.stream.raw_baseline.get_data(picks=["Cz"])[0]
            self._mean, self._std = baseline.mean(), baseline.std()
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
    """A neurofeedback feature of your own, run by :meth:`RTStream.record_main`.

    Subclass it, set :attr:`name`, take the parameters in ``__init__`` (each
    with a default), and implement :meth:`__call__`. Give an instance to
    ``record_main(modality=...)``, alone or in a list with built-in names; its
    values are smoothed, z-scored, judged by a protocol, sent, shown and saved
    under its name, as a built-in's are.

    The session calls :meth:`prepare` once, before its first window, and then
    :meth:`__call__` on each window, on a worker thread. Whatever can be
    computed ahead (filters, channel indices, a projection) belongs in
    :meth:`prepare`, so that each window's cost stays bounded; and a setup that
    cannot work is refused there, before the session, not at its first window.

    .. versionadded:: 1.4.0

    Attributes
    ----------
    name : str
        The name the session lists it under: its plot trace, protocol key,
        output address and saved column. A plain name (letters, digits,
        underscores), optionally with an instance label (``"my_feature@left"``),
        neither a built-in modality's nor one the saved files use (``snr_db``,
        ``reward_*``, ``rewarded_*``, ``threshold_*``).
    needs : tuple of str
        What the session must have before it starts: ``"baseline"`` (a
        baseline recording) and ``"marker_stream"``. Checked before
        :meth:`prepare`, with an error saying what to call first.

    See Also
    --------
    register_modality

    Examples
    --------
    The window's line length on chosen channels::

        import numpy as np
        from mne_rt import Modality

        class LineLength(Modality):
            name = "line_length"

            def __init__(self, channels=("Cz",)):
                self.channels = channels

            def prepare(self, ctx):
                names = ctx.info["ch_names"]
                missing = [ch for ch in self.channels if ch not in names]
                if missing:
                    raise ValueError(f"No channels {missing} in the session.")
                self._rows = [names.index(ch) for ch in self.channels]

            def __call__(self, window):
                return float(np.abs(np.diff(window[self._rows])).sum(-1).mean())

        nf.record_main(duration=60, modality=LineLength(channels=["C3", "C4"]))
    """

    name: str = ""
    needs: tuple = ()
    # Your code's failure on one window is that window's nan; a built-in's ends the run.
    _lenient = True
    # What the session reads from a modality, rather than from its name. Private
    # for now, and prefixed so a subclass's own attributes do not collide: NFPlot's
    # y-range for a value, whether each trial is reported as its shift since the
    # trial's marker, and whether the value is an EdgeValues the connectivity
    # viewer can draw.
    _nf_scale = 1.0
    _nf_per_trial = False
    _nf_trial_markers = None
    _nf_edge_values = False

    def _nf_for_session(self, ctx: SessionContext) -> None:
        # Sets the traits that depend on the session, and refuses what cannot run:
        # called by the session before prepare, so a subclass's prepare cannot skip it.
        pass

    def prepare(self, ctx: SessionContext) -> None:
        """Precompute, and refuse what cannot work, before the session.

        Each session runs on its own copy (:meth:`fork`) of the instance given,
        prepared afresh: set here whatever state :meth:`__call__` keeps.

        Parameters
        ----------
        ctx : SessionContext
            The session's sampling rate, window length and channels. Index
            windows' rows by ``ctx.info["ch_names"]``: bad channels are not in
            them, and ``picks`` cuts them.
        """

    def __call__(self, window):
        """Compute one window's value.

        Parameters
        ----------
        window : ndarray, shape (n_channels, n_times)
            The window, filtered and corrected as the session's settings say,
            its rows as ``ctx.info["ch_names"]``. Read-only: the session's
            other modalities read the same array at the same time.

        Returns
        -------
        value : float
            The feature. A window where it raises is recorded as ``nan``,
            and logged, and the session goes on.
        """
        raise NotImplementedError

    def timed(self, window) -> tuple:
        """Compute one window's value, and time it.

        Parameters
        ----------
        window : ndarray, shape (n_channels, n_times)
            As :meth:`__call__` takes it.

        Returns
        -------
        value : float
            :meth:`__call__`'s value, or ``nan`` where it raised (logged). The
            error of a built-in modality, or of a subclass of one, is raised
            instead, and ends the session.
        seconds : float
            The time it took, saved as the modality's delay.
        """
        view = window.view()
        view.flags.writeable = False  # the other modalities read the same array
        tic = time.perf_counter()
        if not self._lenient:
            return self(view), time.perf_counter() - tic
        try:
            value = float(self(view))
        except Exception:
            # One window it cannot compute does not end the participant's session.
            if not getattr(self, "_failed", False):
                self._failed = True
                logger.warning(
                    "Modality %r failed on a window, recorded as nan; later failures are "
                    "logged at debug level.",
                    self.name,
                    exc_info=True,
                )
            else:
                logger.debug("Modality %r failed on a window.", self.name, exc_info=True)
            value = float("nan")
        return value, time.perf_counter() - tic

    def fork(self) -> "Modality":
        """Return a copy to run apart from the session.

        Each session runs on a copy of the instance given, and after the
        session its feature is computed on the baseline's windows on another,
        so that no run starts from another's state. The copy is shallow:
        override this where a mutable attribute set in ``__init__`` changes
        in place.

        Returns
        -------
        modality : Modality
            The copy.
        """
        import copy

        return copy.copy(self)


class _MixinModality(Modality):
    """A modality written as ``_<name>`` and ``_<name>_prep`` methods of the stream.

    Deprecated, removed in 1.6: a method set on the instance in a built-in's place,
    or a subclass's own modality, still runs, as it did before the modalities were
    classes.
    """

    # A stand-in for a built-in is shown, and refused, as the built-in would be with
    # its parameters: the class is made from them, and asked (its prepare is not run).
    @property
    def _nf_scale(self):
        return getattr(self._builtin, "_nf_scale", 1.0)

    @property
    def _nf_edge_values(self):
        return getattr(self._builtin, "_nf_edge_values", False)

    @property
    def _nf_per_trial(self):
        return getattr(self._builtin, "_nf_per_trial", False)

    @property
    def _nf_trial_markers(self):
        return getattr(self._builtin, "trial_markers", None)

    def _nf_for_session(self, ctx: SessionContext) -> None:
        cls = _REGISTRY.get(self.name)
        self._builtin = None if cls is None else cls(**ctx.params)
        if self._builtin is not None:
            self._builtin._nf_for_session(ctx)

    def __init__(self, stream, base: str) -> None:
        fn = getattr(stream, f"_{base}", None)
        if not callable(fn):
            raise NotImplementedError(f"Modality '{base}' is not implemented.")
        self.name = base
        self._stream = stream
        self._builtin = None
        self._fn = fn
        self._prep = getattr(stream, f"_{base}_prep", None)
        self._kwargs: dict = {}

    def prepare(self, ctx: SessionContext) -> None:
        # The prep methods read their parameters from `stream.params`, the
        # session's own (what they write there, the report reads), under the
        # names 1.3's had: a renamed one under its old name too, while they run.
        from mne_rt._params import _RENAMED

        params = ctx.params
        renames = {
            old: new
            for old, new in _RENAMED.get(self.name, {}).items()
            if new in params and old not in params
        }
        seeded = {old: params[new] for old, new in renames.items()}
        params.update(seeded)
        self._stream.params = params
        try:
            self._kwargs = self._prep() if callable(self._prep) else {}
        finally:
            self._stream.params = None
            for old, new in renames.items():
                # What the prep wrote, under either name, is what it worked out.
                value = params.pop(old, seeded[old])
                if value is not seeded[old]:
                    params[new] = value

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


def _check_name(name, what: str) -> str:
    """``name``'s base, refused when no feature may take it."""
    from mne_rt._naming import RESERVED_COLUMNS, RESERVED_PREFIXES, parse_modality

    if not isinstance(name, str) or not name:
        raise ValueError(f"{what} has no name: set its `name`, as sessions refer to it by it.")
    base = parse_modality(name).base
    if not base.replace("_", "").isalnum() or base.startswith("_"):
        raise ValueError(f"{what}.name must be a plain name, got {name!r}.")
    if base in RESERVED_COLUMNS or base.startswith(RESERVED_PREFIXES):
        raise ValueError(
            f"{what} is named {name!r}, a name the saved files use for "
            "'snr_db', 'reward_*', 'rewarded_*' or 'threshold_*': give it another."
        )
    return base


# The modalities, by name: the built-ins, and those registered with register_modality.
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
        out[p.name] = _as_lists(p.default)
    return out


def _as_lists(value):
    """A tuple default, nested ones too, as the lists users pass in modality_params."""
    if isinstance(value, (tuple, list)):
        return [_as_lists(v) for v in value]
    return value


@verbose
def register_modality(cls: type, *, verbose=None) -> type:
    """Make a :class:`Modality` subclass selectable by its name.

    Once registered, ``modality="<name>"`` makes an instance with the
    constructor's defaults, and ``modality_params`` changes them, per instance
    label too (``{"<name>@slow": {...}}``), as for the built-in modalities, and
    :meth:`RTStream.run_blocks` blocks can name it.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    cls : type
        The subclass. Each ``__init__`` parameter must have a default.
    verbose : bool or str or None, default None
        The log level, as :func:`mne_rt.set_log_level` takes it; ``None``
        keeps the current one.

    Returns
    -------
    cls : type
        ``cls`` itself, so that this works as a class decorator.

    Examples
    --------
    ::

        @register_modality
        class LineLength(Modality):
            name = "line_length"
            ...

        nf.record_main(
            duration=60,
            modality=["line_length@left", "line_length@right"],
            modality_params={
                "line_length@left": {"channels": ["C3"]},
                "line_length@right": {"channels": ["C4"]},
            },
        )
    """
    if not (isinstance(cls, type) and issubclass(cls, Modality)):
        raise TypeError(f"A modality must subclass Modality, got {cls!r}.")
    name = cls.name
    if isinstance(name, str) and "@" in name:
        raise ValueError(f"{cls.__name__}.name must be a plain name, got {name!r}.")
    _check_name(name, cls.__name__)
    if name in _REGISTRY and _REGISTRY[name] is not cls:
        raise ValueError(f"A modality named {name!r} exists already.")
    unknown = sorted(set(cls.needs) - set(_NEEDS))
    if unknown:
        raise ValueError(f"{cls.__name__}.needs has {unknown}; known: {sorted(_NEEDS)}.")
    _defaults_of(cls)  # refused here, not when a session starts
    _REGISTRY[name] = cls
    logger.debug("Registered modality %r (%s).", name, cls.__qualname__)
    return cls


def registered_defaults() -> dict:
    """Each registered modality's parameters and defaults, by name."""
    return {name: _defaults_of(cls) for name, cls in _REGISTRY.items()}


def modality_defaults() -> dict:
    """Every modality's parameters and defaults, by name."""
    return registered_defaults()


def _defined_outside(stream, attr: str) -> bool:
    """Whether a class of ``stream``'s outside MNE-RT's own code defines ``attr``."""
    for klass in type(stream).__mro__:
        if attr in vars(klass):
            module = klass.__module__
            return not module.startswith("mne_rt.") or ".tests" in module
    return False


def _outside_stacklevel() -> int:
    """The stacklevel of the first caller outside MNE-RT, for warn() from its caller."""
    import os
    import sys

    root = os.path.dirname(os.path.abspath(__file__)) + os.sep
    tests = os.sep + "tests" + os.sep
    frame, level = sys._getframe(1), 1
    while frame is not None:
        path = os.path.abspath(frame.f_code.co_filename)
        if not path.startswith(root) or tests in path[len(root) - 1 :]:
            return level
        frame, level = frame.f_back, level + 1
    return level


def make_modality(stream, base: str, params: dict) -> Modality:
    """The modality ``base`` names: a registered class, else the stream's methods.

    A ``_<base>`` method set on the stream instance still runs in its place, as it
    did in place of the mixin's method; both are deprecated.
    """
    cls = _REGISTRY.get(base)
    if cls is None or f"_{base}" in vars(stream):
        modality = _MixinModality(stream, base)  # refused if there is no such method
        warn(
            f"Modality {base!r} runs the stream's `_{base}` method. Modalities written "
            "as methods of the stream are deprecated and will be removed in 1.6: "
            "subclass mne_rt.Modality (or the built-in it replaces) and give an "
            "instance to modality=, or register it with mne_rt.register_modality.",
            FutureWarning,
            stacklevel=_outside_stacklevel(),
        )
        return modality
    for attr in (f"_{base}", f"_{base}_prep"):
        if _defined_outside(stream, attr):
            # The class runs neither, and its kwargs no longer exist: refused, not ignored.
            raise TypeError(
                f"{type(stream).__name__}.{attr} replaces the {base!r} modality, which is "
                f"now the class {cls.__module__}.{cls.__qualname__}: subclass it and give "
                "an instance to modality= instead."
            )
    return cls(**params)


def _params_of(modality: Modality) -> dict:
    """An instance's constructor parameters, as it holds them in attributes."""
    out = {}
    for p in list(inspect.signature(type(modality).__init__).parameters.values())[1:]:
        if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD) and hasattr(modality, p.name):
            out[p.name] = getattr(modality, p.name)
    return out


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


def prepared(
    stream, specs, params_by_name: dict, *, picks: Optional[Any] = None, instances=None
) -> list:
    """The session's modalities, each checked and prepared, in the order of ``specs``.

    ``instances`` maps a name to a :class:`Modality` given as it is, to run as given.
    """
    instances = instances or {}
    # The window's rows: bads are left out of the acquired data, and picks cut it.
    acquired = getattr(stream, "_acquired_info", None)
    info = acquired() if callable(acquired) else stream.rec_info
    n_times = int(getattr(stream, "window_size_s", 0) or 0)
    out = []
    for s in specs:
        if s.name in instances:
            # The session's own copy: the object given stays as it was, for the next run.
            modality = instances[s.name].fork()
        else:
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
        modality._nf_for_session(ctx)
        modality.prepare(ctx)
        out.append(modality)
    return out


def _check_instances(given: list, modality_params: Optional[dict]) -> None:
    """Refuse, before the session, a ``modality=`` entry that cannot run as given."""
    for m in given:
        if isinstance(m, str):
            continue
        if not isinstance(m, Modality):
            raise TypeError(
                f"`modality` takes names and Modality instances, got {type(m).__name__}: {m!r}."
            )
        what = type(m).__name__
        # A built-in's name would bring that modality's special handling with it.
        base = _check_name(m.name, what)
        if _REGISTRY.get(base, type(m)) is not type(m):
            raise ValueError(
                f"{what} is named {m.name!r}, a modality's name already: give it its own."
            )
        unknown = sorted(set(m.needs) - set(_NEEDS))
        if unknown:
            raise ValueError(f"{what}.needs has {unknown}; known: {sorted(_NEEDS)}.")
        if modality_params and (m.name in modality_params or base in modality_params):
            raise ValueError(
                f"{m.name!r} is given as an instance: pass its parameters to its "
                "constructor, not in `modality_params`."
            )
