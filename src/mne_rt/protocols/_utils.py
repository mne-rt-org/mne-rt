"""Helpers shared by the protocols and the code that runs them."""

from __future__ import annotations

import collections
import numbers
from pathlib import PurePath
from typing import Any, Optional

import numpy as np


def takes_time(protocol: Any) -> bool:
    """Whether a protocol takes the window's time: it says so with ``_takes_time``."""
    return bool(getattr(protocol, "_takes_time", False))


def evaluate_protocol(protocol: Any, value: float, t: Optional[float] = None) -> tuple:
    """``protocol.evaluate(value)``, with ``t=t`` when given and taken."""
    if t is not None and takes_time(protocol):
        return protocol.evaluate(value, t=t)
    return protocol.evaluate(value)


def judged_threshold(protocol: Any) -> Optional[float]:
    """The level the protocol's last ``evaluate()`` compared against.

    ``judged_threshold`` where the protocol has it; for one that does not, its
    ``current_threshold``, which an adaptive protocol may already have moved.
    """
    if hasattr(protocol, "judged_threshold"):
        return protocol.judged_threshold
    return getattr(protocol, "current_threshold", None)


def needs_two_values(protocol: Any) -> bool:
    """Whether a protocol, or one it wraps, evaluates a pair of values."""
    from .multiband import MultiBandProtocol

    seen = set()
    while protocol is not None and id(protocol) not in seen:
        seen.add(id(protocol))
        if isinstance(protocol, MultiBandProtocol):
            return True
        protocol = getattr(protocol, "inner", None) or getattr(protocol, "base_protocol", None)
    return False


def _protocol_for(entry, condition):
    """The protocol judging a window: a per-condition dict picks the window's, or None."""
    return entry.get(condition) if isinstance(entry, dict) else entry


_IMMUTABLE = (numbers.Number, str, tuple, frozenset, PurePath, np.generic)


class _NoRollback(TypeError):
    """A protocol, or one it wraps, that cannot undo a window."""


class _Rollback:
    """Undo the windows evaluated since a snapshot: what record_main needs to drop
    a window that failed after its protocols had judged it.

    The snapshot holds only what a window can change, so it costs the same
    however long the run: immutable values as they are, the bounded deques as
    copies, a random generator's state, a wrapped protocol's own snapshot, and
    of the lists in ``_GROWING``, which grow for the whole run, only the length.
    ``_CONSTANT`` lists mutable attributes no window changes.
    """

    _GROWING: tuple = ()
    _CONSTANT: tuple = ()

    def _snapshot(self) -> dict:
        state = {}
        for name, value in vars(self).items():
            if name in self._CONSTANT:
                continue
            if name in self._GROWING:
                state[name] = ("length", len(value))
            elif isinstance(value, _Rollback):
                state[name] = ("protocol", value._snapshot())
            elif hasattr(value, "evaluate"):  # a wrapped protocol of the user's
                raise _NoRollback(type(value).__name__)
            elif isinstance(value, collections.deque):
                state[name] = ("value", value.copy())
            elif isinstance(value, np.random.Generator):
                state[name] = ("rng", value.bit_generator.state)
            elif value is None or isinstance(value, _IMMUTABLE):
                state[name] = ("value", value)
            else:
                # Not knowing whether a window changes it, the snapshot would be wrong.
                raise TypeError(
                    f"{type(self).__name__}.{name}: a {type(value).__name__} is neither "
                    "in _GROWING nor in _CONSTANT."
                )
        return state

    def _restore(self, state: dict) -> None:
        for name in [n for n in vars(self) if n not in state and n not in self._CONSTANT]:
            delattr(self, name)  # set by an evaluate() since the snapshot
        for name, (kind, saved) in state.items():
            value = getattr(self, name)
            if kind == "length":
                del value[saved:]
            elif kind == "protocol":
                value._restore(saved)
            elif kind == "rng":
                value.bit_generator.state = saved
            else:
                # The copy itself: the snapshot is used once.
                setattr(self, name, saved)


def snapshot_protocol(protocol: Any) -> Optional[dict]:
    """The protocol's state, to undo a window with :func:`restore_protocol`, or
    ``None`` for one that cannot: a custom protocol, one wrapping it, or a
    subclass of a built-in with state the snapshot does not know. The tests hold
    the built-ins to ``_snapshot`` itself, which refuses that state."""
    if not isinstance(protocol, _Rollback):
        return None
    try:
        return protocol._snapshot()
    except TypeError:  # _NoRollback included: not undone, rather than end the run
        return None


def restore_protocol(protocol: Any, state: dict) -> None:
    """Put the protocol back as it was at the snapshot, in place."""
    protocol._restore(state)
