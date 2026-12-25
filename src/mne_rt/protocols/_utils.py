"""Helpers shared by the protocols and the code that runs them."""

from __future__ import annotations

from typing import Any, Optional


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
