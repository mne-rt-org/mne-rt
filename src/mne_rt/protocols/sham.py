"""Double-blind sham feedback wrapper protocol for MNE-RT.

This module provides :class:`ShamProtocol`, a stateful wrapper that intercepts
real neurofeedback rewards and substitutes randomly-drawn historical values on a
configurable fraction of windows, enabling within-session double-blind designs
for neurofeedback RCTs.

Classes
-------
ShamProtocol
    Wraps any NF protocol with sham (double-blind) feedback.

References
----------
Thibaut, A., et al. (2018). Sham feedback in neurofeedback research.
Brain Stimulation, 11(3), 459–460.

Zander, T. O., et al. (2016). Towards adaptive classification for BCI.
Journal of Neural Engineering, 13(2), 026005.
"""

from __future__ import annotations

import collections
from typing import Any, Optional

import numpy as np

from ._utils import _Rollback, evaluate_protocol, judged_threshold


class ShamProtocol(_Rollback):
    """Wraps any NF protocol with sham (double-blind) feedback.

    In real-time NF, feedback is issued on every incoming window (e.g. every
    1 second). ShamProtocol intercepts those feedback values and on
    ``sham_rate`` fraction of windows replaces the real reward with a randomly
    shuffled historical value drawn from a rolling buffer, creating
    placebo/sham feedback windows indistinguishable from real ones.

    This enables within-session double-blind designs for neurofeedback RCTs
    without a separate sham session.

    Parameters
    ----------
    inner : any protocol with .evaluate(value) -> (bool, float)
        The real protocol to wrap (ThresholdProtocol, ZScoreProtocol, etc.).
    sham_rate : float, default 0.5
        Fraction of windows that receive sham feedback (0–1).
        0.0 = never sham; 1.0 = always sham.
    buffer_len : int, default 60
        Number of past windows' real results to draw sham results from. The
        pool fills as the session goes; a sham on the very first window, with
        nothing to draw from yet, gives no reward.
    rng_seed : int | None, default None
        Random seed for reproducibility.

    Attributes
    ----------
    n_real : int
        Number of real feedback windows so far.
    n_sham : int
        Number of sham feedback windows so far.
    sham_log : list[bool]
        Per-window sham flag (True = was sham).

    Raises
    ------
    ValueError
        If ``sham_rate`` is not in ``[0, 1]`` or ``buffer_len < 1``.

    Examples
    --------
    Wrap an existing protocol so 50 % of windows receive sham feedback::

        from mne_rt.protocols import ZScoreProtocol
        from mne_rt.protocols.sham import ShamProtocol

        inner = ZScoreProtocol(direction="up")
        proto = ShamProtocol(inner, sham_rate=0.5, rng_seed=42)
        for value in nf_stream:
            crossed, magnitude = proto.evaluate(value)
            # On sham windows, (crossed, magnitude) comes from a historical draw.

    .. versionadded:: 1.0.0
    """

    _GROWING = ("sham_log",)  # one entry per window, for the whole run

    _takes_time = True  # passed on to the inner protocol

    def __init__(
        self,
        inner: Any,
        sham_rate: float = 0.5,
        buffer_len: int = 60,
        rng_seed: Optional[int] = None,
    ) -> None:
        if not (0.0 <= sham_rate <= 1.0):
            raise ValueError(f"sham_rate must be in [0, 1], got {sham_rate}")
        if buffer_len < 1:
            raise ValueError(f"buffer_len must be >= 1, got {buffer_len}")

        self.inner = inner
        self.sham_rate: float = sham_rate
        self.buffer_len: int = buffer_len

        self._rng = np.random.default_rng(rng_seed)
        # Buffer seeded with zeros; fills up from real evaluations.
        self._buffer: collections.deque[tuple[bool, float]] = collections.deque(maxlen=buffer_len)

        self.n_real: int = 0
        self.n_sham: int = 0
        self.sham_log: list[bool] = []

    def evaluate(self, value: float, t: Optional[float] = None) -> tuple[bool, float]:
        """Evaluate one NF value and return (crossed, magnitude).

        Always delegates to the inner protocol first so that its state
        (running statistics, adaptive threshold, etc.) advances correctly.
        On ``sham_rate`` fraction of calls the real result is silently
        discarded and a randomly-drawn historical value is returned instead.

        Parameters
        ----------
        value : float
            Current NF feature value.
        t : float | None, default None
            Time of the value, passed on to an inner protocol that takes it
            (:class:`~mne_rt.protocols.OperantProtocol`).

            .. versionadded:: 1.4.0

        Returns
        -------
        crossed : bool
            True if the criterion was met.  On sham windows this value
            was drawn from the historical buffer, not the current signal.
        magnitude : float
            Non-negative reward magnitude.  On sham windows this value
            was drawn from the historical buffer.
        """
        real_crossed, real_magnitude = evaluate_protocol(self.inner, value, t)
        is_sham = bool(self._rng.random() < self.sham_rate)
        self.sham_log.append(is_sham)
        if is_sham:
            self.n_sham += 1
            # Drawn from past windows only, so a sham is not this window's result.
            if self._buffer:
                idx = int(self._rng.integers(0, len(self._buffer)))
                crossed, magnitude = self._buffer[idx]
            else:
                crossed, magnitude = False, 0.0  # no past window yet
        else:
            self.n_real += 1
            crossed, magnitude = real_crossed, real_magnitude
        self._buffer.append((real_crossed, real_magnitude))
        return crossed, magnitude

    def reset(self) -> None:
        """Reset sham counters, log, and buffer; also resets the inner protocol.

        The inner protocol's own ``reset()`` is called if it provides one.
        The pool of past results is emptied.
        """
        if hasattr(self.inner, "reset"):
            self.inner.reset()
        self._buffer = collections.deque(maxlen=self.buffer_len)
        self.n_real = 0
        self.n_sham = 0
        self.sham_log = []

    @property
    def sham_fraction(self) -> float:
        """Observed sham fraction so far (0–1).

        Returns ``0.0`` when no evaluations have been recorded.
        """
        total = self.n_real + self.n_sham
        return self.n_sham / total if total > 0 else 0.0

    @property
    def judged_threshold(self) -> Optional[float]:
        """The wrapped protocol's level for the last :meth:`evaluate`, if any.

        .. versionadded:: 1.4.0
        """
        return judged_threshold(self.inner)

    @property
    def current_threshold(self) -> Optional[float]:
        """Pass-through threshold from the wrapped ``inner`` protocol, if any.

        On sham windows the *displayed* threshold still reflects the real
        (non-sham) inner protocol's state, since sham only substitutes the
        reward decision, not the underlying signal criterion.  Returns
        ``None`` if ``inner`` does not expose a threshold.
        """
        if hasattr(self.inner, "current_threshold"):
            return self.inner.current_threshold
        return getattr(self.inner, "threshold", None)

    def __repr__(self) -> str:
        return (
            f"ShamProtocol("
            f"inner={self.inner!r}, "
            f"sham_rate={self.sham_rate}, "
            f"n_real={self.n_real}, "
            f"n_sham={self.n_sham}, "
            f"sham_fraction={self.sham_fraction:.2f})"
        )
