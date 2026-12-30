"""Double-blind sham feedback wrapper protocol for MNE-RT.

This module provides :class:`ShamProtocol`, a stateful wrapper that intercepts
real neurofeedback rewards and substitutes randomly-drawn historical values on a
configurable fraction of windows, enabling within-session double-blind designs
for neurofeedback RCTs.

Classes
-------
ShamProtocol
    Wraps any NF protocol with sham (double-blind) feedback.
YokedShamProtocol
    Replays a saved session's feedback sequence window by window.

References
----------
Thibaut, A., et al. (2018). Sham feedback in neurofeedback research.
Brain Stimulation, 11(3), 459–460.

Zander, T. O., et al. (2016). Towards adaptive classification for BCI.
Journal of Neural Engineering, 13(2), 026005.
"""

from __future__ import annotations

import collections
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np

from mne_rt._logging import logger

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


class YokedShamProtocol(_Rollback):
    """Replay another session's saved feedback sequence window by window.

    For yoked sham control groups, each incoming window ignores the live
    feature value and returns the ``(crossed, magnitude)`` recorded at the
    same position in a matched real session.

    Parameters
    ----------
    outcomes : sequence of (bool, float)
        Recorded ``(crossed, magnitude)`` pair for each window. ``crossed``
        must be a bool or integer ``0``/``1``. ``magnitude`` must be finite,
        non-negative, and ``0.0`` when ``crossed`` is ``False``.
    thresholds : sequence of float | None, optional
        Recorded threshold for each window, matching ``outcomes`` in length.
        Values must be ``None`` or finite real numbers. Used by
        :attr:`judged_threshold` (last window) and :attr:`current_threshold`
        (next window).
    loop : bool, default True
        What to do if the live session runs longer than ``outcomes``.
        When ``True``, wrap back to the beginning. When ``False``, log a
        warning once and return ``(False, 0.0)``. :meth:`evaluate` never
        raises on exhaustion so a running session is never interrupted.

    Attributes
    ----------
    n_evaluated : int
        Number of calls to :meth:`evaluate` since creation or :meth:`reset`.
        Continues incrementing past ``len(outcomes)`` for both ``loop=True``
        and ``loop=False``.

    Raises
    ------
    ValueError
        If ``outcomes`` is empty, contains invalid ``crossed``/``magnitude``
        values, or ``thresholds`` has a mismatched length or invalid values.

    Examples
    --------
    Replay a saved session's feedback::

        from mne_rt.protocols import YokedShamProtocol

        proto = YokedShamProtocol.from_session(
            "sub-01/ses-01/beh/sub-01_ses-01_task-nf_beh.json",
            modality="sensor_power",
        )
        crossed, magnitude = proto.evaluate(value)

    .. versionadded:: 1.4.0
    """

    def __init__(
        self,
        outcomes: Sequence[tuple[bool, float]],
        thresholds: Optional[Sequence[Optional[float]]] = None,
        loop: bool = True,
    ) -> None:
        parsed: list[tuple[bool, float]] = []
        for item in outcomes:
            crossed, magnitude = item
            if isinstance(crossed, (bool, np.bool_)):
                crossed_b = bool(crossed)
            elif isinstance(crossed, (int, np.integer)) and int(crossed) in (0, 1):
                crossed_b = bool(int(crossed))
            else:
                raise ValueError(f"crossed must be a bool or 0/1, got {crossed!r}")
            if isinstance(magnitude, (bool, np.bool_)):
                raise ValueError(f"magnitude must be a real number, got {magnitude!r}")
            try:
                mag_f = float(magnitude)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"magnitude must be a real number, got {magnitude!r}") from exc
            if not math.isfinite(mag_f) or mag_f < 0.0:
                raise ValueError(f"magnitude must be finite and >= 0, got {magnitude!r}")
            if not crossed_b and mag_f != 0.0:
                raise ValueError(f"magnitude must be 0 when crossed is False, got {magnitude!r}")
            parsed.append((crossed_b, mag_f))
        if not parsed:
            raise ValueError("outcomes must be non-empty")

        parsed_thresholds: Optional[tuple[Optional[float], ...]] = None
        if thresholds is not None:
            th_list: list[Optional[float]] = []
            for v in thresholds:
                if v is None:
                    th_list.append(None)
                elif isinstance(v, (bool, np.bool_)):
                    raise ValueError(f"threshold must be finite or None, got {v!r}")
                else:
                    try:
                        vf = float(v)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"threshold must be finite or None, got {v!r}") from exc
                    if not math.isfinite(vf):
                        raise ValueError(f"threshold must be finite or None, got {v!r}")
                    th_list.append(vf)
            if len(th_list) != len(parsed):
                raise ValueError(
                    f"thresholds length ({len(th_list)}) must match outcomes ({len(parsed)})"
                )
            parsed_thresholds = tuple(th_list)

        self._outcomes: tuple[tuple[bool, float], ...] = tuple(parsed)
        self._thresholds: Optional[tuple[Optional[float], ...]] = parsed_thresholds
        self.loop: bool = bool(loop)
        self.n_evaluated: int = 0
        self._last_threshold: Optional[float] = None
        self._exhausted_warned: bool = False

    @classmethod
    def from_session(
        cls,
        fname: Union[str, Path],
        modality: str,
        *,
        loop: bool = True,
    ) -> YokedShamProtocol:
        """Load a yoked sequence from a saved MNE-RT BIDS behavioural JSON.

        Reads ``data["rewarded_<modality>"]``, ``data["reward_<modality>"]``,
        and optionally ``data["threshold_<modality>"]``.

        Parameters
        ----------
        fname : str | Path
            Path to a saved session JSON (``beh/*_beh.json``).
        modality : str
            Modality name whose feedback sequence should be replayed.
        loop : bool, default True
            Passed to :class:`YokedShamProtocol`.

        Returns
        -------
        protocol : YokedShamProtocol

        Raises
        ------
        FileNotFoundError
            If ``fname`` does not exist.
        KeyError
            If ``"data"``, ``"rewarded_<modality>"``, or
            ``"reward_<modality>"`` is missing from the file.
        ValueError
            If the JSON structure, sequence types, lengths, or values are
            invalid.

        .. versionadded:: 1.4.0
        """
        path = Path(fname)
        if not path.exists():
            raise FileNotFoundError(f"Session file not found: {path}")
        with path.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        if not isinstance(payload, dict):
            raise ValueError(f"Expected a JSON object in {path}, got {type(payload).__name__}.")
        if "data" not in payload:
            raise KeyError(
                f"The file {path} does not contain a top-level 'data' key. "
                "Expected MNE-RT BIDS JSON format."
            )
        data = payload["data"]
        if not isinstance(data, dict):
            raise ValueError(f"Expected 'data' to be a JSON object in {path}.")
        rewarded_key = f"rewarded_{modality}"
        reward_key = f"reward_{modality}"
        for key in (rewarded_key, reward_key):
            if key not in data:
                raise KeyError(f"{key!r} not found in {path}. Available keys: {list(data.keys())}")
        rewarded = data[rewarded_key]
        rewards = data[reward_key]
        thresholds = data.get(f"threshold_{modality}")
        for key, seq in (
            (rewarded_key, rewarded),
            (reward_key, rewards),
            (f"threshold_{modality}", thresholds),
        ):
            if seq is None and key == f"threshold_{modality}":
                continue
            if not isinstance(seq, Sequence) or isinstance(seq, (str, bytes)):
                raise ValueError(
                    f"Expected {key!r} to be a sequence in {path}, got {type(seq).__name__}."
                )
        if len(rewarded) != len(rewards):
            raise ValueError(
                f"{rewarded_key!r} length ({len(rewarded)}) does not match "
                f"{reward_key!r} ({len(rewards)})"
            )
        return cls(list(zip(rewarded, rewards)), thresholds=thresholds, loop=loop)

    def evaluate(self, value: float = 0.0) -> tuple[bool, float]:
        """Return the next recorded ``(crossed, magnitude)`` pair.

        ``value`` is accepted for protocol compatibility and ignored.
        Never raises if the live session runs past the recorded sequence.

        Parameters
        ----------
        value : float, default 0.0
            Current NF feature value (ignored).

        Returns
        -------
        crossed : bool
            Whether the recorded window earned a reward.
        magnitude : float
            Recorded non-negative reward magnitude (``0.0`` when exhausted
            with ``loop=False``).
        """
        n = len(self._outcomes)
        idx = self.n_evaluated
        self.n_evaluated += 1
        if idx >= n:
            if self.loop:
                idx %= n
            else:
                if not self._exhausted_warned:
                    logger.warning(
                        "YokedShamProtocol ran past the %d recorded windows; "
                        "returning (False, 0.0) for the rest of the session.",
                        n,
                    )
                    self._exhausted_warned = True
                self._last_threshold = None
                return False, 0.0
        self._last_threshold = None if self._thresholds is None else self._thresholds[idx]
        return self._outcomes[idx]

    def reset(self) -> None:
        """Restart replay from the first recorded window."""
        self.n_evaluated = 0
        self._last_threshold = None
        self._exhausted_warned = False

    @property
    def judged_threshold(self) -> Optional[float]:
        """Recorded threshold for the last evaluated window, if available."""
        return self._last_threshold

    @property
    def current_threshold(self) -> Optional[float]:
        """Recorded threshold for the next window, or ``None`` if unavailable."""
        if self._thresholds is None:
            return None
        n = len(self._thresholds)
        if self.n_evaluated >= n:
            return self._thresholds[self.n_evaluated % n] if self.loop else None
        return self._thresholds[self.n_evaluated]

    def __repr__(self) -> str:
        return (
            f"YokedShamProtocol("
            f"n_windows={len(self._outcomes)}, "
            f"loop={self.loop}, "
            f"n_evaluated={self.n_evaluated})"
        )
