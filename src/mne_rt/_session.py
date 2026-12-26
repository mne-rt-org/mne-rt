"""One :meth:`~mne_rt.RTStream.record_main` run's state.

The acquisition thread, the viewers' pumps on the Qt thread and the save at the
end all read and write it. The per-window lists and counters grow by one entry
per analysed window and are rolled back together, to the last whole window, when
a window fails half-way.
"""

from __future__ import annotations

import copy
import threading
from dataclasses import dataclass, field
from typing import Any, Optional

from mne_rt.protocols._utils import restore_protocol, snapshot_protocol

# Rolled back together, so a failed window leaves no half-written entry.
_WINDOW_LISTS = (
    "raw_chunks",
    "raw_starts",
    "raw_ends",
    "acq_delays",
    "lat_read",
    "lat_out",
    "art_delays",
    "win_onsets",
    "win_durations",
    "win_conditions",
    "win_marker_counts",
    "win_gated",
    "win_paused",
    "win_crossed",
    "win_rejected",
    "win_artifact",
    "snr_data",
)
_WINDOW_DICTS = ("nf_data", "reward_data", "rewarded_data", "threshold_data", "meth_delays")
_WINDOW_COUNTERS = (
    "n_short",
    "n_gated",
    "n_paused",
    "n_total_windows",
    "n_artifact_windows",
    "n_rejected",
)


@dataclass(eq=False)
class _Session:
    """A run's state, shared by the acquisition thread, the viewers and the save."""

    # Per window, rolled back together (see `rollback`).
    raw_chunks: list = field(default_factory=list)
    raw_starts: list = field(default_factory=list)
    raw_ends: list = field(default_factory=list)  # the stream time of each piece's last sample
    acq_delays: list = field(default_factory=list)
    lat_read: list = field(default_factory=list)
    lat_out: list = field(default_factory=list)
    art_delays: list = field(default_factory=list)
    win_onsets: list = field(default_factory=list)  # absolute, LSL clock
    win_durations: list = field(default_factory=list)
    win_conditions: list = field(default_factory=list)
    win_marker_counts: list = field(default_factory=list)
    win_gated: list = field(default_factory=list)
    win_paused: list = field(default_factory=list)  # by the operator panel, when open
    win_crossed: list = field(default_factory=list)  # each evaluated protocol's verdict
    win_rejected: list = field(default_factory=list)  # 1 where the potato rejected it
    win_artifact: list = field(default_factory=list)  # 1 where the artifact limit was crossed
    snr_data: list = field(default_factory=list)
    nf_data: dict = field(default_factory=dict)
    reward_data: dict = field(default_factory=dict)
    rewarded_data: dict = field(default_factory=dict)
    threshold_data: dict = field(default_factory=dict)
    meth_delays: dict = field(default_factory=dict)
    n_short: int = 0  # windows dropped for being the wrong length
    n_gated: int = 0
    n_paused: int = 0
    n_total_windows: int = 0
    n_artifact_windows: int = 0
    n_rejected: int = 0

    # Ending the run, from either thread.
    done: threading.Event = field(default_factory=threading.Event)
    stop: threading.Event = field(default_factory=threading.Event)
    abandoned: threading.Event = field(default_factory=threading.Event)
    # Keeps committing, rolling back and abandoning exclusive.
    commit_lock: threading.Lock = field(default_factory=threading.Lock)
    committed: Any = None  # the snapshot at the last whole window
    acq_error: list = field(default_factory=list)
    interrupted: list = field(default_factory=list)

    # Markers and conditions.
    markers: list = field(default_factory=list)  # (lsl timestamp, code)
    marker_latch: Optional[str] = None
    marker_warned: bool = False  # more than one marker in a window
    n_counted: int = 0  # markers already counted, each in one window
    trial_ref: dict = field(default_factory=dict)
    trial_pending: set = field(default_factory=set)
    trial_armed: dict = field(default_factory=dict)  # the window each trial began in
    trial_late_warned: bool = False

    # Smoothing and z-scoring, per modality.
    ema: dict = field(default_factory=dict)  # seeded on the first window
    z_buf: dict = field(default_factory=dict)
    z_n: dict = field(default_factory=dict)
    z_mean: dict = field(default_factory=dict)
    z_w: dict = field(default_factory=dict)  # discounted Welford weight
    z_m2: dict = field(default_factory=dict)  # ... its M2 accumulator
    z_ssq: dict = field(default_factory=dict)  # ... and sum of squared weights

    # The operator panel.
    op_events: list = field(default_factory=list)
    op_paused: threading.Event = field(default_factory=threading.Event)
    op_t_start: Optional[float] = None  # what the panel reads, from the thread
    op_condition: Optional[str] = None
    op_quality: Any = None

    # Acquisition and display.
    corr_last_ts: Optional[float] = None  # the newest sample LMS or ORICA adapted on
    raw_last_ts: float = float("-inf")
    arrived_prev: Optional[int] = None  # samples arrived by the last window's read
    bad_found: dict = field(default_factory=dict)  # channel -> the window it went bad in
    brain_sos: dict = field(default_factory=dict)
    plot_delays: list = field(default_factory=list)  # only when the viewers run inline

    # Each warning once.
    raw_feed_warned: bool = False
    clock_back_warned: bool = False
    short_warned: bool = False
    brain_warned: bool = False
    send_warned: set = field(default_factory=set)  # by the sender's id
    # The protocols that judged the current window, by id: (protocol, its state
    # before, or None for one that cannot be put back).
    protocol_undo: dict = field(default_factory=dict)

    def snapshot(self) -> tuple:
        """The per-window lists' lengths and the counters' values."""
        return (
            {name: len(getattr(self, name)) for name in _WINDOW_LISTS},
            {
                name: {key: len(v) for key, v in getattr(self, name).items()}
                for name in _WINDOW_DICTS
            },
            {name: getattr(self, name) for name in _WINDOW_COUNTERS},
        )

    def commit(self) -> None:
        """Mark the current window whole."""
        with self.commit_lock:
            self.committed = self.snapshot()
            self.protocol_undo.clear()

    def note_protocol(self, protocol) -> None:
        """Before ``protocol`` judges the current window: its state, to put back if
        the window fails."""
        if id(protocol) not in self.protocol_undo:
            self.protocol_undo[id(protocol)] = (protocol, snapshot_protocol(protocol))

    def rollback(self) -> list:
        """Back to the last whole window, the protocols that judged the dropped one
        included; the caller holds ``commit_lock``. Returns the protocols that
        could not be put back."""
        kept = []
        # Newest first: a protocol noted after another had changed it (one it wraps,
        # or a generator they share) is put back to the window's start last.
        for protocol, state in reversed(list(self.protocol_undo.values())):
            if state is None:
                kept.append(protocol)
            else:
                restore_protocol(protocol, state)
        self.protocol_undo.clear()
        lists, dicts, counters = self.committed
        for name, n in lists.items():
            del getattr(self, name)[n:]
        for name, lengths in dicts.items():
            per_key = getattr(self, name)
            for key, n in lengths.items():
                del per_key[key][n:]
        for name, value in counters.items():
            setattr(self, name, value)
        return kept

    def cut(self, snapshot: tuple) -> _Session:
        """A copy whose per-window lists stop at ``snapshot``.

        For a thread that may still append, but never removes: its first entries
        are final, and the copies are its own.
        """
        lists, dicts, counters = snapshot
        out = copy.copy(self)
        for name, n in lists.items():
            setattr(out, name, getattr(self, name)[:n])
        for name, lengths in dicts.items():
            per_key = getattr(self, name)
            setattr(out, name, {key: per_key[key][:n] for key, n in lengths.items()})
        for name, value in counters.items():
            setattr(out, name, value)
        return out
