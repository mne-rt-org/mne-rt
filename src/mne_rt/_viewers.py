"""The windows :meth:`~mne_rt.RTStream.record_main` opens, and their feeds.

Each viewer is one :class:`_Kind` in :data:`_KINDS`: how it opens, and for a
data viewer the queue the acquisition thread fills, the timer that drains it on
the main thread, and how a frame reaches the viewer. :class:`_Viewers` opens the
chosen ones and owns their queues, timers and closing. The NF window and the
operator panel have pumps of their own in record_main, which act on the run.

Qt is imported only once a window opens.
"""

from __future__ import annotations

import queue as _queue
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np

from mne_rt._logging import logger
from mne_rt.viz._labels import _unit_for


@dataclass(eq=False)
class _ViewerContext:
    """What the viewers open with: the session and the run's settings."""

    rt: Any
    viewer_options: dict
    winsize: float
    duration: float
    display_mods: list
    scales: dict
    combined: Optional[str]  # the combined feature's name, or None
    zscored: bool
    first_band: Optional[tuple]  # the first modality's band, marked by default


def _first_band(rt, specs) -> Optional[tuple]:
    for s in specs:
        fr = (rt.mod_params_dict.get(s.name) or {}).get("frange")
        if fr is not None and np.shape(fr) == (2,):
            return tuple(float(f) for f in fr)
    return None


def _baseline(rt) -> Optional[np.ndarray]:
    """The baseline, filtered as the stream, for the PSD and spectrogram viewers."""
    if getattr(rt, "raw_baseline", None) is None:
        return None
    base = rt.raw_baseline.get_data(picks=rt._acquired_ch_names(use_picks=False))
    # Already filtered when recorded after the stream's filters were on.
    if getattr(rt, "_prefiltered_baseline", None) is not rt.raw_baseline:
        base = rt._filter_as_stream(base, float(rt.raw_baseline.info["sfreq"]))
    return base


def _open_nf(viz, c: _ViewerContext):
    nf = viz.NFPlot(
        modalities=c.display_mods,
        scales_dict=c.scales,
        sfreq=30.0,  # pump timer rate drives display at 30 fps
        time_window=c.viewer_options["nf"]["time_window"],
        display_smoothing=c.viewer_options["nf"]["smoothing"],
        # Its row shows each modality's part of it (contributions()).
        combined=c.combined,
        # z-scored values and thresholds are in standard deviations
        units={
            m: "z" if c.zscored else _unit_for(m, c.rt.mod_params_dict.get(m))
            for m in c.display_mods
        },
        past_runs=list(getattr(c.rt, "run_history", [])),
    )
    nf.show()
    return nf


def _open_topo(viz, c: _ViewerContext):
    # Every channel, bads included, which the topomap interpolates; it is fed
    # windows of the good ones and puts them in place itself.
    topo = viz.TopomapPlot(
        info=c.rt.rec_info,
        sfreq=c.rt._sfreq,
        bands=c.viewer_options["topo"]["bands"],
        display_smoothing=c.viewer_options["topo"]["smoothing"],
    )
    topo.show()
    return topo


def _open_brain(viz, c: _ViewerContext):
    opts = c.viewer_options["brain"]
    brain = viz.BrainPlot(
        subjects_fs_dir=c.rt.subjects_fs_dir,
        clim=[0, 0.6],
        surf=opts["surf"],
        display_smoothing=opts["smoothing"],
    )
    brain.set_band(None if opts["mode"] == "activation" else tuple(opts["freq_range"]))
    return brain


def _open_raw(viz, c: _ViewerContext):
    # Every good channel, not just `picks`: the viewer is for checking the whole
    # recording, and its feed fetches without picks.
    raw = viz.RawPlot(
        ch_names=c.rt._acquired_ch_names(use_picks=False),
        sfreq=c.rt._sfreq,
        info=c.rt._acquired_info(use_picks=False),
    )
    raw.show()
    return raw


def _open_psd(viz, c: _ViewerContext):
    opts = c.viewer_options["psd"]
    # Every good channel, as RawPlot.
    psd = viz.PSDPlot(
        info=c.rt._acquired_info(use_picks=False),
        sfreq=c.rt._sfreq,
        fmin=opts["fmin"],
        fmax=opts["fmax"],
        band=opts["band"] if opts["band"] is not None else c.first_band,
        log=opts["log"],
        display_smoothing=opts["smoothing"],
    )
    try:
        base = _baseline(c.rt)
        if base is not None:
            psd.set_baseline(base, n_times=c.rt.window_size_s)
    except Exception:
        logger.warning("The PSD viewer could not draw the baseline.", exc_info=True)
    psd.show()
    return psd


def _open_spec(viz, c: _ViewerContext):
    opts = c.viewer_options["spectrogram"]
    spec = viz.SpectrogramPlot(
        info=c.rt._acquired_info(use_picks=False),
        sfreq=c.rt._sfreq,
        step=c.winsize / 2.0,  # a column per hop
        fmin=opts["fmin"],
        fmax=opts["fmax"],
        span=float(opts["span"]),
        band=opts["band"] if opts["band"] is not None else c.first_band,
        relative=opts["relative"],
    )
    try:
        base = _baseline(c.rt)
        if base is not None:
            spec.set_baseline(base, n_times=c.rt.window_size_s)
    except Exception:
        logger.warning("The spectrogram could not use the baseline.", exc_info=True)
    spec.show()
    return spec


def _open_conn(viz, c: _ViewerContext):
    conn = viz.ConnectivityPlot(
        ch_names=c.rt._acquired_ch_names(),
        info=c.rt._acquired_info(),
        rate=2.0 / c.winsize,  # one update per hop, half a window
    )
    conn.show()
    return conn


def _open_operator(viz, c: _ViewerContext):
    panel = viz.OperatorPanel(
        c.rt._acquired_ch_names(),
        c.rt._acquired_info(),
        duration=c.duration,
        modalities=list(c.display_mods),
        marks=tuple(c.viewer_options["operator"]["marks"]),
    )
    panel.show()
    return panel


def _push_latest(viewer, q: _queue.Queue) -> None:
    """Only the newest frame: one that redraws whole needs no older one."""
    item = None
    while not q.empty():
        item = q.get_nowait()
    if item is not None:
        viewer.push(item)


def _push_all(viewer, q: _queue.Queue) -> None:
    """Every frame, in order: each adds to what is shown."""
    while not q.empty():
        viewer.push(q.get_nowait())


def _push_columns(viewer, q: _queue.Queue) -> None:
    """Every (window, time) pair, a column each."""
    while not q.empty():
        viewer.push(*q.get_nowait())


def _push_brain(brain, q: _queue.Queue) -> None:
    """The newest frame, if computed for the band shown; one render()."""
    latest = None
    try:
        while True:
            latest = q.get_nowait()
    except _queue.Empty:
        pass
    # Tagged with its band: one computed before a mode change is not drawn after it.
    if latest is None or latest[0] != brain.band:
        return
    brain.update_from_arrays(*latest[2:], deferred=True, scale=latest[1])
    brain.plotter.render()
    brain.write_frame_if_recording()


def _close_widget(viewer) -> None:
    try:
        viewer.close()
    except Exception:
        logger.debug("Closing %s failed.", type(viewer).__name__, exc_info=True)


def _close_brain(brain) -> None:
    # Not a QWidget: a PyVista plotter, with no close() of its own.
    try:
        brain.stop_recording()
    except Exception:
        logger.debug("Stopping the brain recording failed.", exc_info=True)
    try:
        brain.plotter.close()
    except Exception:
        logger.debug("Closing the brain plotter failed.", exc_info=True)


@dataclass(frozen=True)
class _Kind:
    """One viewer: how it opens and, for a data viewer, how it is fed.

    A kind with ``queue_size`` 0 has no feed (the NF window, the operator panel).
    """

    key: str  # its name in `viewers=`
    open: Callable  # (viz, _ViewerContext) -> the viewer, shown
    queue_size: int = 0  # small: stale frames are dropped, not queued behind
    interval_ms: int = 0
    pump: Optional[Callable] = None  # (viewer, queue): what is queued, into it
    failure: str = ""  # warned once: an error in a Qt timer slot must not end the run
    flush_at_end: bool = False  # the last frames are drawn when the run ends
    stop_on_close: bool = True  # a timer firing into a closed widget crashes pyqtgraph
    window: Callable = lambda v: v  # the top-level window, to tile
    close: Callable = _close_widget
    extra_paced: Callable = lambda v: []  # more of its (timer, interval) to pace


# In the order they open.
_KINDS = (
    _Kind("nf", _open_nf),
    _Kind(
        "topo",
        _open_topo,
        queue_size=2,
        interval_ms=200,  # matplotlib redraws are slower than pyqtgraph's
        pump=_push_latest,
        failure="Topomap viewer update failed.",
        flush_at_end=True,
    ),
    _Kind(
        "brain",
        _open_brain,
        queue_size=2,
        interval_ms=200,  # its own slower timer, so renders never block the others
        pump=_push_brain,
        failure="Updating the brain display failed.",
        stop_on_close=False,  # no `closed` signal
        window=lambda b: b.plotter.app_window,
        close=_close_brain,
    ),
    _Kind(
        "raw",
        _open_raw,
        queue_size=4,
        interval_ms=33,  # ~30 fps
        pump=_push_all,
        failure="Raw viewer update failed.",
        flush_at_end=True,
        extra_paced=lambda r: [(r._flush_timer, 33)],
    ),
    _Kind(
        "psd",
        _open_psd,
        queue_size=2,
        interval_ms=200,
        pump=_push_latest,
        failure="PSD viewer update failed.",
        flush_at_end=True,
    ),
    _Kind(
        "spectrogram",
        _open_spec,
        queue_size=32,  # every window is a column, so more are queued than the PSD's
        interval_ms=200,
        pump=_push_columns,
        failure="Spectrogram update failed.",
        flush_at_end=True,
    ),
    _Kind(
        "connectivity",
        _open_conn,
        queue_size=8,
        interval_ms=250,
        pump=_push_all,
        failure="Connectivity viewer update failed.",
    ),
    _Kind("operator", _open_operator),
)
_BY_KEY = {k.key: k for k in _KINDS}
# Tiled over the screen in this order, the participant's NF window first.
_TILE_ORDER = ("nf", "topo", "psd", "spectrogram", "brain", "raw", "connectivity", "operator")


@dataclass(eq=False)
class _Feed:
    """A data viewer's queue, filled by the acquisition thread, and its timer."""

    kind: _Kind
    viewer: Any
    queue: _queue.Queue
    timer: Any = None
    warned: bool = False

    def pump(self) -> None:
        try:
            self.kind.pump(self.viewer, self.queue)
        except Exception:
            # Once: a frozen viewer must not be the only sign.
            if not self.warned:
                self.warned = True
                logger.warning(self.kind.failure, exc_info=True)


@dataclass(eq=False)
class _Viewers:
    """The open viewers, their feeds and their timers; empty for a headless run."""

    opened: dict = field(default_factory=dict)  # key -> viewer, in opening order
    feeds: dict = field(default_factory=dict)  # key -> _Feed

    @classmethod
    def open(cls, viz, context: _ViewerContext, keys) -> _Viewers:
        self = cls()
        try:
            for kind in _KINDS:
                if kind.key not in keys:
                    continue
                # Not bound to a local: this frame, kept by the traceback of a viewer
                # that fails to open, would keep the window alive.
                self.opened[kind.key] = kind.open(viz, context)
                if kind.queue_size:
                    self.feeds[kind.key] = _Feed(
                        kind, self.opened[kind.key], _queue.Queue(maxsize=kind.queue_size)
                    )
        except BaseException:
            # Closed and let go here: record_main's decorator frees windows its own
            # frame holds, and these are only in this one.
            self.close()
            raise
        return self

    def get(self, key: str):
        return self.opened.get(key)

    def queue(self, key: str) -> Optional[_queue.Queue]:
        """The queue the acquisition thread fills for this viewer, or None."""
        feed = self.feeds.get(key)
        return feed.queue if feed is not None else None

    def tiled(self) -> list:
        """The windows to tile, in order; None for a viewer not open."""
        return [
            _BY_KEY[k].window(self.opened[k]) if k in self.opened else None for k in _TILE_ORDER
        ]

    def start(self) -> None:
        """Start every feed's timer, on the main thread."""
        from qtpy.QtCore import QTimer

        for feed in self.feeds.values():
            feed.timer = QTimer()
            feed.timer.setInterval(feed.kind.interval_ms)
            feed.timer.timeout.connect(feed.pump)
            feed.timer.start()
            if feed.kind.stop_on_close:
                feed.viewer.closed.connect(feed.timer.stop)

    def paced(self) -> list:
        """(timer, interval) of each feed, for the LoadShedder."""
        out = []
        for feed in self.feeds.values():
            if feed.timer is not None:
                out.append((feed.timer, feed.kind.interval_ms))
                out.extend(feed.kind.extra_paced(feed.viewer))
        return out

    def flush(self) -> None:
        """Draw what is still queued: a run shorter than a pump's interval would
        otherwise end without reaching the viewer."""
        for feed in self.feeds.values():
            if feed.kind.flush_at_end and feed.timer is not None and feed.timer.isActive():
                feed.pump()

    def stop(self) -> None:
        for feed in self.feeds.values():
            if feed.timer is not None:
                feed.timer.stop()

    def close(self) -> None:
        """Close every window, and let go of them and their timers."""
        for key, viewer in self.opened.items():
            _BY_KEY[key].close(viewer)
        self.opened.clear()
        self.feeds.clear()
