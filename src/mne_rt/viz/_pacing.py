"""Slow the live viewers down while the Qt event loop runs late, and time them."""

from __future__ import annotations

import time

from mne_rt._logging import logger


class FrameClock:
    """A viewer's frame time: its draw and the paint that follows, averaged.

    pyqtgraph paints later in the event loop, so the time spent in the draw
    call alone is a small part of a frame: :meth:`timed_paint` adds the paint.
    Said once, at INFO, when frames take longer than the time between them.

    Parameters
    ----------
    name : str
        The viewer, as the log names it.
    budget_ms : float
        The time between two frames: 33 ms at 30 fps.
    hint : str
        What makes this viewer draw faster, appended to the message.
    """

    SETTLE = 30  # frames before the average is trusted

    def __init__(self, name: str, budget_ms: float = 1000.0 / 30, hint: str = "") -> None:
        self.name, self.budget_ms, self.hint = name, float(budget_ms), hint
        self.frame_ms = 0.0
        self.n_frames = 0
        self._pending = None
        self._said = False

    def draw(self, ms: float) -> None:
        """The draw's time; the frame ends with the next paint."""
        # The latest only: a hidden window draws without painting.
        self._pending = ms

    def paint(self, ms: float, detail: str = "") -> None:
        if self._pending is None:  # a hover or a resize repaints: no frame
            return
        frame = self._pending + ms
        self._pending = None
        self.frame_ms = frame if not self.n_frames else 0.9 * self.frame_ms + 0.1 * frame
        self.n_frames += 1
        if not self._said and self.n_frames >= self.SETTLE and self.frame_ms > self.budget_ms:
            self._said = True
            logger.info(
                "%s takes about %.0f ms a frame%s, more than the %.0f ms between frames: "
                "it refreshes less often.%s",
                self.name,
                self.frame_ms,
                detail,
                self.budget_ms,
                f" {self.hint}" if self.hint else "",
            )

    def timed_paint(self, view, detail=lambda: "") -> None:
        """Time ``view``'s paint events, a pyqtgraph view, into this clock."""
        paint = type(view).paintEvent

        def _paint(event):
            t0 = time.perf_counter()
            paint(view, event)
            self.paint(1e3 * (time.perf_counter() - t0), detail())

        view.paintEvent = _paint


class LoadShedder:
    """Stretch the viewers' timer intervals while the event loop is overloaded.

    A probe timer measures how late it fires. On a machine that cannot draw
    every viewer at its full rate, the loop otherwise spends all its time
    redrawing and clicks and window events wait behind the frames, so the
    session looks hung. Here the viewers' intervals grow together while the
    probe runs late and shrink back once it is on time: fewer frames, a
    responsive window.

    Parameters
    ----------
    timers : list of (QTimer, int)
        Each viewer timer with its full-rate interval in ms.
    max_factor : float
        The most the intervals are stretched, as a multiple of full rate.
    """

    PROBE_MS = 100
    LATE_MS = 15.0  # a probe this late, on average, means the loop is overloaded
    ON_TIME_MS = 4.0

    def __init__(self, timers, max_factor: float = 4.0) -> None:
        from qtpy.QtCore import QTimer

        self._timers = list(timers)
        self._max = float(max_factor)
        self.factor = 1.0
        self._lag = 0.0
        self._last = None
        self._probe = QTimer()
        self._probe.setInterval(self.PROBE_MS)
        self._probe.timeout.connect(lambda: self.observe(time.perf_counter()))

    def start(self) -> None:
        self._last = None
        self._probe.start()

    def stop(self) -> None:
        self._probe.stop()

    def observe(self, now: float) -> None:
        """Take one probe firing at ``now`` (seconds) and adjust the timers."""
        if self._last is not None:
            late = max(0.0, (now - self._last) * 1e3 - self.PROBE_MS)
            self._lag = 0.7 * self._lag + 0.3 * late
            if self._lag > self.LATE_MS:
                self._set(min(self.factor * 1.25, self._max))
            elif self._lag < self.ON_TIME_MS:
                self._set(max(self.factor / 1.1, 1.0))
        self._last = now

    def _set(self, factor: float) -> None:
        if factor == self.factor:
            return
        if self.factor == 1.0 and not getattr(self, "_said", False):
            self._said = True
            logger.info(
                "The viewers cannot be drawn at full rate here (the event loop runs "
                "%.0f ms late): they now refresh less often, up to %.0fx, to keep the "
                "windows responsive.",
                self._lag,
                self._max,
            )
        self.factor = factor
        for timer, base_ms in self._timers:
            timer.setInterval(int(round(base_ms * factor)))
