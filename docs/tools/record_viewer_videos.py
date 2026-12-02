"""Record the live viewers' videos for the documentation.

Each viewer is fed MNE's sample recording (or, for the connectivity viewer, a
smoothly varying set of pairs) on a fixed virtual clock: every frame advances
the data by 1/30 s, the viewer redraws, and the window is grabbed. The videos
therefore do not depend on the machine keeping up in real time, and are the
same on every run but BrainPlot's, whose window fits the screen it opens on.

Usage::

    python docs/tools/record_viewer_videos.py                 # all of them
    python docs/tools/record_viewer_videos.py RawPlot NFPlot  # some
    python docs/tools/record_viewer_videos.py --suffix=-1.4   # file names

The videos land in ``docs/source/_media`` as ``<Viewer><suffix>.mp4``. The
docs site keeps every video ever published (older versions still show theirs),
so a re-recorded video gets a new name: change ``--suffix`` and the names in
``visualization.rst`` together.

All viewers but BrainPlot are recorded offscreen. BrainPlot's 3-D view is not
rendered offscreen on macOS, so it opens a window on screen for its recording.

Needs ffmpeg on the PATH, the MNE sample dataset and fsaverage
(``mne.datasets.sample.data_path()``, ``mne.datasets.fetch_fsaverage()``).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

FPS = 30
SECONDS = 40  # long enough to show what each viewer's panel does
MAX_WIDTH = 1440
# x264's quality (lower is better): the scrolling raw viewers redraw 60 noisy
# traces every frame, which at 26 made files of 15-30 MB, where 32 looks the same.
CRF = {"RawPlot": 32, "EpochPlot": 32}
OUT = Path(__file__).resolve().parents[1] / "source" / "_media"
VIEWERS = [
    "RawPlot",
    "EpochPlot",
    "NFPlot",
    "ButterflyPlot",
    "CompareEvoked",
    "TopoPlot",
    "TopomapPlot",
    "TFRPlot",
    "ConnectivityPlot",
    "BrainPlot",
]


# The recording


class Action:
    """Something done in a viewer at ``at`` seconds into its video, drawn as a
    pointer moving to it, a click (or a drag lasting ``duration``) and a caption.

    ``target(window, frac)`` is where the pointer is, in the window's coordinates,
    ``frac`` of the way through a drag (0 for a click). ``do(window)`` does a
    click; ``step(window, frac)`` does a drag, a step each frame. Either works
    through the control's own API (a click, a value, a choice in a list).
    """

    def __init__(self, at, target, caption, do=None, step=None, duration=0.0):
        self.at, self.target, self.caption = at, target, caption
        self.do, self.step, self.duration = do, step, duration
        self.done = False


# How long the pointer takes to reach a control, stays after a click, and how
# long a caption stays after the action (seconds).
_MOVE, _HOLD, _CAPTION = 0.7, 1.0, 2.2


class Recorder:
    """Pipes a window's frames into ffmpeg, as an H.264 MP4, with the actions
    done in it drawn over them."""

    def __init__(self, app, window, path: Path, grab=None, skip: int = 0, actions=()):
        self.app, self.window, self.path = app, window, path
        self._actions = sorted(actions, key=lambda a: a.at)
        self._n = 0  # frames recorded
        self._pointer = None  # where the pointer is, in the window
        viewer = next((v for v in VIEWERS if path.stem.startswith(v)), "")
        self._crf = CRF.get(viewer, 26)
        self._size = None  # the first frame's: ffmpeg's raw input is one size
        self._grab = grab or (lambda: window.grab().toImage())
        self._proc = None
        self._skip = skip  # frames run but not recorded: a scrolling view filling up

    def frame(self) -> None:
        from qtpy.QtGui import QImage

        self.app.processEvents()
        if self._skip > 0:
            self._skip -= 1
            return
        from qtpy.QtCore import Qt

        t = self._n / FPS
        self._n += 1
        for action in self._actions:
            if action.done or t < action.at:
                continue
            if action.duration:  # a drag: a step each frame, the last one at 1
                frac = min(1.0, (t - action.at) / action.duration)
                action.step(self.window, frac)
                action.done = frac >= 1.0
            else:
                action.do(self.window)
                action.done = True
            self.app.processEvents()
        img = self._grab()
        self._draw_actions(img, t)
        if img.width() > MAX_WIDTH:  # a HiDPI screen's grab: twice the pixels
            img = img.scaledToWidth(MAX_WIDTH, Qt.TransformationMode.SmoothTransformation)
        img = img.convertToFormat(QImage.Format.Format_RGB888)
        if self._size is None:
            self._size = (img.width() // 2 * 2, img.height() // 2 * 2)  # H.264: even
        w, h = self._size
        if (img.width(), img.height()) != (w, h):  # e.g. the window was resized
            img = img.scaled(w, h, transformMode=Qt.TransformationMode.SmoothTransformation)
        img = img.copy(0, 0, w, h)
        if self._proc is None:
            self._proc = subprocess.Popen(
                [
                    "ffmpeg", "-loglevel", "error", "-y",
                    "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(FPS),
                    "-i", "-",
                    "-c:v", "libx264", "-preset", "slow", "-crf", str(self._crf),
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    str(self.path),
                ],
                stdin=subprocess.PIPE,
            )  # fmt: skip
        ptr = img.constBits()
        ptr.setsize(img.sizeInBytes()) if hasattr(ptr, "setsize") else None
        rows = np.frombuffer(ptr, np.uint8, count=img.sizeInBytes()).reshape(h, img.bytesPerLine())
        self._proc.stdin.write(rows[:, : w * 3].tobytes())

    def _draw_actions(self, img, t: float) -> None:
        """The pointer, the click or drag, and the caption, for ``t``."""
        from qtpy.QtCore import QPointF, QRectF, Qt
        from qtpy.QtGui import QBrush, QColor, QFont, QPainter, QPen, QPolygonF

        live = [a for a in self._actions if a.at - _MOVE <= t <= a.at + a.duration + _CAPTION]
        if not live:
            return
        a = live[-1]
        frac = min(1.0, max(0.0, (t - a.at) / a.duration)) if a.duration else 0.0
        goal = QPointF(a.target(self.window, frac))
        p = QPainter(img)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if t < a.at:  # gliding in from where it was, or from below right
            start = self._pointer or goal + QPointF(140, 90)
            k = min(1.0, max(0.0, (t - (a.at - _MOVE)) / (_MOVE * 0.85)))
            k = k * k * (3 - 2 * k)  # ease in and out
            at = start + (goal - start) * k
        else:
            at = goal
            self._pointer = goal
        accent = QColor(_RIPPLE)
        if a.duration and a.at <= t <= a.at + a.duration:  # held down, dragging
            p.setPen(QPen(accent, 2))
            p.setBrush(QBrush(QColor(79, 195, 247, 90)))
            p.drawEllipse(at, 11, 11)
        elif not a.duration and a.at <= t <= a.at + 0.5:  # the click
            ring = QColor(accent)
            ring.setAlphaF(1.0 - (t - a.at) / 0.5)
            r = 8 + 26 * (t - a.at) / 0.5
            p.setPen(QPen(ring, 3))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(goal, r, r)
        if t <= a.at + a.duration + _HOLD:
            arrow = QPolygonF([QPointF(x, y) for x, y in (
                (0, 0), (0, 22), (6, 17), (10, 26), (14, 24), (10, 15), (17, 15))])  # fmt: skip
            arrow.translate(at)
            p.setPen(QPen(QColor("#0d0d1a"), 1.5))
            p.setBrush(QBrush(QColor("white")))
            p.drawPolygon(arrow)
        if t >= a.at - _MOVE * 0.5:  # the caption, bottom left
            font = QFont()
            font.setPointSizeF(15)
            font.setBold(True)
            p.setFont(font)
            w = p.fontMetrics().horizontalAdvance(a.caption) + 32
            box = QRectF(20, self.window.height() - 64, w, 42)
            p.setPen(QPen(accent, 1.5))
            p.setBrush(QBrush(QColor(13, 13, 26, 225)))
            p.drawRoundedRect(box, 10, 10)
            p.setPen(QColor("#e6edf3"))
            p.drawText(box, Qt.AlignmentFlag.AlignCenter, a.caption)
        p.end()

    def close(self) -> None:
        if self._proc is None:
            raise RuntimeError(f"{self.path.name}: no frame was recorded.")
        self._proc.stdin.close()
        if self._proc.wait() != 0:
            raise RuntimeError(f"{self.path.name}: ffmpeg failed ({self._proc.returncode}).")
        print(f"  {self.path.name}: {self.path.stat().st_size / 1e6:.1f} MB")


_RIPPLE = "#4fc3f7"  # the panel's accent


def _resolve(control, window):
    """A control, or what gives it from the window: some exist only once data came."""
    return control(window) if callable(control) else control


def centre(control):
    """A target: the middle of a control."""

    def at(window, _frac=0.0):
        widget = _resolve(control, window)
        return widget.mapTo(window, widget.rect().center())

    return at


def find(window, cls_name: str, text: str, nth: int = 0):
    """The ``nth`` control of a kind (``QPushButton``, ``QCheckBox``) whose label is
    ``text``: many are not kept as attributes."""
    from qtpy import QtWidgets

    hits = [
        c for c in window.findChildren(getattr(QtWidgets, cls_name)) if c.text().strip() == text
    ]
    if len(hits) <= nth:
        raise LookupError(f"no {cls_name} {text!r} in {type(window).__name__}")
    return hits[nth]


def combo_with(window, item: str):
    """The drop-down list that offers ``item``."""
    from qtpy.QtWidgets import QComboBox

    for combo in window.findChildren(QComboBox):
        if combo.findText(item) >= 0:
            return combo
    raise LookupError(f"no list offers {item!r} in {type(window).__name__}")


def slider_in(window, group: str, nth: int = 0):
    """The ``nth`` slider in the panel group titled ``group``."""
    from qtpy.QtWidgets import QGroupBox, QSlider

    for box in window.findChildren(QGroupBox):
        if box.title().strip() == group:
            return box.findChildren(QSlider)[nth]
    raise LookupError(f"no group {group!r} in {type(window).__name__}")


def click(control, caption: str, at: float) -> Action:
    """Click a button or check box, as a user would."""
    return Action(at, centre(control), caption, do=lambda w: _resolve(control, w).click())


def choose(control, text: str, caption: str, at: float) -> Action:
    """Pick ``text`` in a drop-down list."""

    def do(window):
        combo = _resolve(control, window)
        index = combo.findText(text)
        if index < 0:
            items = [combo.itemText(i) for i in range(combo.count())]
            raise LookupError(f"{text!r} is not in the list: {items}")
        combo.setCurrentIndex(index)

    return Action(at, centre(control), caption, do=do)


def enter(control, value: float, caption: str, at: float) -> Action:
    """Type a value into a number box."""
    return Action(at, centre(control), caption, do=lambda w: _resolve(control, w).setValue(value))


def slide(control, to: int, caption: str, at: float, duration: float = 1.4) -> Action:
    """Drag a slider's handle to ``to``, the pointer on the handle."""
    start = {}

    def handle(window, _frac=0.0):
        from qtpy.QtWidgets import QStyle, QStyleOptionSlider

        sl = _resolve(control, window)
        opt = QStyleOptionSlider()
        sl.initStyleOption(opt)
        rect = sl.style().subControlRect(
            QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderHandle, sl
        )
        return sl.mapTo(window, rect.center())

    def step(window, frac):
        sl = _resolve(control, window)
        start.setdefault("v", sl.value())
        sl.setValue(round(start["v"] + (to - start["v"]) * frac))

    return Action(at, handle, caption, step=step, duration=duration)


def sensor(selector, channel: str, caption: str, at: float) -> Action:
    """Click a sensor on a head map, to show or hide its channel."""
    from mne_rt.viz._sensor_selector import head_xy

    def where(window, _frac=0.0):
        from qtpy.QtCore import QPointF

        sel = _resolve(selector, window)
        xn, yn = sel._positions[sel._ch_names.index(channel)]
        scene = sel.getPlotItem().vb.mapViewToScene(QPointF(*head_xy(xn, yn)))
        return sel.mapTo(window, sel.mapFromScene(scene))

    return Action(at, where, caption, do=lambda w: _resolve(selector, w).toggle(channel))


def settle(app, seconds: float = 0.3) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


# The data


def sample_raw(projection: bool = False):
    """MNE's sample recording: its EEG, filtered, from its first stimulus.

    Average-referenced, as a projector for the inverse (``projection=True``).
    """
    import mne

    path = mne.datasets.sample.data_path(download=False) / "MEG" / "sample"
    raw = mne.io.read_raw_fif(path / "sample_audvis_raw.fif", verbose=False)
    events = mne.find_events(raw, stim_channel="STI 014", verbose=False)
    raw.crop(tmin=raw.times[events[0, 0] - raw.first_samp] - 2.0, tmax=None)
    raw.pick(["eeg", "stim"]).load_data(verbose=False)
    raw.info["bads"] = []
    raw.filter(1.0, 40.0, picks="eeg", verbose=False)
    raw.set_eeg_reference(projection=projection, verbose=False)
    return raw


EVENT_ID = {"auditory": 1, "visual": 3}


def sample_epochs(raw):
    import mne

    events = mne.find_events(raw, stim_channel="STI 014", verbose=False)
    epochs = mne.Epochs(
        raw, events, EVENT_ID, tmin=-0.2, tmax=0.5, baseline=(None, 0), picks="eeg",
        preload=True, verbose=False,
    ).decimate(4, verbose=False)  # fmt: skip
    conds = [{v: k for k, v in EVENT_ID.items()}[c] for c in epochs.events[:, 2]]
    return epochs, conds


def nearest(info, targets):
    """The EEG channels nearest to these 10-20 positions."""
    from mne_rt._montage import make_standard_montage

    pos = make_standard_montage("standard_1020").get_positions()["ch_pos"]
    locs = np.array([ch["loc"][:3] for ch in info["chs"]])
    return [
        info["ch_names"][int(np.argmin(np.linalg.norm(locs - pos[t], axis=1)))] for t in targets
    ]


# The viewers


def record_raw(app, path):
    from mne_rt.viz import RawPlot

    raw = sample_raw().pick("eeg")
    data, sf = raw.get_data(), raw.info["sfreq"]
    w = RawPlot(raw.ch_names, sfreq=sf, info=raw.info, time_window=10.0)
    w.resize(1440, 810)
    w.show()
    settle(app)
    pre = FPS * 10  # the 10 s window full from the start
    sel = w._selector
    picks = nearest(raw.info, ["Fz", "Cz", "Pz", "Oz"])
    actions = [
        click(find(w, "QPushButton", "×2"), "×2: 200 µV per row", 3),
        click(find(w, "QPushButton", "÷2"), "÷2: back to 100 µV per row", 6.5),
        choose(w._cmb_tw, "5 s", "Time window: 5 s", 10),
        click(find(w, "QPushButton", "None"), "Hide every channel", 14),
        sensor(sel, picks[0], "Click a sensor to show its channel", 17),
        sensor(sel, picks[1], "…another", 19),
        sensor(sel, picks[2], "…and another", 21),
        sensor(sel, picks[3], "…and another", 23),
        click(find(w, "QPushButton", "All"), "All channels again", 27),
        choose(w._cmb_filter, "Band-pass", "Filter: band-pass", 31),
        click(find(w, "QPushButton", "Apply filter"), "Applied to the live signal", 34),
        choose(w._cmb_tw, "10 s", "Time window: 10 s", 37.5),
    ]
    rec, step, i = Recorder(app, w, path, skip=pre, actions=actions), sf / FPS, 0.0
    for _ in range(pre + FPS * SECONDS):
        a, i = int(i), i + step
        w.push(data[:, a : int(i)])
        w._flush_data_queue()
        rec.frame()
    rec.close()
    w.close()


def record_epoch(app, path):
    from mne_rt.viz import EpochPlot

    raw = sample_raw()
    sf, stim = raw.info["sfreq"], raw.get_data(picks="STI 014")[0]
    eeg = raw.copy().pick("eeg")
    data = eeg.get_data()
    w = EpochPlot(eeg.ch_names, sfreq=sf, tmin=-0.2, tmax=0.5, event_id=EVENT_ID, time_window=10.0)
    w.resize(1440, 810)
    w.show()
    settle(app)
    pre = FPS * 10

    def epoch(k):
        """The k-th epoch shown, from the right: its id and the middle of its span."""
        from qtpy.QtCore import QPointF

        spans = sorted(w._visible_epoch_spans, key=lambda s: -s[1])
        eid, lo, hi = spans[min(k, len(spans) - 1)]
        vb = w._pi.getViewBox()
        y = float(np.mean(vb.viewRange()[1]))
        point = w._glw.mapFromScene(vb.mapViewToScene(QPointF((lo + hi) / 2, y)))
        return eid, w._glw.mapTo(w, point)

    def mark(k, caption, at):
        return Action(at, lambda _w, _f=0.0: epoch(k)[1], caption,
                      do=lambda _w: w._toggle_bad_epoch(epoch(k)[0]))  # fmt: skip

    actions = [
        mark(2, "Click an epoch: marked bad", 3),
        mark(4, "And another", 6.5),
        click(w._btn_undo_bad, "Undo (Ctrl+Z)", 10),
        choose(w._cmb_tw, "5 s", "Time window: 5 s", 14),
        enter(w._tmax_spin, 0.8, "Epoch end: 0.8 s", 18),
        click(find(w, "QPushButton", "Apply"), "Applied to the epochs", 20.5),
        click(find(w, "QCheckBox", "Show epoch region"), "Epoch shading off", 24.5),
        click(find(w, "QCheckBox", "Show epoch region"), "…and on", 28),
        click(find(w, "QPushButton", "×2"), "×2: 200 µV per row", 32),
        choose(w._cmb_tw, "10 s", "Time window: 10 s", 36),
    ]
    rec, step, i = Recorder(app, w, path, skip=pre, actions=actions), sf / FPS, 0.0
    onsets = np.flatnonzero(np.diff(stim, prepend=0) > 0)
    for frame in range(pre + FPS * SECONDS):
        a, i = int(i), i + step
        b = int(i)
        for onset in onsets[(onsets >= a) & (onsets < b)]:
            code = int(stim[onset])
            w.push(data[:, a:onset])
            if code in EVENT_ID.values():
                w.push_trigger(code)
            a = onset
        w.push(data[:, a:b])
        w._process_pending()
        rec.frame()
    rec.close()
    w.close()


def _band_power(x, sf, lo, hi):
    spec = np.abs(np.fft.rfft(x * np.hanning(x.shape[-1]), axis=-1)) ** 2
    f = np.fft.rfftfreq(x.shape[-1], 1 / sf)
    return spec[..., (f >= lo) & (f <= hi)].mean(-1)


def record_nf(app, path):
    from mne_rt.combiners import WeightedSumCombiner
    from mne_rt.viz import NFPlot

    raw = sample_raw().pick("eeg")
    sf = raw.info["sfreq"]
    occ = [raw.ch_names.index(c) for c in nearest(raw.info, ["O1", "Oz", "O2", "P3", "Pz", "P4"])]
    left, right = (raw.ch_names.index(c) for c in nearest(raw.info, ["C3", "C4"]))
    data, win, hop = raw.get_data(), int(sf), int(sf / 2)
    power, lat = [], []
    for s in range(0, data.shape[1] - win, hop):
        seg = data[:, s : s + win]
        power.append(_band_power(seg[occ], sf, 8, 12).mean())
        pl, pr = _band_power(seg[[left, right]], sf, 8, 12)
        lat.append((pl - pr) / (pl + pr))
    # z-scored against the first 20 windows, as record_main's baseline would
    z = lambda v: (np.array(v) - np.mean(v[:20])) / np.std(v[:20])  # noqa: E731
    power, lat = z(power), z(lat)
    comb = WeightedSumCombiner(weights={"sensor_power": 0.7, "laterality": 0.3})
    mods = ["sensor_power", "laterality", "combined"]
    w = NFPlot(mods, dict.fromkeys(mods, 1.0), sfreq=FPS, time_window=20.0, combined="combined")
    w.resize(1440, 810)
    w.show()
    settle(app)
    pre = FPS * 20  # the 20 s window full from the start
    actions = [
        click(find(w, "QPushButton", "+", nth=2), "Combined row: scale ×2", 3),
        click(find(w, "QPushButton", "−", nth=2), "…and back", 6.5),
        click(find(w, "QCheckBox", "Show combiner parts"), "Hide the combiner's parts", 10),
        click(find(w, "QCheckBox", "Show combiner parts"), "Show what drives the feedback", 14),
        click(find(w, "QCheckBox", "Show reward zones"), "Reward zones off", 18),
        click(find(w, "QCheckBox", "Show reward zones"), "…and on", 21.5),
        click(find(w, "QCheckBox", "Show threshold"), "Threshold line off", 25),
        click(find(w, "QCheckBox", "Show threshold"), "…and on", 28.5),
        choose(w._cmb_tw, "10 s", "Time window: 10 s", 32),
        click(find(w, "QPushButton", "⤢  Auto-range"), "Auto-range", 36),
    ]
    rec = Recorder(app, w, path, skip=pre, actions=actions)
    for frame in range(pre + FPS * SECONDS):
        t = frame / FPS / 0.5 + 20  # windows, every half second, after the baseline
        k = min(int(t), len(power) - 2)
        a = t - k
        vals = {
            "sensor_power": (1 - a) * power[k] + a * power[k + 1],
            "laterality": (1 - a) * lat[k] + a * lat[k + 1],
        }
        out = comb.combine(vals)
        parts = comb.contributions(vals)
        thr = 0.5
        w.push(
            [vals["sensor_power"], vals["laterality"], out],
            thresholds=[None, None, thr],
            rewards=[None, None, out > thr],
            parts=[parts["sensor_power"], parts["laterality"]],
        )
        rec.frame()
    rec.close()
    w.close()


def _erp(app, path, make, size=(1440, 900), every=0.4, compute_wait=False, actions=None):
    raw = sample_raw()
    epochs, conds = sample_epochs(raw)
    data = epochs.get_data()
    w = make(epochs)
    w.resize(*size)
    w.show()
    settle(app, 1.0)
    rec, n = Recorder(app, w, path, actions=actions(w, epochs) if actions else ()), 0
    for frame in range(FPS * SECONDS):
        due = min(len(conds), 1 + int(frame / FPS / every))
        if due != n:
            n = due
            w.update(data[:n], conds[:n])
            if compute_wait:  # TFRPlot computes in a thread: wait for it
                end = time.monotonic() + 30
                while w._computing or w._dirty:
                    if time.monotonic() > end:  # the frames would show an older map
                        raise RuntimeError("TFRPlot did not finish computing in 30 s.")
                    app.processEvents()
                    time.sleep(0.005)
        rec.frame()
    rec.close()
    w.close()


def _erp_kw(epochs):
    return dict(
        ch_names=epochs.ch_names,
        sfreq=epochs.info["sfreq"],
        tmin=epochs.tmin,
        tmax=epochs.tmax,
        event_id=EVENT_ID,
        info=epochs.info,
    )


def record_butterfly(app, path):
    from mne_rt.viz import ButterflyPlot

    _erp(
        app, path, lambda ep: ButterflyPlot(**_erp_kw(ep)),
        actions=lambda w, ep: [
            click(w._cond_checks["visual"], "Hide the visual condition", 3),
            click(w._cond_checks["visual"], "Show it again", 6.5),
            slide(w._scale_sl, 15, "Y scale ×3", 10),
            click(find(w, "QPushButton", "Auto scale"), "Auto scale", 14),
            slide(w._xstart_sl, 0, "Time window from 0 ms", 18),
            slide(w._xend_sl, 300, "…to 300 ms", 22),
            slide(w._lw_sl, 5, "Thicker lines", 26),
            click(w._grid_chk, "Grid lines", 30),
            click(w._bl_chk, "Baseline line off", 33.5),
            slide(w._xstart_sl, -199, "The whole epoch again", 36.5),
        ],
    )  # fmt: skip


def record_compare(app, path):
    from mne_rt.viz import CompareEvoked

    _erp(
        app, path,
        lambda ep: CompareEvoked(**_erp_kw(ep), channels=nearest(ep.info, ["Fz", "Cz", "Pz"])),
        actions=lambda w, ep: [
            sensor(w._selector, nearest(ep.info, ["Oz"])[0], "Click a sensor: add its channel", 3),
            sensor(w._selector, w._disp_channels[0], "…or remove one", 7),
            click(w._sem_chk, "SEM shading off", 11),
            click(w._peak_chk, "Peak markers off", 15),
            click(w._sem_chk, "SEM shading on", 19),
            click(w._cond_checks["auditory"], "Hide the auditory condition", 23),
            click(w._cond_checks["auditory"], "Show it again", 26.5),
            slide(w._scale_sl, 15, "Y scale ×3", 30),
            click(find(w, "QPushButton", "Auto scale"), "Auto scale", 34),
            click(w._peak_chk, "Peak markers on", 37),
        ],
    )  # fmt: skip


def record_topo(app, path):
    from mne_rt.viz import TopoPlot

    _erp(
        app, path, lambda ep: TopoPlot(**_erp_kw(ep)),
        actions=lambda w, ep: [
            click(w._bg_swatches[-1], "Light background", 3),
            click(w._bg_swatches[0], "Dark background", 6.5),
            click(w._sem_chk, "±1 SEM shading", 10),
            click(w._labels_chk, "Channel labels off", 14),
            click(w._zl_chk, "Stimulus line off", 17.5),
            slide(w._scale_sl, 12, "Y scale ×2.4", 21),
            slide(w._smooth_sl, 20, "Smoothing on", 25),
            choose(w._reref_cb, "Average reference", "Re-reference: average", 29),
            click(w._cond_checks["visual"], "Hide the visual condition", 33),
            click(find(w, "QPushButton", "Auto scale"), "Auto scale", 36.5),
        ],
    )  # fmt: skip


def record_tfr(app, path):
    from mne_rt.viz import TFRPlot

    _erp(
        app, path,
        lambda ep: TFRPlot(
            **_erp_kw(ep), channels=nearest(ep.info, ["Cz", "Oz"]), freqs=np.arange(4.0, 30.0, 1.0)
        ),
        every=0.6, compute_wait=True,
        actions=lambda w, ep: [
            sensor(w._selector, nearest(ep.info, ["Pz"])[0], "Click a sensor: add its channel", 3),
            choose(w._cmap_combo, "Viridis", "Colormap: Viridis", 7.5),
            choose(w._mode_combo, "Evoked (phase-locked)", "Mode: evoked (phase-locked)", 11.5),
            choose(w._norm_combo, "Raw power (µV²/Hz)", "Raw power, no baseline", 16),
            choose(w._norm_combo, "dB change (baseline)", "dB change from baseline", 20),
            slide(w._fstart_sl, 8, "Frequencies from 8 Hz", 24),
            click(w._auto_lvl_chk, "Colour limits by hand", 28.5),
            enter(w._vmax_spin, 2.0, "vmax 2 dB", 30.5),
            enter(w._vmin_spin, -2.0, "vmin -2 dB", 32.5),
            choose(w._cmap_combo, "Hot", "Colormap: Hot", 36.5),
        ],
    )  # fmt: skip


def record_topomap(app, path):
    from mne_rt.viz import TopomapPlot

    raw = sample_raw().pick("eeg")
    data, sf = raw.get_data(), raw.info["sfreq"]
    w = TopomapPlot(raw.info, sf)
    w.resize(1440, 600)
    w.show()
    settle(app)
    from qtpy.QtWidgets import QCheckBox

    delta = next(c for c in w.findChildren(QCheckBox) if "1–4" in c.text())
    actions = [
        choose(w._cmb_cmap, "viridis", "Colormap: viridis", 3),
        enter(w._spn_contours, 0, "No contour lines", 7),
        enter(w._spn_contours, 8, "Eight contour lines", 10.5),
        click(find(w, "QCheckBox", "Show sensors"), "Sensors off", 14),
        click(find(w, "QCheckBox", "Show sensors"), "…and on", 17),
        click(delta, "Hide the delta band", 20.5),
        enter(w._custom_flo, 15.0, "A band of your own: from 15 Hz", 24),
        enter(w._custom_fhi, 20.0, "…to 20 Hz", 26.5),
        click(find(w, "QPushButton", "Add"), "Add it", 29),
        click(find(w, "QPushButton", "🔒  Freeze clim"), "Freeze the colour limits", 33),
        choose(w._cmb_cmap, "RdBu_r", "Colormap: RdBu_r", 37),
    ]
    rec, win = Recorder(app, w, path, actions=actions), int(2 * sf)
    for frame in range(FPS * SECONDS):
        if frame % 6 == 0:  # 5 times a second, as record_main does
            end = int(win + frame / FPS * sf)
            w.push(data[:, end - win : end])
            w._canvas.draw()
        rec.frame()
    rec.close()
    w.close()


def record_connectivity(app, path):
    """A few pairs on the head, then the same on the atlas's ROI circle."""
    import mne

    from mne_rt._montage import make_standard_montage
    from mne_rt.viz import ConnectivityPlot

    names = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8",
             "P7", "P3", "Pz", "P4", "P8", "O1", "Oz", "O2"]  # fmt: skip
    info = mne.create_info(names, 250.0, "eeg")
    info.set_montage(make_standard_montage("standard_1020"))
    fs_dir = mne.datasets.fetch_fsaverage(verbose=False).parent
    atlas = [lab.name for lab in mne.read_labels_from_annot(
        "fsaverage", "aparc", subjects_dir=fs_dir, verbose=False) if "unknown" not in lab.name]  # fmt: skip
    rois = ["Broca", "Wernicke", *atlas]  # two of the study's own ROIs, then the atlas
    sensor_pairs = [("F7", "T7"), ("C3", "C4"), ("O1", "O2")]
    roi_pairs = [("Broca", "Wernicke"), ("transversetemporal-lh", "transversetemporal-rh"),
                 ("superiortemporal-lh", "superiortemporal-rh")]  # fmt: skip
    rng = np.random.default_rng(0)

    def snap(t, k, labels, space, nodes):
        slow = 0.45 * np.sin(2 * np.pi * t / 25 + np.array([0.0, 2.0, 4.0]) + k)
        edges = slow * np.array([1.0, 0.5, 0.35]) + 0.04 * rng.standard_normal(3)
        edges[1] -= 0.25
        snap = dict(time=t, value=float(edges.mean()), edges=edges, labels=labels,
                    metric="imcoh", signed=True, space=space, nodes=nodes)  # fmt: skip
        if space == "source":
            snap["sides"] = {"Broca": -1, "Wernicke": -1}  # left hemisphere
        return snap

    w = ConnectivityPlot(ch_names=names, info=info, history=30.0, rate=2.0)
    w.resize(1440, 720)
    w.show()
    settle(app)
    pre = FPS * 30  # the 30 s trend full from the start
    actions = [
        click(lambda _: w._pair_checks[1], "Hide one pair", 3),
        click(lambda _: w._pair_checks[1], "Show it again", 6.5),
        click(w._chk_value, "Modality value off", 10),
        choose(w._cmb_window, "10 s", "Time window: 10 s", 14),
        choose(w._cmb_mod, "source_connectivity@theta", "Another modality: ROI pairs", 18),
        click(lambda _: w._pair_checks[0], "Hide Broca – Wernicke", 23),
        click(w._chk_names, "Region names off", 27),
        click(w._chk_names, "…and on", 30.5),
        click(lambda _: w._pair_checks[0], "Broca – Wernicke again", 34),
        choose(w._cmb_window, "30 s", "Time window: 30 s", 37),
    ]
    rec = Recorder(app, w, path, skip=pre, actions=actions)
    for frame in range(pre + FPS * SECONDS):
        t = frame / FPS
        if frame % (FPS // 2) == 0:  # a window every half second
            w.push({
                "sensor_connectivity@alpha": snap(t, 0, sensor_pairs, "sensor", None),
                "source_connectivity@theta": snap(t, 1, roi_pairs, "source", rois),
            })  # fmt: skip
        app.processEvents()
        rec.frame()
    rec.close()
    w.close()


def record_brain(app, path):
    """On screen: VTK does not render under Qt's offscreen platform on macOS."""
    import mne

    from mne_rt.viz import BrainPlot

    raw = sample_raw(projection=True).pick("eeg").filter(8.0, 12.0, verbose=False)
    sample = mne.datasets.sample.data_path(download=False)
    inv = mne.minimum_norm.read_inverse_operator(
        sample / "MEG" / "sample" / "sample_audvis-eeg-oct-6-eeg-inv.fif", verbose=False
    )
    fs_dir = mne.datasets.fetch_fsaverage(verbose=False).parent
    sf = raw.info["sfreq"]
    stc = mne.minimum_norm.apply_inverse_raw(
        raw, inv, lambda2=1 / 9, method="dSPM", start=0, stop=int((SECONDS + 2) * sf),
        verbose=False,
    )  # fmt: skip
    morph = mne.compute_source_morph(
        stc, "sample", "fsaverage", subjects_dir=sample / "subjects", spacing=5, verbose=False
    )
    power = morph.apply(stc).data ** 2  # (2 * 10242, n_times), alpha power
    hop, half = int(sf / FPS), int(sf / 2)
    # What each frame shows: half a second's mean alpha power. Scaled by
    # those frames, not by single samples, whose tail (blinks) left it dim.
    shown = np.stack([
        power[:, f * hop : f * hop + half].mean(1) for f in range(FPS * SECONDS)
    ]).astype(np.float32)  # fmt: skip
    shown /= np.percentile(shown, 99)
    w = BrainPlot(subjects_fs_dir=fs_dir, window_size=(1440, 900), clim=(0.0, 1.0))
    win = w.plotter.app_window
    win.resize(1440, 900)
    settle(app, 2.0)

    def grab():
        # The window, with its 3-D view pasted in: Qt's grab leaves it black.
        from qtpy.QtCore import QPoint
        from qtpy.QtGui import QImage, QPainter

        img = win.grab().toImage()
        shot = np.ascontiguousarray(w.plotter.screenshot(return_img=True))
        view = QImage(shot.data, shot.shape[1], shot.shape[0], shot.strides[0],
                      QImage.Format.Format_RGB888)  # fmt: skip
        # In device pixels, as the grab: drawn at its logical size.
        view.setDevicePixelRatio(shot.shape[1] / w.plotter.interactor.width())
        p = QPainter(img)
        p.drawImage(w.plotter.interactor.mapTo(win, QPoint(0, 0)), view)
        p.end()
        return img

    def rotate(at, degrees, caption, duration=2.5):
        """Drag across the view: the brain turns with the pointer."""
        view = w.plotter.interactor
        start = {}

        def where(window, frac):
            from qtpy.QtCore import QPoint

            c = view.mapTo(window, view.rect().center())
            return QPoint(c.x() - 220 + int(440 * frac), c.y() + int(40 * np.sin(np.pi * frac)))

        def step(_window, frac):
            cam = w.plotter.camera
            start.setdefault("az", cam.azimuth)
            cam.azimuth = start["az"] + degrees * frac
            w.plotter.render()

        return Action(at, where, caption, step=step, duration=duration)

    actions = [
        rotate(2, 160, "Drag to turn the brain"),
        choose(combo_with(win, "pial"), "pial", "Surface: pial", 6.5),
        choose(combo_with(win, "pial"), "white", "Surface: white matter", 9.5),
        choose(combo_with(win, "pial"), "inflated", "Surface: inflated", 12.5),
        click(find(win, "QPushButton", "D"), "Dorsal view", 15.5),
        click(find(win, "QCheckBox", "Right"), "Activity off on the right hemisphere", 18.5),
        click(find(win, "QCheckBox", "Right"), "…and on again", 21),
        click(find(win, "QPushButton", "L"), "Left lateral view", 23.5),
        choose(combo_with(win, "viridis"), "viridis", "Colormap: viridis", 26),
        slide(slider_in(win, "Opacity"), 100, "Opacity: opaque", 29),
        choose(w._parc_combo, "aparc  (Desikan)", "Parcellation: Desikan atlas", 32),
        rotate(35.5, -120, "Turn it again", duration=3.0),
    ]
    rec = Recorder(app, win, path, grab=grab, actions=actions)
    for vals in shown:
        w.update_from_arrays(vals[:10242], vals[10242:])
        rec.frame()
    rec.close()
    w.plotter.close()


RECORDERS = {
    "RawPlot": record_raw,
    "EpochPlot": record_epoch,
    "NFPlot": record_nf,
    "ButterflyPlot": record_butterfly,
    "CompareEvoked": record_compare,
    "TopoPlot": record_topo,
    "TopomapPlot": record_topomap,
    "TFRPlot": record_tfr,
    "ConnectivityPlot": record_connectivity,
    "BrainPlot": record_brain,
}


def main() -> None:
    global SECONDS
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("viewers", nargs="*", help=f"all by default: {', '.join(VIEWERS)}")
    parser.add_argument("--suffix", default="", help="appended to each file name")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--seconds", type=int, default=SECONDS, help="each video's length")
    args = parser.parse_args()
    SECONDS = args.seconds
    args.viewers = args.viewers or VIEWERS
    unknown = sorted(set(args.viewers) - set(VIEWERS))
    if unknown:  # not argparse's choices: with nargs="*" it refuses an empty list
        parser.error(f"unknown viewers {unknown}; choose from {VIEWERS}")
    offscreen = [v for v in args.viewers if v != "BrainPlot"]
    on_screen = [v for v in args.viewers if v == "BrainPlot"]
    # Qt's platform is chosen once per process: BrainPlot runs in its own.
    if offscreen and on_screen:
        for group in (offscreen, on_screen):
            cmd = [sys.executable, __file__, *group, f"--suffix={args.suffix}",
                   f"--out={args.out}", f"--seconds={args.seconds}"]  # fmt: skip
            subprocess.run(cmd, check=True)
        return
    if offscreen:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"
    else:  # BrainPlot alone: on screen, whatever the shell set
        os.environ.pop("QT_QPA_PLATFORM", None)
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.viewers:
        print(f"{name} ...")
        RECORDERS[name](app, args.out / f"{name}{args.suffix}.mp4")


if __name__ == "__main__":
    main()
