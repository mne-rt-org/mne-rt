"""Constants and helpers shared by the viewer tests."""

from __future__ import annotations

import numpy as np

from mne_rt._montage import make_standard_montage

SFREQ = 256.0


TMIN = -0.1


TMAX = 0.4


N_TIMES = int((TMAX - TMIN) * SFREQ) + 1  # 129


CH_NAMES = [f"EEG{i:03d}" for i in range(1, 9)]  # 8 synthetic channels


N_CH = len(CH_NAMES)


EVENT_ID = {"left": 1, "right": 2}


# 10-20 channel names for tests that need a real montage (e.g. TopomapPlot)
TOPO_CH_NAMES = ["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4"]


N_TOPO = len(TOPO_CH_NAMES)


def _make_epochs(n: int, seed: int = 42) -> tuple[np.ndarray, list[str]]:
    """Return (data, conditions) with ``n`` epochs split evenly.

    The same ``seed`` gives the same data; pass another for different data.
    """
    # Its own generator: data that depends on which tests ran before is how a
    # failure reproduces in the full suite but not alone.
    rng = np.random.default_rng(seed)
    data = rng.standard_normal((n, N_CH, N_TIMES)).astype(np.float32) * 1e-6
    half = n // 2
    conds = ["left"] * half + ["right"] * (n - half)
    return data, conds


NF_MODALITIES = ["sensor_power", "erd_ers"]


NF_SCALES = {"sensor_power": 1e-12, "erd_ers": 1.0}


def _reward_visible(w, i):
    """Whether any pooled reward-span region is currently shown for modality ``i``."""
    return any(r.isVisible() for r in w._reward_regions[i])


def _selector(**kw):
    from mne_rt.viz._sensor_selector import SensorSelector, sensor_positions

    return SensorSelector(TOPO_CH_NAMES, sensor_positions(TOPO_CH_NAMES), **kw)


def _bad_p3_info():
    import mne

    names = "P3 C3 F3 Fz F4 C4 P4 Cz Pz Fp1 Fp2 T3 T5 O1 O2 F7 F8 T6 T4".split()
    info = mne.create_info(names, SFREQ, "eeg")
    info.set_montage(make_standard_montage("colin27_1020"))
    info["bads"] = ["P3"]
    return info


class _Click:
    """Just enough of a pyqtgraph click event for mouseClickEvent."""

    def __init__(self, button, pos):
        self._button, self._pos, self.accepted = button, pos, False

    def button(self):
        return self._button

    def pos(self):
        return self._pos

    def accept(self):
        self.accepted = True

    def ignore(self):
        pass


# Every top-level widget already closed: its C++ pointer, and a weak reference
# to its wrapper. Module-level because the widgets outlive their tests.
_TORN_DOWN: dict = {}


def _qt_handle(widget):
    """The C++ pointer, a stable identity for a Qt object (PyQt6, PySide6).

    ``id()`` only as a last resort: a widget whose wrapper was collected gets a
    new one from ``topLevelWidgets()``, and CPython reuses freed addresses.
    """
    try:  # PyQt6
        from PyQt6 import sip

        return sip.unwrapinstance(widget)
    except Exception:
        try:  # PySide6
            import shiboken6

            return shiboken6.getCppPointer(widget)[0]
        except Exception:  # unknown binding: degrade to per-wrapper identity
            return id(widget)


def tear_down_widgets(app) -> None:
    """Close the top-level widgets a test left, collect, and drain the events.

    Close only, never ``deleteLater()``: these widgets belong to Python, which
    deletes them when it collects them. ``deleteLater()`` asked Qt to delete
    them a second time, at the next event loop: ``processEvents()`` does not
    run those deletions, so they waited for the first ``exec()``, a later
    test's ``record_main`` session, which crashed. That is why viewer tests
    once had to run after the session tests.

    Collecting before draining matters too: draining first let the event loop
    deliver events to a widget the collector was freeing (exit 134 on CI).
    Each widget is closed once, by C++ pointer: pyqtgraph's context menus are
    never freed, and closing them again every test made teardown quadratic.
    """
    import gc
    import weakref

    from qtpy.QtWidgets import QApplication

    for widget in QApplication.topLevelWidgets():
        handle = _qt_handle(widget)
        seen = _TORN_DOWN.get(handle)
        # The same widget only if it is the same live wrapper: a widget made
        # later can get a freed one's address. (Not by its `destroyed` signal:
        # a Python slot run while the collector frees the widget segfaults.)
        if seen is None or seen() is not widget:
            _TORN_DOWN[handle] = weakref.ref(widget)
            widget.close()
    gc.collect()
    app.processEvents()


T0 = 1000.0  # the stream's clock at the first window's onset


def _session(n=20, hop=0.5, winsize=1.0, raw_t0=T0, markers=True):
    """A saved session's payload: windows every ``hop`` s from ``T0``."""
    onset = [k * hop for k in range(n)]
    payload = {
        "meta": {
            "modalities": ["sensor_power"],
            "winsize_s": winsize,
            "t0_lsl": T0,
            "raw_t0_lsl": raw_t0,
        },
        "data": {
            "sensor_power": [float(k) for k in range(n)],
            "reward_sensor_power": [k % 4 == 0 for k in range(n)],
        },
        "windows": {
            "onset": onset,
            "duration": [winsize] * n,
            "condition": ["rest"] * (n // 2) + ["task"] * (n - n // 2),
            "paused": [int(k == 5) for k in range(n)],
        },
    }
    if markers:
        payload["markers"] = {"onset_lsl": [T0 + 2.0, T0 + 6.0], "code": [1, 2]}
        payload["operator"] = {
            "onset_lsl": [T0 + 3.0, T0 + 4.0],
            "kind": ["mark", "pause"],
            "text": ["blink", ""],
        }
    return payload
