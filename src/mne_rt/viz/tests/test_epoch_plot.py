"""EpochPlot: scrolling raw signal with epoch overlays."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
import pytest

from mne_rt.viz.tests._helpers import CH_NAMES, N_CH, SFREQ

pytestmark = pytest.mark.usefixtures("_destroy_widgets")
_SEED = 42
RNG = np.random.default_rng(_SEED)


@pytest.fixture(autouse=True)
def _fresh_rng():
    """Each test draws from a generator of its own, seeded the same, so its
    data does not depend on which tests ran before it."""
    global RNG
    RNG = np.random.default_rng(_SEED)


class TestEpochPlot:
    def test_construct(self, qt_app):
        from mne_rt.viz.epoch_plot import EpochPlot

        w = EpochPlot(CH_NAMES, sfreq=SFREQ, tmin=-0.1, tmax=0.5)
        assert w._n_ch == N_CH
        assert w._sfreq == SFREQ
        assert w._tmin == -0.1
        assert w._tmax == 0.5
        assert w._buf.shape == (N_CH, int(SFREQ * 10.0))
        w.close()

    def test_push_fills_buffer(self, qt_app):
        from mne_rt.viz.epoch_plot import EpochPlot

        w = EpochPlot(CH_NAMES, sfreq=SFREQ, time_window=5.0)
        data = RNG.standard_normal((N_CH, 100)).astype(np.float32) * 1e-6
        w.push(data)
        w._process_pending()  # drain queue synchronously (timer-based in production)
        assert np.any(w._buf != 0.0)
        assert w._total_pushed == 100
        w.close()

    def test_push_respects_pause(self, qt_app):
        from mne_rt.viz.epoch_plot import EpochPlot

        w = EpochPlot(CH_NAMES, sfreq=SFREQ)
        w._paused = True
        data = RNG.standard_normal((N_CH, 50)).astype(np.float32) * 1e-6
        w.push(data)
        assert not np.any(w._buf != 0.0)
        assert w._total_pushed == 0
        w.close()

    def test_push_trigger_adds_entry(self, qt_app):
        from mne_rt.viz.epoch_plot import EpochPlot

        w = EpochPlot(CH_NAMES, sfreq=SFREQ, event_id={"stim": 1})
        data = RNG.standard_normal((N_CH, 64)).astype(np.float32) * 1e-6
        w.push(data)
        w.push_trigger(code=1)
        w._process_pending()  # drain queue synchronously
        assert len(w._triggers) == 1
        trig_abs, trig_code, epoch_id = w._triggers[0]
        assert trig_abs == 64
        assert trig_code == 1
        assert epoch_id == 0
        w.close()

    def test_apply_epoch_window(self, qt_app):
        from mne_rt.viz.epoch_plot import EpochPlot

        w = EpochPlot(CH_NAMES, sfreq=SFREQ)
        w._tmin_spin.setValue(-0.2)
        w._tmax_spin.setValue(0.8)
        w._apply_epoch_window()
        assert w._tmin == -0.2
        assert w._tmax == 0.8
        w.close()

    def test_clear_triggers(self, qt_app):
        from mne_rt.viz.epoch_plot import EpochPlot

        w = EpochPlot(CH_NAMES, sfreq=SFREQ)
        data = RNG.standard_normal((N_CH, 32)).astype(np.float32) * 1e-6
        w.push(data)
        w.push_trigger(1)
        w.push_trigger(2)
        w._process_pending()  # drain queue so triggers land in _triggers
        assert len(w._triggers) == 2
        w._clear_triggers()
        assert len(w._triggers) == 0
        w.close()

    def test_epoch_ids_increment_and_survive_clear_triggers(self, qt_app):
        from mne_rt.viz.epoch_plot import EpochPlot

        w = EpochPlot(CH_NAMES, sfreq=SFREQ)
        w.push_trigger(1)
        w.push_trigger(1)
        w._process_pending()
        ids = [t[2] for t in w._triggers]
        assert ids == [0, 1]
        # next_epoch_id keeps counting monotonically even after clearing
        # the (now orphaned) trigger records.
        w._clear_triggers()
        w.push_trigger(1)
        w._process_pending()
        assert w._triggers[0][2] == 2
        w.close()

    def test_toggle_bad_epoch_marks_and_unmarks(self, qt_app):
        from mne_rt.viz.epoch_plot import EpochPlot

        w = EpochPlot(CH_NAMES, sfreq=SFREQ)
        w.push_trigger(1)
        w._process_pending()
        assert w.bad_epoch_ids == []
        assert not w.is_epoch_bad(0)

        w._toggle_bad_epoch(0)
        assert w.bad_epoch_ids == [0]
        assert w.is_epoch_bad(0)

        w._toggle_bad_epoch(0)
        assert w.bad_epoch_ids == []
        assert not w.is_epoch_bad(0)
        w.close()

    def test_bad_epoch_renders_in_red(self, qt_app):
        from mne_rt.viz.epoch_plot import EpochPlot

        w = EpochPlot(CH_NAMES, sfreq=SFREQ, time_window=5.0)
        w.push_trigger(1)
        w._process_pending()
        assert len(w._visible_epoch_spans) == 1
        assert w._visible_epoch_spans[0][0] == 0

        w._toggle_bad_epoch(0)
        # After marking bad, the trigger line for epoch 0 is drawn in the
        # dedicated bad-epoch red, not the default event-code colour.
        trig_lines = [
            item
            for item in w._epoch_overlay_items
            if isinstance(item, pg.InfiniteLine) and item.angle == 90
        ]
        assert any(line.pen.color().name() == w._BAD_EPOCH_COLOR for line in trig_lines)
        w.close()

    def test_epoch_id_at_hit_tests_visible_spans(self, qt_app):
        from mne_rt.viz.epoch_plot import EpochPlot

        w = EpochPlot(CH_NAMES, sfreq=SFREQ, tmin=-0.1, tmax=0.5, time_window=5.0)
        # Trigger fired "now" (at the right edge); pushing data afterwards
        # scrolls it left to the middle of the visible window, at x0 = 2.5 s.
        w.push_trigger(1)
        n_shift = int(2.5 * SFREQ)
        data = RNG.standard_normal((N_CH, n_shift)).astype(np.float32) * 1e-6
        w.push(data)
        w._process_pending()
        assert w._visible_epoch_spans[0] == (0, pytest.approx(2.4), pytest.approx(3.0))
        assert w._epoch_id_at(2.7) == 0
        assert w._epoch_id_at(4.9) is None
        w.close()

    def test_clear_bad_epochs_resets_marks_but_keeps_triggers(self, qt_app):
        from mne_rt.viz.epoch_plot import EpochPlot

        w = EpochPlot(CH_NAMES, sfreq=SFREQ)
        w.push_trigger(1)
        w.push_trigger(1)
        w._process_pending()
        w._toggle_bad_epoch(0)
        w._toggle_bad_epoch(1)
        assert w.bad_epoch_ids == [0, 1]

        w._clear_bad_epochs()
        assert w.bad_epoch_ids == []
        assert len(w._triggers) == 2
        w.close()


def test_epoch_clear_removes_the_trigger_overlays(qt_app):
    from mne_rt.viz.epoch_plot import EpochPlot

    w = EpochPlot(CH_NAMES, sfreq=SFREQ)
    w.push(np.zeros((N_CH, int(SFREQ))))
    w.push_trigger(1)
    w.push(np.zeros((N_CH, int(SFREQ))))
    w._process_pending()
    drawn = list(w._epoch_overlay_items)
    assert drawn
    w._clear()
    assert not any(item in w._pi.items for item in drawn)
    w.close()


def test_epoch_triggers_are_dropped_while_paused(qt_app):
    """Their data is dropped while paused, so they piled up at one stale index."""
    from mne_rt.viz.epoch_plot import EpochPlot

    w = EpochPlot(CH_NAMES, sfreq=SFREQ)
    w._toggle_pause(True)
    w.push_trigger(1)
    assert not w._pending
    w.close()


def test_bad_epoch_changes_can_be_undone_and_are_announced(qt_app):
    from mne_rt.viz.epoch_plot import EpochPlot

    w = EpochPlot(CH_NAMES, sfreq=SFREQ)
    seen = []
    w.bad_epochs_changed.connect(seen.append)
    assert not w._btn_undo_bad.isEnabled()
    w._toggle_bad_epoch(3)
    w._toggle_bad_epoch(1)
    w._clear_bad_epochs()
    w._clear_bad_epochs()  # nothing to clear: no change, nothing announced
    assert seen == [[3], [1, 3], []]
    assert w._btn_undo_bad.isEnabled()
    w._undo_bad_epochs()
    assert w.bad_epoch_ids == [1, 3]
    w._undo_bad_epochs()
    w._undo_bad_epochs()
    assert w.bad_epoch_ids == []
    assert not w._btn_undo_bad.isEnabled()
    w._undo_bad_epochs()  # nothing left to undo
    assert seen == [[3], [1, 3], [], [1, 3], [3], []]
    w.close()


def test_ctrl_z_undoes_a_bad_epoch_change(qt_app):
    from qtpy.QtGui import QKeySequence

    from mne_rt.viz.epoch_plot import EpochPlot

    w = EpochPlot(CH_NAMES, sfreq=SFREQ)
    (undo,) = [
        a for a in w.actions() if a.shortcut() == QKeySequence(QKeySequence.StandardKey.Undo)
    ]
    w._toggle_bad_epoch(0)
    undo.trigger()
    assert w.bad_epoch_ids == []
    w.close()


def test_triggers_take_the_epoch_ids_they_are_given(qt_app):
    from mne_rt.viz.epoch_plot import EpochPlot

    w = EpochPlot(CH_NAMES, sfreq=SFREQ)
    w.push_trigger(1, epoch_id=4)  # e.g. epochs 0-3 accepted while paused
    w.push_trigger(1)  # then numbered on from there
    w._process_pending()
    assert [t[2] for t in w._triggers] == [4, 5]
    w.close()


def test_clearing_the_display_keeps_the_bad_epoch_marks(qt_app):
    """The marks are about the epochs, which an RTEpochs still holds."""
    from mne_rt.viz.epoch_plot import EpochPlot

    w = EpochPlot(CH_NAMES, sfreq=SFREQ)
    w.push_trigger(1)
    w._process_pending()
    w._toggle_bad_epoch(0)
    w._clear_triggers()
    w._clear()
    assert w.bad_epoch_ids == [0]
    w.push_trigger(1)
    w._process_pending()
    assert w._triggers[-1][2] == 1  # a later epoch is not taken for the marked one
    w.close()


def _wired(n_accepted=3):
    """The CLI's wiring with an RTEpochs holding ``n_accepted`` epochs, epoch i all i."""
    import mne

    pytest.importorskip("mne_lsl")
    from mne_rt import RTEpochs
    from mne_rt.cli import _epoch_feeder
    from mne_rt.viz.epoch_plot import EpochPlot

    rt = RTEpochs(event_id={"go": 1}, event_channels="STI")
    rt._buf_ = np.zeros((10, N_CH, 20), dtype=np.float32)
    rt.epochs_stream_ = type("ES", (), {"info": mne.create_info(CH_NAMES, SFREQ, "eeg")})()

    class _ERPViewer:
        def __init__(self):
            self.updates = []  # the epochs each update averaged

        def update(self, data, conditions, keep=None):
            kept = data if keep is None else data[keep]
            self.updates.append(kept[:, 0, 0].tolist())

    erp = _ERPViewer()
    epoch_w = EpochPlot(CH_NAMES, sfreq=SFREQ)
    feed = _epoch_feeder(rt, epoch_w, (erp, None), n_pre=5)

    def accept(i):  # as rt.run() does
        rt._buf_[i] = i
        rt._cond_list_.append("go")
        rt._code_list_.append(1)
        rt.n_accepted_ = i + 1
        feed(rt.n_accepted_, rt._buf_[i], 1)

    for i in range(n_accepted):
        accept(i)
    epoch_w._process_pending()
    return rt, epoch_w, erp, feed, accept


def test_an_epoch_marked_bad_leaves_the_erp_viewers(qt_app):
    """The CLI's wiring: EpochPlot -> RTEpochs -> the ERP viewers."""
    rt, epoch_w, erp, feed, _ = _wired()
    assert [t[2] for t in epoch_w._triggers] == [0, 1, 2]  # RTEpochs' numbering
    feed.refresh()  # what the GUI-thread timer runs
    assert erp.updates == [[0, 1, 2]]
    feed.refresh()  # nothing new: no redraw
    assert len(erp.updates) == 1

    epoch_w._toggle_bad_epoch(1)  # a click on the second epoch
    assert rt.bad_epochs == [1]
    feed.refresh()
    assert erp.updates[-1] == [0, 2]
    epoch_w._undo_bad_epochs()
    feed.refresh()
    assert rt.bad_epochs == [] and erp.updates[-1] == [0, 1, 2]
    epoch_w.close()


def test_a_new_run_forgets_the_last_run_s_marks(qt_app):
    """They were on epochs that are gone; sent on, one beyond the new run's
    epochs raised in a Qt slot, which aborts the process under PyQt6."""
    rt, epoch_w, erp, feed, accept = _wired(n_accepted=8)
    epoch_w._toggle_bad_epoch(6)
    rt.n_accepted_, rt._cond_list_, rt._code_list_ = 0, [], []  # run() again
    rt._bad = frozenset()
    accept(0)
    epoch_w._process_pending()
    assert epoch_w.bad_epoch_ids == []
    assert not epoch_w._btn_undo_bad.isEnabled()
    epoch_w._set_bad_epochs({0, 6})  # an id beyond this run's epochs, however it came
    assert rt.bad_epochs == [0]
    epoch_w.close()


def test_the_wiring_redraws_on_one_timer_in_the_gui_thread(qt_app):
    import time

    rt, epoch_w, erp, feed, _ = _wired()
    end = time.monotonic() + 0.5
    while not erp.updates and time.monotonic() < end:
        qt_app.processEvents()
        time.sleep(0.02)
    assert erp.updates == [[0, 1, 2]]
    epoch_w.close()


def test_feeder_with_the_brain_view_alone(qt_app):
    """EvokedBrainPlot is no widget: the redraw timer is its window's, and
    parented to the viewer itself it raised before the first trial."""
    from qtpy.QtCore import QTimer
    from qtpy.QtWidgets import QMainWindow

    from mne_rt.cli import _epoch_feeder

    class _BrainLike:
        def __init__(self):
            self.plotter = type("P", (), {"app_window": QMainWindow()})()

        def update(self, data, conditions, keep=None):
            pass

    brain = _BrainLike()
    _epoch_feeder(object(), None, (None, brain), n_pre=5)
    window = brain.plotter.app_window
    assert window.findChildren(QTimer)  # it stops with the window
    window.close()
