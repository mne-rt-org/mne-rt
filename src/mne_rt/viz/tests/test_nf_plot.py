"""NFPlot: the scrolling neurofeedback signal."""

from __future__ import annotations

import numpy as np
import pytest

from mne_rt.viz.tests._helpers import NF_MODALITIES, NF_SCALES, _reward_visible

pytestmark = pytest.mark.usefixtures("_destroy_widgets")


def _nf(**kwargs):
    from mne_rt.viz.nf_plot import NFPlot

    return NFPlot(NF_MODALITIES, NF_SCALES, sfreq=30, **kwargs)


def test_instanced_modalities_render(qt_app):
    """An instance inherits its base's scale, label and unit."""
    from mne_rt.viz.nf_plot import NFPlot

    w = NFPlot(["sensor_power@alpha", "sensor_power@theta"], {"sensor_power": 1e-12}, sfreq=30)
    w.push([3.2e-13, 1.1e-13])  # must not KeyError on the missing keys
    assert w._buf[0, -1] != w._buf[1, -1]
    labels = [pi.getAxis("left").labelText for pi in w._plots]
    assert labels == ["Sensor Power (alpha)", "Sensor Power (theta)"]
    w.close()


def test_modality_without_a_scale_entry_renders(qt_app):
    """instantaneous_phase is a real modality that had no scales_dict entry."""
    from mne_rt.viz.nf_plot import NFPlot

    w = NFPlot(["instantaneous_phase"], {}, sfreq=30)
    w.push([1.5])
    w.close()


def test_the_threshold_line_sits_at_its_value_and_is_labelled_with_it(qt_app):
    """The line sits at the normalised position (2e-13 / 1e-12), labelled with
    the physical value: InfiniteLine's ``{value}`` would show the position."""
    w = _nf()
    w.push([3.2e-13, 0.5], thresholds=[2.0e-13, None])
    assert w._threshold_lines[0].isVisible()
    assert w._threshold_lines[0].value() == pytest.approx(0.2)
    assert w._threshold_lines[0].label.toPlainText() == "thr 2e-13 V²/Hz"
    assert not w._threshold_lines[1].isVisible()
    w.close()


@pytest.mark.parametrize(
    "later", [None, [None, None], [float("nan"), None]], ids=["none", "hidden", "nan"]
)
def test_a_threshold_no_longer_given_hides_its_line(qt_app, later):
    w = _nf(display_smoothing=1.0)
    w.push([3.2e-13, 0.5], thresholds=[2.0e-13, None])
    w.push([3.2e-13, 0.5], thresholds=later)
    assert w._buf[0, -1] != 0.0  # the trace still moves
    assert w._threshold_lines[0].isVisible() == (later is None)
    w.close()


@pytest.mark.parametrize(
    "rewards, active, last",
    [
        pytest.param(None, [False, False], 0, id="no_rewards"),
        pytest.param([True, None], [True, False], 1, id="rewarded"),
        # A modality with a protocol keeps its span; this window is just off.
        pytest.param([False, None], [True, False], 0, id="not_rewarded"),
    ],
)
def test_rewards_are_shown_as_spans(qt_app, rewards, active, last):
    w = _nf()
    w.push([3.2e-13, 0.5], rewards=rewards)
    assert w._reward_active == active
    assert w._reward_buf[0, -1] == last
    assert _reward_visible(w, 0) == bool(last)
    assert not _reward_visible(w, 1)
    w.close()


@pytest.mark.parametrize("item", ["threshold", "reward"])
def test_hiding_the_lines_or_spans_and_showing_them_again(qt_app, item):
    """A modality without one stays hidden when they are shown again."""
    w = _nf()
    w.push([3.2e-13, 0.5], **{f"{item}s": [2.0e-13 if item == "threshold" else True, None]})
    shown = (
        (lambda k: w._threshold_lines[k].isVisible())
        if item == "threshold"
        else (lambda k: _reward_visible(w, k))
    )
    setter = getattr(w, f"_set_{item}_visible")
    assert shown(0)
    setter(False)
    assert not shown(0)
    setter(True)
    assert shown(0) and not shown(1)
    w.close()


def test_a_paused_plot_takes_nothing(qt_app):
    w = _nf()
    w._paused = True
    w.push([3.2e-13, 0.5], thresholds=[2.0e-13, None], rewards=[True, None])
    assert np.all(w._buf == 0.0) and np.all(w._reward_buf == 0)
    assert not w._threshold_lines[0].isVisible()
    assert w._reward_active == [False, False]
    w.close()


def test_auto_range_includes_threshold_line(qt_app):
    """Regression: _auto_range looked at the trace only, so a threshold far
    above it was ranged out of view."""
    w = _nf(display_smoothing=1.0)
    for _ in range(5):
        w.push([2.5e-13, 0.5], thresholds=[9.0e-13, None])
    w._auto_range()
    lo, hi = w._plots[0].viewRange()[1]
    assert lo <= w._threshold_lines[0].value() <= hi
    w.close()


def test_closed_signal_emitted_on_close(qt_app):
    w = _nf()
    received = []
    w.closed.connect(lambda: received.append(True))
    w.close()
    assert received == [True]


def test_nf_trace_recovers_after_a_nan(qt_app):
    """One NaN made the smoothed value NaN for good."""
    from mne_rt.viz.nf_plot import NFPlot

    w = NFPlot(["erd_ers"], {"erd_ers": 1.0}, sfreq=30, display_smoothing=0.3)
    w.push([1.0])
    assert w._buf[0, -1] == pytest.approx(1.0)  # starts at the value, not at 0
    w.push([np.nan])
    assert np.isnan(w._buf[0, -1])  # shown as a gap
    w.push([2.0])
    assert w._buf[0, -1] == pytest.approx(0.3 * 2.0 + 0.7 * 1.0)
    w._auto_range()
    assert np.all(np.isfinite(w._plots[0].viewRange()[1]))
    w.close()


def test_nf_channel_scale_rescales_the_history(qt_app):
    """+/- used to apply only to values arriving after the click."""
    from mne_rt.viz.nf_plot import NFPlot

    w = NFPlot(["erd_ers"], {"erd_ers": 1.0}, sfreq=30, display_smoothing=1.0)
    for v in (1.0, 2.0, 3.0):
        w.push([v])
    w._scale_up(0)
    np.testing.assert_allclose(w._buf[0, -3:], [2.0, 4.0, 6.0])
    w.close()


def test_nf_rescale_keeps_the_threshold_label(qt_app):
    """setPos() resets an InfiniteLine label to its format string ("thr")."""
    from mne_rt.viz.nf_plot import NFPlot

    w = NFPlot(["erd_ers"], {"erd_ers": 1.0}, sfreq=30, display_smoothing=1.0)
    w.push([1.0], thresholds=[3.2])
    label = w._threshold_lines[0].label.textItem.toPlainText()
    assert label.startswith("thr 3.2")
    w._scale_up(0)
    assert w._threshold_lines[0].label.textItem.toPlainText() == label
    w.close()


def test_y_range_follows_the_data_without_moving_every_frame(qt_app):
    """It shows what auto-range did (trace, zero line, threshold) but rescales
    only when the data leaves the range: moving it rebuilt the axes each frame."""
    from mne_rt.viz.nf_plot import NFPlot

    w = NFPlot(
        ["sensor_power"], {"sensor_power": 1.0}, sfreq=30.0, time_window=10.0, display_smoothing=1.0
    )
    w.show()
    pi = w._plots[0]
    moves = []
    pi.sigYRangeChanged.connect(lambda *_: moves.append(1))
    rng = np.random.default_rng(0)
    for _ in range(300):
        w.push([1.0 + 0.05 * rng.standard_normal()], thresholds=[2.0])
    lo, hi = pi.viewRange()[1]
    assert lo <= 0.0 and hi >= 2.0  # the zero line and the threshold stay in view
    assert len(moves) < 10

    w.push([50.0], thresholds=[2.0])  # the data leaves the range: it follows
    assert pi.viewRange()[1][1] >= 50.0


def test_auto_range_button_keeps_following(qt_app):
    """setYRange once turned pyqtgraph's auto-range off for good: after a click
    the range froze while the trace moved on."""
    from mne_rt.viz.nf_plot import NFPlot

    w = NFPlot(
        ["sensor_power"], {"sensor_power": 1.0}, sfreq=30.0, time_window=10.0, display_smoothing=1.0
    )
    for _ in range(30):
        w.push([1.0])
    w._auto_range()
    w.push([80.0])
    assert w._plots[0].viewRange()[1][1] >= 80.0


def test_a_scale_click_visibly_scales_the_trace(qt_app):
    """Following the data refitted a ×2 trace to the same height: the click had
    no visible effect. It now holds the range until Auto-range."""
    from mne_rt.viz.nf_plot import NFPlot

    w = NFPlot(
        ["sensor_power"], {"sensor_power": 1.0}, sfreq=30.0, time_window=10.0, display_smoothing=1.0
    )
    for _ in range(30):
        w.push([1.0])
    before = w._plots[0].viewRange()[1]
    w._scale_up(0)
    w.push([1.0])
    assert w._plots[0].viewRange()[1] == before  # the trace doubled inside it
    w._auto_range()
    assert w._plots[0].viewRange()[1][1] >= 2.0


@pytest.mark.parametrize("wide_font", [False, True])
@pytest.mark.parametrize(
    "mods",
    [
        ["sensor_power"],
        ["sensor_power", "sensor_connectivity"],  # 244 px of panel needed in 210
        ["sensor_power", "sensor_power+band_ratio+entropy+erd_ers"],
    ],
)
def test_the_side_panel_fits_its_names(qt_app, monkeypatch, mods, wide_font):
    """A long modality name widened the panel's content past its fixed width,
    which cut its right edge: the scale buttons and the groups' borders. So did
    a wider font: on Windows, Segoe UI's rows needed 260 px of a 230 px panel."""
    from qtpy.QtWidgets import QPushButton, QScrollArea

    from mne_rt.viz import nf_plot
    from mne_rt.viz._labels import _label_for

    if wide_font:
        monkeypatch.setattr(nf_plot, "_QSS", nf_plot._QSS + "QWidget { font-size: 20px; }")
    w = nf_plot.NFPlot(mods, {m: 1.0 for m in mods}, sfreq=30.0)
    w.resize(900, 600)
    w.show()
    qt_app.processEvents()
    (scroll,) = [s for s in w.findChildren(QScrollArea) if s.widget().findChildren(QPushButton)]
    assert scroll.widget().width() <= scroll.viewport().width()
    names = [lbl for lbl in scroll.widget().findChildren(type(_panel_label())) if lbl.toolTip()]
    assert [lbl.text() for lbl in names] == [_label_for(m) for m in mods]  # whole in the tooltip
    for lbl in names:
        shown = super(type(lbl), lbl).text()
        assert lbl.fontMetrics().horizontalAdvance(shown) <= lbl.width()
    # The 22 px scale buttons draw their glyph: no padding takes its room.
    for btn in [b for b in scroll.widget().findChildren(QPushButton) if b.text() in ("+", "−")]:
        assert btn.fontMetrics().horizontalAdvance(btn.text()) <= btn.contentsRect().width()
        assert "padding: 0px" in btn.styleSheet()
    w.close()


def test_a_shortened_name_is_cut_again_for_a_new_font(qt_app):
    from mne_rt.viz._panel import elided_label

    lbl = elided_label("Sensor Connectivity")
    lbl.resize(70, 20)
    lbl.setStyleSheet("font-weight: bold; font-size: 20px;")  # after the text, as NFPlot does
    lbl.show()
    qt_app.processEvents()
    shown = super(type(lbl), lbl).text()
    assert shown.endswith("…")
    assert lbl.fontMetrics().horizontalAdvance(shown) <= lbl.contentsRect().width()
    assert lbl.text() == lbl.toolTip() == lbl.accessibleName() == "Sensor Connectivity"
    lbl.close()


def _panel_label():
    from mne_rt.viz._panel import elided_label

    return elided_label("")


# The combiner's parts under the combined trace

_PARTS_MODS = ["sensor_power", "erd_ers", "combined"]
_PARTS_SCALES = {"sensor_power": 1.0, "erd_ers": 1.0, "combined": 2.0}


def _parts_plot(**kwargs):
    from mne_rt.viz.nf_plot import NFPlot

    return NFPlot(
        _PARTS_MODS, _PARTS_SCALES, sfreq=30, display_smoothing=1.0, combined="combined", **kwargs
    )


def test_the_stacked_parts_add_up_to_the_combined_trace(qt_app):
    w = _parts_plot()
    w.push([0.0, 0.0, 1.0], parts=[3.0, -2.0])  # 3 - 2 = 1
    bounds, _ = w._part_stacks()
    top = bounds[:, 1, -1].max()  # positive stack's top
    bottom = bounds[:, 2, -1].min()  # negative stack's bottom
    assert (top, bottom) == pytest.approx((1.5, -1.0))  # in the combined row's scale, 2
    assert top + bottom == pytest.approx(w._buf[2, -1])
    assert w._y_bounds(2) == pytest.approx((-1.0, 1.5))  # the stacks, not only the trace
    assert not w._other_shown  # they add up: nothing grey
    w.close()


def test_a_part_no_modality_has_is_shown_grey(qt_app):
    w = _parts_plot()
    w.push([0.0, 0.0, 5.0], parts=[1.0, 1.0])  # 3 unaccounted, e.g. an intercept
    assert w._other_shown
    assert w._parts_buf[-1, -1] == pytest.approx(1.5)
    w.close()


def test_no_parts_no_bands(qt_app):
    w = _parts_plot()
    w.push([0.0, 0.0, 1.0])  # e.g. a geometric mean, or still warming up
    bounds, _ = w._part_stacks()
    assert not bounds.any()
    w.close()


def test_the_parts_scale_and_hide_with_the_combined_row(qt_app):
    w = _parts_plot()
    w.push([0.0, 0.0, 1.0], parts=[3.0, -2.0])
    w._rescale(2, 2.0)
    assert w._parts_buf[0, -1] == pytest.approx(3.0)  # 1.5 at x2
    w._set_parts_visible(False)
    assert not any(f.isVisible() for f in w._part_fills)
    w.close()


def test_combined_must_be_one_of_the_modalities(qt_app):
    from mne_rt.viz.nf_plot import NFPlot

    with pytest.raises(ValueError, match="not one of the modalities"):
        NFPlot(["sensor_power"], {}, sfreq=30, combined="combined")


def test_with_smoothing_the_parts_start_without_a_grey_band(qt_app):
    """The trace starts smoothing before the parts arrive (held at 0 during the
    warmup): their remainder after smoothing showed that as a grey part."""
    from mne_rt.viz.nf_plot import NFPlot

    w = NFPlot(_PARTS_MODS, _PARTS_SCALES, sfreq=30, display_smoothing=0.3, combined="combined")
    for _ in range(5):
        w.push([0.0, 0.0, 0.0])  # warming up: no parts
    w.push([0.0, 0.0, 4.0], parts=[3.0, 1.0])
    assert w._parts_buf[-1, -1] == pytest.approx(0.0)  # nothing unaccounted
    assert not w._other_shown
    w.close()


def test_showing_the_parts_again_draws_them_as_they_are_now(qt_app):
    w = _parts_plot()
    w.push([0.0, 0.0, 1.0], parts=[3.0, -2.0])
    w._set_parts_visible(False)
    w._rescale(2, 2.0)
    w._set_parts_visible(True)
    top = w._part_curves[0][1].getData()[1][-1]  # sensor_power's band top
    assert top == pytest.approx(3.0)  # 1.5, doubled while hidden
    w.close()


def test_no_parts_ever_no_band_work(qt_app):
    w = _parts_plot()
    for _ in range(3):
        w.push([0.0, 0.0, 1.0])  # e.g. a geometric mean
    assert w._stacks is None
    w.close()


def test_units_follow_the_modality_s_parameters():
    """hjorth's unit depends on its measure: NFPlot takes it from units=."""
    from mne_rt.viz._labels import _unit_for
    from mne_rt.viz.nf_plot import NFPlot

    assert _unit_for("hjorth", {"measure": "mobility"}) == "Hz"
    assert _unit_for("hjorth", {"measure": "complexity"}) == ""
    assert _unit_for("hjorth@b", {"measure": "mobility"}) == "Hz"
    plot = NFPlot(
        ["hjorth", "sensor_power"],
        {"hjorth": 13.0, "sensor_power": 1e-12},
        sfreq=30.0,
        units={"hjorth": "Hz"},
    )
    assert plot._units == ["Hz", _unit_for("sensor_power")]
    plot.close()


def _history_plot(**kwargs):
    from mne_rt.viz.nf_plot import NFPlot

    return NFPlot(["sensor_power", "entropy"], {"sensor_power": 1.0, "entropy": 1.0}, 30, **kwargs)


def test_the_history_shows_once_a_protocol_evaluates(qt_app):
    w = _history_plot()
    w.show()
    w.add_window([None, None], t=0.0)  # nothing evaluated yet
    assert not w._hist_w.isVisible() and w._hist_idx is None
    w.add_window([None, True], [None, 0.5], t=0.5)
    assert w._hist_w.isVisible()
    assert w._cmb_hist.currentIndex() == 1  # the first modality a protocol drives
    w._chk_hist.setChecked(False)
    assert not w._hist_w.isVisible()


def test_the_rolling_and_session_reward_rates(qt_app):
    w = _history_plot()
    for k in range(120):  # 60 s: rewarded in the first 30 s only
        rewarded = None if 40 <= k < 50 else k < 60  # 5 s not evaluated (paused)
        w.add_window([rewarded, None], [1.0 + k / 100, None], t=0.5 * k)
    h = w.history("sensor_power")
    assert h["t"][-1] == pytest.approx(59.5 / 60)
    assert h["rate"][59] == pytest.approx(100.0)
    assert h["rate"][-1] == pytest.approx(0.0)  # the last 30 s: none rewarded
    assert h["session_rate"] == pytest.approx(100 * 50 / 110)  # paused windows left out
    assert h["threshold"][-1] == pytest.approx(2.19)
    assert np.isnan(w.history("entropy")["session_rate"])


def test_this_run_beside_the_earlier_ones(qt_app):
    w = _history_plot(
        past_runs=[
            {"label": "run 1", "reward_rate": {"sensor_power": 0.2}},
            {"label": "run 2", "reward_rate": {"entropy": 0.9}},  # another modality's
            {"label": "run 3", "reward_rate": {"sensor_power": 0.4}},
        ]
    )
    w.show()
    for k in range(4):
        w.add_window([k % 2 == 0, None], t=float(k))
    heights = w._runs_bars.opts["height"]
    assert list(heights) == pytest.approx([20.0, 40.0, 50.0])
    ticks = [label for _, label in w._runs_plot.getAxis("bottom")._tickLevels[0]]
    assert ticks == ["run 1", "run 3", "this run"]


def test_the_history_is_kept_while_the_display_is_paused(qt_app):
    w = _history_plot()
    w._toggle_pause(True)
    w.add_window([True, None], t=0.0)
    assert w.history("sensor_power")["session_rate"] == pytest.approx(100.0)


def test_nf_grid_is_behind_the_traces_not_in_the_axes(qt_app):
    """The axes' own grid made them repaint, tick labels included, with every
    new value; the grid item follows the axes' ticks and the Show grid box."""
    from mne_rt.viz.nf_plot import NFPlot

    w = NFPlot(["sensor_power"], {"sensor_power": 1.0}, sfreq=30.0)
    w.show()
    for _ in range(30):
        w.push([1.0])
    qt_app.processEvents()
    pi = w._plots[0]
    assert pi.getAxis("left").grid is False and pi.getAxis("bottom").grid is False
    grid = w._grids[pi]
    assert grid.isVisible() and grid.zValue() < 0
    assert grid._picture is not None  # painted once, kept
    assert grid.boundingRect() == pi.getViewBox().viewRect()
    w._set_grid(False)
    assert not grid.isVisible()
    pi.setYRange(-5.0, 5.0, padding=0)
    assert grid._picture is None  # a new range draws new lines


def test_nf_grid_follows_a_new_tick_spacing(qt_app):
    """A new time window moves the ticks without changing the range: the grid
    moves with them."""
    from mne_rt.viz.nf_plot import NFPlot

    w = NFPlot(["sensor_power"], {"sensor_power": 1.0}, sfreq=30.0, time_window=30.0)
    w.show()
    w.push([1.0])
    qt_app.processEvents()
    pi = w._plots[0]
    grid = w._grids[pi]
    before = grid._key
    NFPlot._apply_x_tick_spacing(pi, 3.0)
    w.push([1.0])
    qt_app.processEvents()
    assert grid._key is not None and grid._key != before
