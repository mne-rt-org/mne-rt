"""What the ERP viewers do alike: each update gives the epochs so far, counted per condition."""

from __future__ import annotations

import importlib

import pytest

from mne_rt.viz.tests._helpers import _make_epochs

pytestmark = pytest.mark.usefixtures("_destroy_widgets")


@pytest.mark.parametrize(
    "viewer",
    ["butterfly_plot.ButterflyPlot", "compare_evoked.CompareEvoked", "topo_plot.TopoPlot"],
)
@pytest.mark.parametrize(
    "updates, left, right",
    [
        pytest.param([10], 5, 5, id="both_conditions"),
        pytest.param([(6, "left")], 6, 0, id="one_condition"),
        pytest.param([4, 8], 4, 4, id="the_latest_update_is_all_epochs_so_far"),
    ],
)
def test_epochs_are_counted_per_condition(qt_app, common_kw, viewer, updates, left, right):
    module, name = viewer.split(".")
    w = getattr(importlib.import_module(f"mne_rt.viz.{module}"), name)(**common_kw)
    for update in updates:
        n, cond = update if isinstance(update, tuple) else (update, None)
        data, conds = _make_epochs(n)
        w.update(data, [cond] * n if cond else conds)
    qt_app.processEvents()
    assert (w._n_per["left"], w._n_per["right"]) == (left, right)
    w.close()
