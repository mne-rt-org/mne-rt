"""The viewer tests' teardown leaves nothing for a later event loop to crash on."""

from __future__ import annotations

import numpy as np

from mne_rt.viz.tests._helpers import CH_NAMES, SFREQ, tear_down_widgets


def _pairs(edges):
    edges = np.asarray(edges, dtype=float)
    return dict(
        value=float(edges.mean()),
        edges=edges,
        labels=[("C3", "C4"), ("F3", "F4")],
        metric="coh",
        signed=False,
        space="sensor",
        nodes=None,
    )


def test_an_event_loop_runs_after_viewers_are_torn_down(qt_app, topo_info):
    """``deleteLater()`` in the teardown left deletions for the next ``exec()``,
    which crashed the next record_main session: viewer tests had to run last.
    The viewers' own deleteLater of their child widgets (the connectivity
    viewer's pair boxes, the topomap's canvas) is run too, and is safe."""
    from qtpy.QtCore import QTimer

    from mne_rt.viz import ConnectivityPlot, NFPlot, RawPlot, TopomapPlot

    for _ in range(3):
        raw = RawPlot(ch_names=CH_NAMES, sfreq=SFREQ)
        raw.push(np.zeros((len(CH_NAMES), 32)))
        NFPlot(modalities=["sensor_power"], scales_dict={"sensor_power": 1.0}, sfreq=30)
        conn = ConnectivityPlot()
        conn.push({"a": _pairs([0.5, 0.2]), "b": _pairs([0.1, 0.9])})
        qt_app.processEvents()
        conn._cmb_mod.setCurrentIndex(1)  # rebuilds the pair boxes
        topo = TopomapPlot(topo_info, sfreq=SFREQ)
        band = next(iter(topo._band_checks))
        topo._band_checks[band].setChecked(False)  # rebuilds the canvas
        del raw, conn, topo
        tear_down_widgets(qt_app)

    QTimer.singleShot(100, qt_app.quit)
    qt_app.exec()  # it crashed here
