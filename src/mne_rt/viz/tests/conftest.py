"""Qt fixtures for the viewer tests: one QApplication, and a deterministic
teardown of every test's widgets (see `_destroy_widgets`).
"""

from __future__ import annotations

import pytest

from mne_rt._montage import make_standard_montage
from mne_rt.viz.tests._helpers import (
    CH_NAMES,
    EVENT_ID,
    SFREQ,
    TMAX,
    TMIN,
    TOPO_CH_NAMES,
    tear_down_widgets,
)


@pytest.fixture(scope="module")
def qt_app():
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    yield app


@pytest.fixture()
def _destroy_widgets(qt_app):
    """Tear each test's Qt widgets down deterministically, once each.

    Opt-in per module (``pytestmark``), not autouse: BrainPlot's tests share
    one window, which must not close after the first. See
    :func:`~mne_rt.viz.tests._helpers.tear_down_widgets`.
    """
    yield
    tear_down_widgets(qt_app)


@pytest.fixture(scope="module")
def topo_info():
    """mne.Info with standard 10-20 montage for TopomapPlot tests."""
    import mne

    info = mne.create_info(TOPO_CH_NAMES, sfreq=SFREQ, ch_types="eeg")
    montage = make_standard_montage("colin27_1020")  # standard_1020 before MNE 1.13
    info.set_montage(montage, on_missing="ignore")
    return info


@pytest.fixture(scope="module")
def common_kw():
    return dict(
        ch_names=CH_NAMES,
        sfreq=SFREQ,
        tmin=TMIN,
        tmax=TMAX,
        event_id=EVENT_ID,
        baseline=(None, 0),
    )
