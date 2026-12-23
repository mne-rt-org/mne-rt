"""CompareEvoked: per-channel condition comparison."""

from __future__ import annotations

import pytest

from mne_rt.viz.tests._helpers import CH_NAMES, N_CH, _make_epochs

pytestmark = pytest.mark.usefixtures("_destroy_widgets")


@pytest.mark.parametrize("channels", [CH_NAMES[:3], CH_NAMES])
def test_the_channels_asked_for_are_shown_without_a_cap(qt_app, common_kw, channels):
    from mne_rt.viz.compare_evoked import CompareEvoked

    w = CompareEvoked(**{**common_kw, "channels": channels})
    assert w._disp_channels == channels
    w.close()
