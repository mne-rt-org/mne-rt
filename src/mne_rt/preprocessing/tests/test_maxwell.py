"""Tests for RTMaxwellFilter (real-time SSS / tSSS Maxwell filtering)."""

import numpy as np
import pytest

_SEED = 0
RNG = np.random.default_rng(_SEED)


@pytest.fixture(autouse=True)
def _fresh_rng():
    """Each test draws from a generator of its own, seeded the same, so its
    data does not depend on which tests ran before it."""
    global RNG
    RNG = np.random.default_rng(_SEED)


# `meg_info` fixture is shared via conftest.py


# Group A — interface tests (no MEG data needed)


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"int_order": 0}, id="int_order"),
        pytest.param({"ext_order": -1}, id="ext_order"),
        pytest.param({"st_correlation": 1.5}, id="st_correlation"),
    ],
)
def test_invalid_arguments_raise(kwargs):
    from mne_rt.preprocessing import RTMaxwellFilter

    with pytest.raises(ValueError):
        RTMaxwellFilter(**kwargs)


@pytest.mark.parametrize("st_duration, mode", [(None, "sss"), (10.0, "tsss")])
def test_a_duration_makes_it_temporal(st_duration, mode):
    from mne_rt.preprocessing import RTMaxwellFilter

    assert RTMaxwellFilter(st_duration=st_duration).mode == mode


def test_nothing_runs_before_fit():
    from mne_rt.preprocessing import RTMaxwellFilter

    filt = RTMaxwellFilter()
    assert "not fitted" in repr(filt)
    with pytest.raises(RuntimeError):
        filt.transform(RNG.standard_normal((306, 250)))
    with pytest.raises(RuntimeError):
        _ = filt.sss_projector


# Group B — integration tests (skip if MNE sample data absent)


def test_fit(meg_info):
    """One fit of the 306-channel basis: fitted, with a 2-D SSS projector, and
    a transform that keeps the data's shape."""
    from mne_rt.preprocessing import RTMaxwellFilter

    filt = RTMaxwellFilter()
    filt.fit(meg_info)
    assert "not fitted" not in repr(filt)
    P = filt.sss_projector
    assert isinstance(P, np.ndarray)
    assert P.ndim == 2

    n_ch = len(meg_info["ch_names"])
    data = RNG.standard_normal((n_ch, 250))
    assert filt.transform(data).shape == data.shape
