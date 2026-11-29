"""Tests for RTMaxwellFilter (real-time SSS / tSSS Maxwell filtering)."""

import numpy as np
import pytest

RNG = np.random.default_rng(0)

# `meg_info` fixture is shared via conftest.py


# Group A — interface tests (no MEG data needed)


def test_invalid_int_order():
    from mne_rt.tools import RTMaxwellFilter

    with pytest.raises(ValueError):
        RTMaxwellFilter(int_order=0)


def test_invalid_ext_order():
    from mne_rt.tools import RTMaxwellFilter

    with pytest.raises(ValueError):
        RTMaxwellFilter(ext_order=-1)


def test_invalid_st_correlation():
    from mne_rt.tools import RTMaxwellFilter

    with pytest.raises(ValueError):
        RTMaxwellFilter(st_correlation=1.5)


def test_mode_sss():
    from mne_rt.tools import RTMaxwellFilter

    assert RTMaxwellFilter().mode == "sss"


def test_mode_tsss():
    from mne_rt.tools import RTMaxwellFilter

    assert RTMaxwellFilter(st_duration=10.0).mode == "tsss"


def test_transform_before_fit():
    from mne_rt.tools import RTMaxwellFilter

    filt = RTMaxwellFilter()
    data = RNG.standard_normal((306, 250))
    with pytest.raises(RuntimeError):
        filt.transform(data)


def test_sss_projector_before_fit():
    from mne_rt.tools import RTMaxwellFilter

    filt = RTMaxwellFilter()
    with pytest.raises(RuntimeError):
        _ = filt.sss_projector


def test_repr_unfitted():
    from mne_rt.tools import RTMaxwellFilter

    filt = RTMaxwellFilter()
    r = repr(filt)
    assert "RTMaxwellFilter" in r
    assert "not fitted" in r


def test_default_params():
    from mne_rt.tools import RTMaxwellFilter

    filt = RTMaxwellFilter()
    assert filt.int_order == 8
    assert filt.ext_order == 3
    assert filt.st_duration is None
    assert filt.st_correlation == 0.98
    assert filt.st_update_interval == 1
    assert filt.calibration is None
    assert filt.cross_talk is None
    assert filt.coord_frame == "head"
    assert filt.regularize == "in"
    assert filt.mag_scale == 100.0


# Group B — integration tests (skip if MNE sample data absent)


def test_fit(meg_info):
    """One fit of the 306-channel basis: fitted, with a 2-D SSS projector, and
    a transform that keeps the data's shape."""
    from mne_rt.tools import RTMaxwellFilter

    filt = RTMaxwellFilter()
    filt.fit(meg_info)
    assert filt._fitted is True
    assert "not fitted" not in repr(filt)  # "fitted" alone also matches it
    P = filt.sss_projector
    assert isinstance(P, np.ndarray)
    assert P.ndim == 2

    n_ch = len(meg_info["ch_names"])
    data = RNG.standard_normal((n_ch, 250))
    assert filt.transform(data).shape == data.shape
