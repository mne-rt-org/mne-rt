"""Display smoothing shared by the viewers."""

from __future__ import annotations

import numpy as np


def test_brain_display_smoothing_survives_a_nan():
    from mne_rt.viz._smoothing import ema_step

    ema = np.array([1.0, np.nan, 1.0])
    out = ema_step(ema, np.array([np.nan, 2.0, 2.0]), 0.5)
    np.testing.assert_allclose(out, [1.0, 2.0, 1.5])


def test_finite_values_follow_the_weight_and_leave_the_state_alone():
    from mne_rt.viz._smoothing import ema_step

    state = np.array([1.0, 2.0, 3.0])
    x = np.array([3.0, 2.0, 1.0])
    np.testing.assert_allclose(ema_step(state, x, 0.25), 0.25 * x + 0.75 * state)
    out = ema_step(state, x, 1.0)
    np.testing.assert_array_equal(out, x)
    assert out is not x
    np.testing.assert_array_equal(x, [3.0, 2.0, 1.0])
    np.testing.assert_array_equal(state, [1.0, 2.0, 3.0])


def test_finite_fast_paths_keep_the_blends_types_and_range():
    import warnings

    from mne_rt.viz._smoothing import ema_step

    np.testing.assert_allclose(ema_step(np.array([1, 2]), np.array([3, 4]), 0.25), [1.5, 2.5])
    mixed = ema_step(np.array([1, 2], np.float32), np.array([3, 4]), 0.5)
    assert mixed.dtype == np.float64  # the blend promotes, as it did
    scalar = ema_step(np.array(1.0), np.array(3.0), 0.5)
    assert isinstance(scalar, np.ndarray) and scalar.shape == () and scalar == 2.0
    big = np.array([np.finfo(float).max, -np.finfo(float).max])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = ema_step(big, -big, 0.5)
    np.testing.assert_array_equal(out, [0.0, 0.0])
