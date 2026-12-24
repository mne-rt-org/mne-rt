"""Tests for mne_rt.decoding.RTDecode."""

from __future__ import annotations

import mne
import numpy as np
import pytest

from mne_rt.decoding import RTDecode

SFREQ = 256.0
N_CHANNELS = 4
N_TIMES = 256
N_EPOCHS = 20


@pytest.fixture()
def info():
    return mne.create_info(
        ch_names=[f"EEG{i:03d}" for i in range(N_CHANNELS)],
        sfreq=SFREQ,
        ch_types="eeg",
    )


def _make_calibration_data(n_epochs=N_EPOCHS, n_channels=N_CHANNELS, n_times=N_TIMES):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((n_epochs, n_channels, n_times))
    y = np.array([0, 1] * (n_epochs // 2))
    return X, y


def _make_window(n_channels=N_CHANNELS, n_times=N_TIMES, seed=1):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n_channels, n_times))


def test_default_is_csp_logistic_regression(info):
    from sklearn.linear_model import LogisticRegression

    d = RTDecode(info=info)
    assert d.spatial_filter == "csp"
    assert isinstance(d.estimator, LogisticRegression)
    assert not d.fitted
    assert "not fitted" in repr(d)


@pytest.mark.parametrize(
    "kwargs, match",
    [({"spatial_filter": "bogus"}, "spatial_filter"), ({"spatial_filter": "scaler"}, "info")],
)
def test_invalid_arguments_raise(info, kwargs, match):
    with pytest.raises(ValueError, match=match):
        RTDecode(**({"info": info} if match != "info" else {}), **kwargs)


def test_fit_returns_self_with_its_classes_and_channels(info):
    X, y = _make_calibration_data()
    d = RTDecode(info=info, n_components=2)
    assert d.n_channels_ is None
    assert d.fit(X, y, verbose=False) is d
    np.testing.assert_array_equal(d.classes_, [0, 1])
    assert d.n_channels_ == N_CHANNELS
    assert "not fitted" not in repr(d) and "fitted" in repr(d)


@pytest.mark.parametrize(
    "X, y, match",
    [
        (np.zeros((N_EPOCHS, N_CHANNELS)), np.zeros(N_EPOCHS), "3D"),
        (np.zeros((N_EPOCHS, N_CHANNELS, N_TIMES)), np.zeros(5), "epochs"),
    ],
)
def test_fit_refuses_misshapen_data(info, X, y, match):
    with pytest.raises(ValueError, match=match):
        RTDecode(info=info, n_components=2).fit(X, y)


@pytest.mark.parametrize("method", ["predict", "predict_proba"])
def test_predicting_before_fit_raises(info, method):
    d = RTDecode(info=info, n_components=2)
    with pytest.raises(RuntimeError, match="fit"):
        getattr(d, method)(_make_window())


@pytest.mark.parametrize(
    "kwargs", [{"n_components": 2}, {"spatial_filter": "scaler"}], ids=["csp", "scaler"]
)
def test_a_window_gives_a_class_and_probabilities(info, kwargs):
    X, y = _make_calibration_data()
    d = RTDecode(info=info, **kwargs).fit(X, y, verbose=False)
    assert d.predict(_make_window()) in (0, 1)
    proba = d.predict_proba(_make_window())
    assert proba.shape == (2,)
    assert np.sum(proba) == pytest.approx(1.0, abs=1e-6)
    with pytest.raises(ValueError, match="2D"):
        d.predict(np.zeros((1, N_CHANNELS, N_TIMES)))


def test_predict_proba_raises_without_support(info):
    from sklearn.svm import LinearSVC

    X, y = _make_calibration_data()
    d = RTDecode(info=info, estimator=LinearSVC(), n_components=2)
    d.fit(X, y, verbose=False)
    with pytest.raises(AttributeError, match="predict_proba"):
        d.predict_proba(_make_window())
    assert d.predict(_make_window()) in (0, 1)
