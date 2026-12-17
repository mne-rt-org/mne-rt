"""SpectrogramPlot: power over time and frequency, scrolling."""

from __future__ import annotations

import mne
import numpy as np
import pytest

pytestmark = pytest.mark.usefixtures("_destroy_widgets")
SFREQ = 256.0
NAMES = ["Fp1", "Fp2", "C3", "C4", "O1", "O2", "EOG"]


def _info():
    info = mne.create_info(NAMES, SFREQ, ["eeg"] * 6 + ["eog"])
    info.set_montage("easycap-M1", on_missing="ignore")
    return info


def _window(alpha_amp=20e-6, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(SFREQ)) / SFREQ
    x = 2e-6 * rng.standard_normal((len(NAMES), t.size))
    x[4:6] += alpha_amp * np.sin(2 * np.pi * 10.0 * t)  # O1, O2
    return x


def _plot(**kwargs):
    from mne_rt.viz import SpectrogramPlot

    return SpectrogramPlot(_info(), step=0.5, **kwargs)


def test_columns_scroll_with_the_newest_on_the_right(qt_app):
    w = _plot(fmin=1, fmax=40)
    assert w._names == NAMES[:6]  # the EOG channel left out
    for k in range(5):
        w.push(_window(alpha_amp=20e-6 if k % 2 else 0.0, seed=k), t=10.0 + 0.5 * k)
    img = w.image()
    assert img.shape == (120, 40)  # 60 s at 0.5 s, 1 to 40 Hz at 1 Hz
    assert np.isnan(img[:-5]).all() and np.isfinite(img[-5:]).all()
    alpha = img[-5:, 9]  # 10 Hz
    assert alpha[1] > alpha[0] + 10 and alpha[3] > alpha[2] + 10  # in dB


def test_a_gap_between_windows_is_drawn_empty(qt_app):
    w = _plot()
    w.push(_window(), t=0.0)
    w.push(_window(), t=3.0)  # five columns missing
    img = w.image()
    assert np.isfinite(img[-1]).all() and np.isfinite(img[-7]).all()
    assert np.isnan(img[-6:-1]).all()


def test_relative_to_the_baseline(qt_app):
    w = _plot(relative=True)
    base = np.concatenate([_window(alpha_amp=0.0, seed=s) for s in range(4)], axis=1)
    w.set_baseline(base, n_times=int(SFREQ))
    w._avg.setCurrentIndex([label for label, _ in w._choices].index("Occipital (2)"))
    w.push(_window(alpha_amp=20e-6), t=0.0)
    qt_app.processEvents()
    col = w.image()[-1]
    assert col[9] > 20  # 10 Hz, far above the baseline's
    assert abs(np.median(col)) < 3  # elsewhere, about the baseline
    lo, hi = w._levels
    assert lo == -hi  # centred on no change


def test_relative_without_a_baseline_draws_nothing(qt_app):
    w = _plot()
    w.push(_window(), t=0.0)
    w._mode.setCurrentIndex(1)
    assert np.isnan(w.image()).all()


def test_chosen_channels_replace_the_region(qt_app):
    w = _plot(channels=["O1"])
    assert not w._avg.isEnabled()
    w.push(_window(), t=0.0)
    with_alpha = w.image()[-1, 9]
    w._selector.set_selected(["Fp1"])
    w._set_chosen(["Fp1"])
    assert w.image()[-1, 9] < with_alpha - 10  # the alpha is on O1 and O2 only
    w._set_chosen([])
    assert w._avg.isEnabled()


def test_the_panel_sets_span_range_band_and_lock(qt_app):
    w = _plot(band=(8, 13))
    for k in range(4):
        w.push(_window(seed=k), t=0.5 * k)
    w._span_box.setCurrentIndex(0)  # 30 s
    assert w.image().shape[0] == 60
    w._fmax_box.setValue(20.0)
    assert w.image().shape[1] == 20
    assert [line.value() for line in w._band_lines] == [8.0, 13.0]
    w._band_on.setChecked(False)
    assert not any(line.isVisible() for line in w._band_lines)
    qt_app.processEvents()
    w._lock.setChecked(True)
    levels = w._levels
    w.push(10 * _window(seed=9), t=2.0)
    qt_app.processEvents()
    assert w._levels == levels
    w._mode.setCurrentIndex(1)  # no baseline: nothing drawn, but no stale dB range either
    w.set_baseline(np.concatenate([_window(seed=s) for s in range(3)], axis=1))
    w._mode.setCurrentIndex(0)
    w._mode.setCurrentIndex(1)
    lo, hi = w._levels
    assert lo == -hi and hi < 60


def test_short_windows_and_late_windows_keep_the_history(qt_app):
    w = _plot()
    w.push(_window(), t=0.0)
    w.push(_window()[:, :200], t=0.5)  # shorter: the same frequencies, zero-padded
    w.push(_window(), t=1.0)
    w.push(_window(), t=0.7)  # older than the last: left out
    img = w.image()
    assert np.isfinite(img[-3:]).all() and np.isnan(img[:-3]).all()
    assert w._nper == int(SFREQ)


def test_the_kept_channels_spectra_are_bounded(qt_app, monkeypatch):
    from mne_rt.viz import spectrogram_plot

    w = _plot(channels=["O1"])
    monkeypatch.setattr(spectrogram_plot, "_RAW_BYTES", 3 * 6 * 101 * 4)  # three windows
    for k in range(6):
        w.push(_window(seed=k), t=0.5 * k)
    assert len(w._raw) == 3 and len(w._history) == 6
    w._set_chosen(["Fp1"])  # re-averaged from what is kept
    assert np.isfinite(w.image()).all(axis=1).sum() == 3


def test_pause_and_wrong_rows(qt_app):
    w = _plot()
    w._pause.setChecked(True)
    w.push(_window(), t=0.0)
    assert w.image() is None
    w._pause.setChecked(False)
    with pytest.raises(ValueError, match="rows"):
        w.push(_window()[:3], t=0.0)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(step=0.0), "step"),
        (dict(step=0.5, fmin=50.0, fmax=40.0), "fmin"),
        (dict(step=0.5, span=45.0), "span"),
        (dict(step=0.5, band=(13, 8)), "band"),
    ],
)
def test_refusals(qt_app, kwargs, match):
    from mne_rt.viz import SpectrogramPlot

    with pytest.raises(ValueError, match=match):
        SpectrogramPlot(_info(), **kwargs)


def test_no_data_channels(qt_app):
    from mne_rt.viz import SpectrogramPlot

    with pytest.raises(ValueError, match="needs EEG"):
        SpectrogramPlot(mne.create_info(["a", "b"], SFREQ, "misc"), step=0.5)
