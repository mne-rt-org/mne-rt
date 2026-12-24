"""PSDPlot: the live power spectrum."""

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


def _window(seconds=1.0, alpha=10.3, amp=20e-6, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SFREQ)) / SFREQ
    x = 2e-6 * rng.standard_normal((len(NAMES), t.size))
    x[4:6] += amp * np.sin(2 * np.pi * alpha * t)  # O1, O2
    return x


def test_peak_regions_and_types(qt_app):
    from mne_rt.viz import PSDPlot

    w = PSDPlot(_info(), band=(8, 13))
    assert w._names == NAMES[:6]  # the EOG channel left out
    labels = [label for label, _ in w._choices]
    assert labels == ["All channels (6)", "Frontal (2)", "Central (2)", "Occipital (2)", "Off"]
    for seed in range(3):
        w.push(_window(seed=seed))
    assert w._peaks["Average"] == pytest.approx(10.3, abs=0.05)
    w._avg.setCurrentIndex(labels.index("Off"))
    assert w._peaks == {}


def test_each_clicked_channel_is_a_curve_of_its_own(qt_app):
    from mne_rt.viz import PSDPlot
    from mne_rt.viz._theme import SERIES

    w = PSDPlot(_info(), band=(8, 13), channels=["O1"])
    assert w._selector.toggle("Fp1")
    w.push(_window())
    assert list(w._peaks) == ["Average", "O1", "Fp1"]
    assert w._peaks["O1"] == pytest.approx(10.3, abs=0.05)
    assert w._peaks["Fp1"] != pytest.approx(10.3, abs=0.05)  # the alpha is on O1 and O2 only
    assert w._selector._colors == {"O1": SERIES[0], "Fp1": SERIES[1]}
    pens = [line.opts["pen"].color().name() for _, line in w._lines]
    assert pens[1:] == [SERIES[0], SERIES[1]]
    for ch in ("Fp2", "C3", "C4", "O2"):
        w._selector.toggle(ch)
    assert len(w._shown) == 6


def test_a_slope_has_no_peak():
    from mne_rt.viz.psd_plot import _peak

    freqs = np.arange(8.0, 14.0)
    assert _peak(freqs, 1 / freqs) is None  # 1/f falling across the band
    assert _peak(freqs, freqs) is None
    assert _peak(freqs, np.array([1, 2, 5, 2, 1, 1.0])) == pytest.approx(10.0)


def test_baseline_scale_and_pause(qt_app):
    from mne_rt.viz import PSDPlot

    w = PSDPlot(_info(), fmin=2, fmax=40, band=(8, 13), display_smoothing=1.0)
    w.set_baseline(_window(seconds=30, amp=5e-6), n_times=256)
    base, line = w._lines[0]  # the average
    base_db = base.getData()[1].copy()
    w.push(_window())
    freqs, db = line.getData()
    assert freqs[0] >= 2 and freqs[-1] <= 40
    alpha = np.argmin(np.abs(freqs - 10))
    assert db[alpha] > base_db[alpha] + 6  # four times the amplitude: ~12 dB above
    w._base_box.setChecked(False)
    assert base.getData()[0] is None or len(base.getData()[0]) == 0
    w._scale.setCurrentIndex(1)
    lin = line.getData()[1]
    np.testing.assert_allclose(10 * np.log10(lin), db)
    assert "µV²/Hz" in w._plot.getAxis("left").labelText
    w._pause.setChecked(True)
    before = w._ema.copy()
    w.push(_window(amp=0))
    np.testing.assert_array_equal(w._ema, before)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"fmin": 30, "fmax": 20}, "fmin"),
        ({"band": (13, 8)}, "band"),
    ],
)
def test_refusals(qt_app, kwargs, match):
    from mne_rt.viz import PSDPlot

    with pytest.raises(ValueError, match=match):
        PSDPlot(_info(), **kwargs)


def test_wrong_rows_and_no_data_channels(qt_app):
    from mne_rt.viz import PSDPlot

    w = PSDPlot(_info())
    with pytest.raises(ValueError, match="rows"):
        w.push(np.zeros((3, 256)))
    with pytest.raises(ValueError, match="EEG, MEG"):
        PSDPlot(mne.create_info(["EOG"], SFREQ, "eog"))


def test_the_baseline_takes_the_windows_resolution(qt_app):
    from mne_rt.viz import PSDPlot

    w = PSDPlot(_info())
    w.set_baseline(_window(seconds=30))  # 1 s segments until a window says otherwise
    w.push(_window(seconds=0.5))
    assert w._base is not None and w._base.shape == w._ema.shape  # both 2 Hz bins
    w.push(_window(seconds=2.0))  # back to 1 s segments
    assert w._base.shape == w._ema.shape


def test_a_window_a_sample_longer_keeps_the_segment(qt_app, monkeypatch):
    from mne_rt.viz import PSDPlot

    w = PSDPlot(_info())
    w.set_baseline(_window(seconds=30), n_times=62)
    calls = []
    monkeypatch.setattr(w, "_use_segment", lambda n: calls.append(n))
    w.push(_window()[:, :63])
    assert calls == []


def test_range_band_smoothing_and_relative_from_the_panel(qt_app):
    from mne_rt.viz import PSDPlot

    w = PSDPlot(_info(), fmin=1, fmax=40)
    assert not w._region.isVisible() and w._band is None
    w.set_baseline(_window(seconds=30, amp=5e-6), n_times=256)
    w.push(_window())
    w._fmin_box.setValue(5.0)
    w._fmax_box.setValue(20.0)
    freqs = w._lines[0][1].getData()[0]
    assert freqs[0] >= 5 and freqs[-1] <= 20
    w._fmax_box.setValue(4.0)  # below fmin: kept until the other edge moves
    assert w._fmax == 20.0
    w._band_on.setChecked(True)  # 8-13 Hz by default
    assert w._band == (8.0, 13.0) and w._region.isVisible()
    w._band_hi.setValue(12.0)
    assert tuple(w._region.getRegion()) == (8.0, 12.0)
    w._region.setRegion((9.0, 11.0))
    w._region.sigRegionChangeFinished.emit(w._region)
    assert w._band == (9.0, 11.0) and w._band_lo.value() == 9.0
    w._band_on.setChecked(False)
    assert w._band is None
    w._set_smoothing(100)
    assert w._alpha == 1.0
    w._scale.setCurrentIndex(2)  # relative to the baseline
    rel = w._lines[0][1].getData()[1]
    alpha = np.argmin(np.abs(w._lines[0][1].getData()[0] - 10))
    assert rel[alpha] > 6  # four times the baseline's amplitude
    assert w._lines[0][0].getData()[0] is None or len(w._lines[0][0].getData()[0]) == 0


def test_a_baseline_shorter_than_a_segment_is_not_drawn(qt_app):
    from mne_rt.viz import PSDPlot

    w = PSDPlot(_info())
    w.set_baseline(_window(seconds=0.5))
    w.push(_window(seconds=1.0))
    assert w._base is None and w._ema is not None


def test_fmax_is_clipped_to_nyquist(qt_app):
    from mne_rt.viz import PSDPlot

    w = PSDPlot(_info(), fmax=500)
    assert w._fmax == SFREQ / 2


def test_a_short_window_matches_its_baseline_grid(qt_app):
    from mne_rt.viz import PSDPlot

    w = PSDPlot(_info())
    w.set_baseline(_window(seconds=1.0), n_times=256)
    w.push(_window()[:, :4])  # a 4-sample segment: the baseline is recomputed at it
    assert w._nper == 4
    assert w._freqs.shape == (3,)
    assert w._ema.shape == w._base.shape == (len(w._rows), 3)


def test_peaks_follow_the_relative_curve(qt_app):
    from mne_rt.viz import PSDPlot

    t = np.arange(256) / SFREQ
    baseline = np.zeros((len(NAMES), t.size))
    window = np.zeros_like(baseline)
    baseline[:6] = 20e-6 * np.sin(2 * np.pi * 20 * t) + 0.2e-6 * np.sin(2 * np.pi * 10 * t)
    window[:6] = 10e-6 * np.sin(2 * np.pi * 20 * t) + 5e-6 * np.sin(2 * np.pi * 10 * t)
    w = PSDPlot(_info(), fmin=2, fmax=40, display_smoothing=1.0)
    w.set_baseline(baseline, n_times=256)
    w.push(window)
    assert w._peaks["Average"] == pytest.approx(20.0, abs=0.1)
    w._scale.setCurrentIndex(2)  # relative to the baseline
    assert w._peaks["Average"] == pytest.approx(10.0, abs=1.0)

    no_base = PSDPlot(_info(), fmin=2, fmax=40, display_smoothing=1.0)
    no_base.push(window)
    assert no_base._peaks["Average"] == pytest.approx(20.0, abs=0.1)
    no_base._scale.setCurrentIndex(2)
    assert no_base._peaks["Average"] is None
    x = no_base._lines[0][1].getData()[0]
    assert x is None or len(x) == 0
