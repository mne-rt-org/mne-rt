"""Unit tests for NF modality computations with synthetic data."""

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import mne_rt
from mne_rt.tests._helpers import _prepared_modality as _prepared

# Synthetic EEG-like data: 64 channels, 500 Hz, 1 second
RNG = np.random.default_rng(42)
SFREQ = 500.0
N_CHANNELS = 64
N_TIMES = int(SFREQ)  # 1 second
DATA = RNG.standard_normal((N_CHANNELS, N_TIMES)).astype(np.float64)


@pytest.fixture(autouse=True)
def _fresh_rng():
    """Each test draws its alpha EEG from a generator of its own, seeded the same, so its
    data does not depend on which tests ran before it."""
    global _RNG_ALPHA
    _RNG_ALPHA = np.random.default_rng(42)


# Helpers for SCP / PAF / connectivity_ratio (synthetic alpha-band signal)

_SFREQ_ALPHA = 256.0
_DURATION_ALPHA = 2.0
_N_SAMPLES_ALPHA = int(_SFREQ_ALPHA * _DURATION_ALPHA)
_N_CHANNELS_ALPHA = 4
_RNG_ALPHA = np.random.default_rng(42)


def _make_alpha_eeg(n_ch=_N_CHANNELS_ALPHA, n_samp=_N_SAMPLES_ALPHA, sfreq=_SFREQ_ALPHA, freq=10.0):
    """Return a synthetic EEG-like array with a sinusoidal alpha component."""
    t = np.arange(n_samp) / sfreq
    signal = np.sin(2 * np.pi * freq * t)
    noise = _RNG_ALPHA.standard_normal((n_ch, n_samp)) * 0.1
    return signal[np.newaxis, :] + noise


def _make_dummy_modality_mixin(sfreq=_SFREQ_ALPHA, data=None, ch_names=None, data_type="eeg"):
    """Build a minimal _ModalityMixin-like object for testing prep/compute."""
    import mne

    from mne_rt.modalities import _ModalityMixin

    class _Dummy(_ModalityMixin):
        pass

    obj = _Dummy()
    n_ch = _N_CHANNELS_ALPHA if data is None else data.shape[0]
    if ch_names is None:
        ch_names = [f"EEG{i:03d}" for i in range(n_ch)]

    obj.rec_info = mne.create_info(ch_names=ch_names, sfreq=sfreq, ch_types="eeg")
    obj._sfreq = sfreq
    obj.data_type = data_type
    obj.winsize = _DURATION_ALPHA
    obj.picks = None
    obj.params = {}
    obj.raw_baseline = None
    return obj


@pytest.fixture()
def nf_obj(tmp_path):
    """Minimal RTStream-like object with only the mixin methods wired up."""

    import mne

    from mne_rt.modalities import _ModalityMixin

    # Minimal mne.Info-like object with the channel names
    ch_names = [f"EEG{i:03d}" for i in range(N_CHANNELS)]
    info = mne.create_info(ch_names=ch_names, sfreq=SFREQ, ch_types="eeg")

    class _Fake(_ModalityMixin):
        def __init__(self):
            self._sfreq = SFREQ
            self.data_type = "eeg"
            self.config_file = None
            self._modality_params = {}
            self.rec_info = info
            self.winsize = N_TIMES / SFREQ  # 1 s, matching DATA

        @property
        def modality_params(self):
            return self._modality_params

        @modality_params.setter
        def modality_params(self, v):
            self._modality_params = v or {}

    return _Fake()


def _call_modality(nf_obj, mod_name, data):
    return _prepared(nf_obj, mod_name, n_times=data.shape[-1]).timed(data)


@pytest.mark.parametrize(
    "modality, low, high",
    [
        ("sensor_power", 0.0, np.inf),
        ("band_ratio", -np.inf, np.inf),
        ("entropy", -np.inf, np.inf),
        ("hjorth", -np.inf, np.inf),
        ("spectral_centroid", 0.0, SFREQ / 2),
        # Regression: it had defaults but no _instantaneous_phase.
        ("instantaneous_phase", -np.pi, np.pi),
        # Generic channel names: no left/right pair is found, which may read 0.
        ("laterality", -np.inf, np.inf),
    ],
)
def test_each_modality_gives_one_value_from_its_config(nf_obj, modality, low, high):
    """Through the real config, prep and compute path, as record_main calls it."""
    val, delay = _call_modality(nf_obj, modality, DATA)
    assert isinstance(val, float) and np.isfinite(val)
    assert low <= val <= high
    assert delay >= 0


@pytest.mark.parametrize("method", ["Spectral", "SVD", "AppEn", "SampEn"])
def test_entropy_is_the_entropy_and_higher_for_noise(method):
    """Regression: entropy returned its value minus 2, so approximate and
    sample entropy, which lie below 1, read negative."""
    obj = _make_dummy_modality_mixin()
    n_ch, rng = len(obj.rec_info["ch_names"]), np.random.default_rng(0)
    t = np.arange(int(obj._sfreq)) / obj._sfreq
    rhythm = 1e-5 * np.tile(np.sin(2 * np.pi * 10 * t), (n_ch, 1))
    rhythm += 1e-7 * rng.standard_normal(rhythm.shape)
    noise = 1e-5 * rng.standard_normal(rhythm.shape)
    entropy = _prepared(obj, "entropy", {"method": method}, n_times=rhythm.shape[-1])
    regular, _ = entropy.timed(rhythm)
    irregular, _ = entropy.timed(noise)
    assert np.isfinite([regular, irregular]).all()
    assert 0 < regular < irregular


def test_spectral_entropy_leaves_out_a_flat_channel(nf_obj):
    """A flat channel has no spectrum to normalise; it made every value NaN."""
    data = DATA.copy()
    data[0] = 0.0
    val, _ = _call_modality(nf_obj, "entropy", data)
    assert np.isfinite(val)


def test_hjorth_reports_mobility_in_hz_or_complexity():
    """Regression: hjorth averaged mobility (rad/sample) and complexity
    (unitless). A 10 Hz sine has mobility 10 Hz and complexity 1."""
    obj = _make_dummy_modality_mixin()
    t = np.arange(int(4 * obj._sfreq)) / obj._sfreq
    data = np.tile(np.sin(2 * np.pi * 10 * t), (len(obj.rec_info["ch_names"]), 1))
    for measure, expected in [("mobility", 10.0), ("complexity", 1.0)]:
        val, _ = _prepared(obj, "hjorth", {"measure": measure}, data.shape[-1]).timed(data)
        assert val == pytest.approx(expected, rel=0.02)
    with pytest.raises(ValueError, match="mobility"):
        _prepared(obj, "hjorth", {"measure": "activity"})


def test_instantaneous_phase_tracks_a_known_oscillation(nf_obj):
    """Phase of a pure sine is reproducible and shifts with the sine's own."""
    phase = _prepared(nf_obj, "instantaneous_phase", n_times=N_TIMES)
    t = np.arange(N_TIMES) / SFREQ
    base = np.tile(np.sin(2 * np.pi * 10.0 * t), (N_CHANNELS, 1))
    shifted = np.tile(np.sin(2 * np.pi * 10.0 * t + np.pi / 2), (N_CHANNELS, 1))

    val_a, _ = phase.timed(base)
    val_b, _ = phase.timed(base.copy())
    val_c, _ = phase.timed(shifted)

    assert val_a == pytest.approx(val_b)  # deterministic
    assert val_a != pytest.approx(val_c)  # sensitive to the input phase


def _pink_eeg(n_ch, n_samp, sfreq, freq, rng, amplitude=8e-6):
    """1/f noise plus a sinusoid at ``freq``, at EEG scale (V)."""
    freqs = np.fft.rfftfreq(n_samp, 1 / sfreq)
    white = rng.standard_normal((n_ch, n_samp))
    pink = np.fft.irfft(np.fft.rfft(white) / np.sqrt(np.maximum(freqs, 1)), n=n_samp)
    t = np.arange(n_samp) / sfreq
    return 20e-6 * pink / pink.std() + amplitude * np.sin(2 * np.pi * freq * t)


@pytest.mark.parametrize("freq", [9.0, 10.3, 11.8])  # on a 0.5 Hz bin, and between
def test_argmax_freq_finds_the_peak(freq):
    """Regression: each window's spectrum was |FFT/N|², in V² per bin, and the 1/f
    background subtracted from it was fitted on the baseline's Welch PSD, in
    V²/Hz. What was left was mostly negative, the Gaussian fit failed, and every
    window read 0 Hz."""
    import mne

    sfreq, rng = 256.0, np.random.default_rng(0)
    obj = _make_dummy_modality_mixin(sfreq=sfreq)
    baseline = _pink_eeg(4, int(20 * sfreq), sfreq, 10.0, rng)
    obj.raw_baseline = mne.io.RawArray(baseline, obj.rec_info, verbose=False)
    argmax = _prepared(obj, "argmax_freq", {"frange": [7, 13]})

    window = _pink_eeg(4, int(obj.winsize * sfreq), sfreq, freq, rng)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # a failed fit warns and returns 0 Hz
        val, _ = argmax.timed(window)
    assert val == pytest.approx(freq, abs=0.15)

    # Below the baseline's background, with no rhythm: no peak, and no value
    # outside the band (the unbounded fit could return a dip's or any centre).
    quiet = 0.3 * _pink_eeg(4, int(obj.winsize * sfreq), sfreq, freq, rng, amplitude=0)
    with pytest.warns(RuntimeWarning, match="no peak"):
        val, _ = argmax.timed(quiet)
    assert val == 0.0


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_individual_peak_power_takes_the_strongest_peak(seed):
    """Regression: with more than one baseline peak in the band (a 10 Hz rhythm
    on noise often shows several), the centre fell back to the band's middle."""
    import mne

    from mne_rt._params import get_params

    obj = _make_dummy_modality_mixin()
    rng = np.random.default_rng(seed)
    data = _pink_eeg(4, int(20 * _SFREQ_ALPHA), _SFREQ_ALPHA, 10.0, rng)
    obj.raw_baseline = mne.io.RawArray(data, obj.rec_info, verbose=False)
    modality = _prepared(obj, "individual_peak_power", {"frange": [8, 14]})
    assert modality.cf == pytest.approx(10.0, abs=0.2)


@pytest.mark.parametrize(
    "modality, frange, match",
    [
        ("argmax_freq", [0, 13], "strictly between"),
        ("argmax_freq", [10, 10.5], "at least 3"),
        ("argmax_freq", [8, 13], "baseline recording"),
        ("individual_peak_power", [8, 13], "baseline"),
    ],
)
def test_peak_modalities_refuse_what_they_cannot_compute(modality, frange, match):
    obj = _make_dummy_modality_mixin()
    if match not in ("baseline recording", "baseline"):
        import mne

        rng = np.random.default_rng(0)
        data = _pink_eeg(4, int(10 * _SFREQ_ALPHA), _SFREQ_ALPHA, 10.0, rng)
        obj.raw_baseline = mne.io.RawArray(data, obj.rec_info, verbose=False)
    with pytest.raises((ValueError, RuntimeError), match=match):
        _prepared(obj, modality, {"frange": frange})


@pytest.mark.parametrize(
    "modality, params, param",
    [
        ("sensor_power", {"frange": [10.2, 10.6]}, "frange"),
        ("sensor_power", {"frange": [10.6, 10.9], "method": "multitaper"}, "frange"),
        ("band_ratio", {"frange_2": [4.2, 4.6]}, "frange_2"),
        ("erd_ers", {"frange": [13, 8]}, "frange"),
        ("laterality", {"frange": [10.2, 10.6]}, "frange"),
        ("laterality_erd_ers", {"frange": [10.2, 10.6]}, "frange"),
        ("sensor_power", {"method": "wavelet"}, "frange"),
    ],
)
def test_a_band_the_windows_cannot_resolve_is_refused_before_the_session(modality, params, param):
    """#242: it raised on the session's first window."""
    import mne

    obj = _make_dummy_modality_mixin()
    data = _pink_eeg(4, int(10 * _SFREQ_ALPHA), _SFREQ_ALPHA, 10.0, np.random.default_rng(0))
    obj.raw_baseline = mne.io.RawArray(data, obj.rec_info, verbose=False)
    match = (
        "must be .low, high." if params.get("frange") == [13, 8] else "cannot be computed on 2 s"
    )
    with pytest.raises(ValueError, match=rf"{modality}: {param}=.* {match}"):
        _prepared(obj, modality, params)


def test_erd_ers_needs_baseline(nf_obj):
    """erd_ers_prep requires baseline_power — check the error is meaningful."""
    with pytest.raises((AttributeError, RuntimeError)):
        _call_modality(nf_obj, "erd_ers", DATA)


# decode — RTDecode-backed "decode" modality


def _fit_decoder_for(nf_obj, n_channels=N_CHANNELS, n_times=N_TIMES, n_components=2):
    from mne_rt import RTDecode

    rng = np.random.default_rng(0)
    X = rng.standard_normal((20, n_channels, n_times))
    y = np.array([0, 1] * 10)
    return RTDecode(info=nf_obj.rec_info, n_components=n_components).fit(X, y, verbose=False)


class TestDecodeModality:
    def test_decode_without_decoder_raises(self, nf_obj):
        with pytest.raises(RuntimeError, match="set_decoder"):
            _call_modality(nf_obj, "decode", DATA)

    def test_decode_with_unfitted_decoder_raises(self, nf_obj):
        from mne_rt import RTDecode

        nf_obj.decoder = RTDecode(info=nf_obj.rec_info, n_components=2)
        with pytest.raises(RuntimeError, match="fit"):
            _call_modality(nf_obj, "decode", DATA)

    def test_decode_proba_output(self, nf_obj):
        nf_obj.decoder = _fit_decoder_for(nf_obj)

        val, delay = _call_modality(nf_obj, "decode", DATA)
        assert isinstance(val, float)
        assert 0.0 <= val <= 1.0
        assert delay >= 0

    def test_decode_class_index_out_of_range_raises(self, nf_obj):
        nf_obj.decoder = _fit_decoder_for(nf_obj)  # binary decoder: classes_ = [0, 1]

        with pytest.raises(ValueError, match="class_index"):
            _prepared(nf_obj, "decode", {"class_index": 5})

    def test_decode_channel_count_mismatch_raises(self, nf_obj):
        # Decoder fit on half as many channels as the session provides.
        nf_obj.decoder = _fit_decoder_for(nf_obj, n_channels=N_CHANNELS // 2)

        with pytest.raises(ValueError, match="channels"):
            _prepared(nf_obj, "decode")

    def test_decode_without_predict_proba_raises(self, nf_obj):
        from sklearn.svm import LinearSVC

        from mne_rt import RTDecode

        rng = np.random.default_rng(0)
        X = rng.standard_normal((20, N_CHANNELS, N_TIMES))
        y = np.array([0, 1] * 10)
        nf_obj.decoder = RTDecode(info=nf_obj.rec_info, estimator=LinearSVC(), n_components=2).fit(
            X, y, verbose=False
        )

        with pytest.raises(AttributeError, match="predict_proba"):
            _prepared(nf_obj, "decode")


# SCP — Slow Cortical Potentials


class TestSCPModality:
    def _scp(self, **params):
        return _prepared(_make_dummy_modality_mixin(), "scp", params)

    @pytest.mark.parametrize("highpass", [0.0, 0.1])
    def test_a_highpass_is_built_only_when_asked_for(self, highpass):
        scp = self._scp(highpass=highpass)
        assert scp._sos_lp is not None
        assert (scp._sos_hp is None) == (highpass == 0.0)

    @pytest.mark.parametrize("reference", ["mean", "median"])
    def test_compute_returns_float(self, reference):
        val, _ = self._scp(reference=reference).timed(_make_alpha_eeg())
        assert isinstance(val, float) and np.isfinite(val)

    @pytest.mark.parametrize(
        "params",
        [
            {"reference": "mode"},
            {"baseline": "block"},
            {"trial_markers": ["cue"]},
            {"baseline": "trial", "trial_markers": []},
            {"baseline": "trial", "trial_markers": "cue"},
            {"baseline": "trial", "trial_markers": 1},
            {"baseline": "trial", "trial_markers": {"cue": 1}},
        ],
    )
    def test_what_it_cannot_compute_is_refused_before_the_session(self, params):
        with pytest.raises(ValueError, match="scp's"):
            self._scp(**params)

    def test_scp_suppresses_alpha(self):
        """SCP (LP at 1 Hz) should have near-zero mean for a 10 Hz signal."""
        val, _ = self._scp(highpass=0.0, lowpass=1.0).timed(_make_alpha_eeg(freq=10.0))
        assert abs(val) < 1.0

    def test_scp_captures_dc_shift(self):
        """SCP should detect a DC offset in the signal."""
        val, _ = self._scp().timed(_make_alpha_eeg() + 5.0)
        assert abs(val) > 1.0


# PAF — Peak Alpha Frequency tracking


class TestPAFModality:
    def _paf(self, winsize=None, **params):
        obj = _make_dummy_modality_mixin()
        if winsize is not None:
            obj.winsize = winsize
        return _prepared(obj, "peak_alpha_freq", params)

    def test_the_estimate_starts_and_stays_in_the_band(self):
        paf = self._paf(frange=[8.0, 12.0])
        assert 8.0 <= paf._paf <= 12.0
        val, _ = paf.timed(_make_alpha_eeg(freq=10.0))
        assert isinstance(val, float) and 8.0 <= val <= 12.0
        assert paf._paf == val  # the state it keeps

    def test_resolution_follows_the_window(self):
        """Regression: Welch segments were capped at 256 samples, 1 Hz at
        256 Hz, whatever the window; a 4 s window now resolves 0.25 Hz."""
        paf = self._paf(winsize=4.0, frange=[8.0, 13.0], smoothing=0.0)
        t = np.arange(int(4 * _SFREQ_ALPHA)) / _SFREQ_ALPHA
        data = np.tile(np.sin(2 * np.pi * 10.25 * t), (_N_CHANNELS_ALPHA, 1))
        val, _ = paf.timed(data)
        assert val == pytest.approx(10.25, abs=0.01)

    def test_paf_ema_smoothing(self):
        """High smoothing should make PAF change slowly between windows."""
        smooth, instant = self._paf(smoothing=0.99), self._paf(smoothing=0.0)
        data = _make_alpha_eeg(freq=10.0)
        smooth._paf = instant._paf = 8.0  # a very different starting estimate
        for _ in range(2):
            val_s, _ = smooth.timed(data)
            val_i, _ = instant.timed(data)
        assert abs(val_s - 8.0) < abs(val_i - 8.0)


# Connectivity Ratio


class TestConnectivityRatioModality:
    def _ratio(self, **params):
        obj = _make_dummy_modality_mixin(ch_names=["C3", "C4", "F3", "F4"])
        return _prepared(obj, "connectivity_ratio", params)

    def test_compute_returns_float(self):
        data = _make_alpha_eeg(n_ch=4, n_samp=int(_SFREQ_ALPHA * 2))
        val, dt = self._ratio().timed(data)
        assert isinstance(val, float)
        assert np.isfinite(val)
        assert val >= 0.0  # ratio of coherences is non-negative

    def test_missing_channel_raises(self):
        with pytest.raises(ValueError, match="not found"):
            self._ratio(channels_num=["C3", "Cz"])  # Cz not in ch_names


# Connectivity: imcoh and n_cycles


def _connectivity_channels(nf_obj):
    """First two real channel names, as the config's [ [a,b], [c,d] ] pair form."""
    names = nf_obj.rec_info["ch_names"]
    return [[names[0], names[1]], [names[2], names[3]]]


def test_sensor_connectivity_imcoh_runs(nf_obj):
    """imcoh used to raise KeyError from spectral_connectivity_time. And its
    imaginary part must be extracted, not left complex."""
    params = {"channels": _connectivity_channels(nf_obj), "method": "imcoh"}
    conn = _prepared(nf_obj, "sensor_connectivity", params)
    assert conn._method == "cohy"  # remapped
    assert conn._take_imag is True
    val, _ = conn.timed(DATA)
    assert isinstance(val, float)
    assert np.isfinite(val)
    assert not isinstance(val, complex)
    assert abs(val) <= 1.0 + 1e-9


def test_sensor_connectivity_imcoh_detects_phase_lag(nf_obj):
    """Guards against silently returning 0.

    ``get_data(output="dense")`` allocates a real array and discards the
    imaginary part, so a naive implementation yields exactly 0.0 for every
    window.  Two channels with a genuine non-zero phase lag must produce a
    non-zero imaginary coherence.
    """
    from mne_rt._params import get_params

    n = N_TIMES
    t = np.arange(n) / SFREQ
    rng = np.random.default_rng(11)
    lagged = np.zeros((N_CHANNELS, n))
    lagged[0] = np.sin(2 * np.pi * 10 * t) + 0.3 * rng.standard_normal(n)
    lagged[1] = np.sin(2 * np.pi * 10 * t + 1.2) + 0.3 * rng.standard_normal(n)
    lagged[2:] = 0.3 * rng.standard_normal((N_CHANNELS - 2, n))

    names = nf_obj.rec_info["ch_names"]
    params = {"channels": [[names[0], names[1]]], "method": "imcoh"}
    val, _ = _prepared(nf_obj, "sensor_connectivity", params).timed(lagged)
    assert abs(val) > 0.05, f"imcoh collapsed to {val!r} — imaginary part lost?"


def test_sensor_connectivity_imcoh_near_zero_for_zero_lag(nf_obj):
    """The complement: zero-lag (volume-conduction-like) coupling gives ~0."""
    from mne_rt._params import get_params

    n = N_TIMES
    t = np.arange(n) / SFREQ
    rng = np.random.default_rng(12)
    common = np.sin(2 * np.pi * 10 * t)
    synced = np.zeros((N_CHANNELS, n))
    synced[0] = common + 0.05 * rng.standard_normal(n)
    synced[1] = common + 0.05 * rng.standard_normal(n)
    synced[2:] = 0.3 * rng.standard_normal((N_CHANNELS - 2, n))

    names = nf_obj.rec_info["ch_names"]
    params = {"channels": [[names[0], names[1]]], "method": "imcoh"}
    val, _ = _prepared(nf_obj, "sensor_connectivity", params).timed(synced)
    assert abs(val) < 0.2


def test_sensor_connectivity_theta_rejected_at_default_n_cycles(nf_obj):
    """5 cycles at 4 Hz needs 1.25 s; the 1 s window must be refused up front."""
    params = {"channels": _connectivity_channels(nf_obj), "frange": [4, 8]}
    with pytest.raises(ValueError, match="winsize"):
        _prepared(nf_obj, "sensor_connectivity", params)


def test_sensor_connectivity_theta_works_with_auto_n_cycles(nf_obj):
    params = {"channels": _connectivity_channels(nf_obj), "frange": [4, 8], "n_cycles": "auto"}
    val, _ = _prepared(nf_obj, "sensor_connectivity", params).timed(DATA)
    assert np.isfinite(val)


def test_connectivity_ratio_imcoh_runs():
    """connectivity_ratio shares the same imcoh remapping."""
    data = _make_alpha_eeg()
    obj = _make_dummy_modality_mixin(data=data, ch_names=["C3", "C4", "F3", "F4"])
    ratio = _prepared(obj, "connectivity_ratio", {"method": "imcoh"}, data.shape[-1])
    assert ratio._method == "cohy"
    assert ratio._take_imag is True
    val, _ = ratio.timed(data)
    assert isinstance(val, float)
    assert np.isfinite(val)


# Source modalities: inverse-operator lookup


def test_get_inverse_operator_prefers_in_memory(nf_obj):
    sentinel = object()
    nf_obj.inv = sentinel
    assert nf_obj._get_inverse_operator() is sentinel


def test_get_inverse_operator_missing_raises_actionable_error(nf_obj, tmp_path):
    """Previously this raised AttributeError on the never-assigned `self.visit`."""
    nf_obj.inv = None
    nf_obj.subject_id = "01"
    nf_obj.session = "01"
    nf_obj.subject_dir = tmp_path
    (tmp_path / "inv").mkdir()
    with pytest.raises(RuntimeError, match="record_baseline"):
        nf_obj._get_inverse_operator()


def test_get_inverse_operator_reads_bids_stem(nf_obj, tmp_path, monkeypatch):
    """The read path must match the stem compute_inv_operator() writes."""
    import mne_rt.modalities as modalities

    nf_obj.inv = None
    nf_obj.subject_id = "P01"
    nf_obj.session = "02"
    nf_obj.subject_dir = tmp_path
    (tmp_path / "inv").mkdir()
    expected = tmp_path / "inv" / "sub-P01_ses-02_task-baseline_inv.fif"
    expected.touch()

    seen = {}

    def _fake_read(fname):
        seen["fname"] = fname
        return "inverse-operator"

    monkeypatch.setattr(modalities, "read_inverse_operator", _fake_read)
    assert nf_obj._get_inverse_operator() == "inverse-operator"
    assert str(seen["fname"]) == str(expected)


# ROI-kernel caching


class _FakeROI:
    def __init__(self, name):
        self.name = name


class _CountingModel:
    """Stands in for SourceModel, counting how often the kernel is built."""

    def __init__(self):
        self.n_builds = 0

    def roi_kernel(self, rois, mri_resolution):
        self.n_builds += 1
        # Includes members, so two same-named ROIs over different labels give
        # different kernels -- as they would in reality.
        return ("kernel", tuple((r.name, getattr(r, "members", ())) for r in rois), mri_resolution)


def test_roi_kernel_is_built_once_per_distinct_request():
    """Several bands of one measure ask for an identical kernel.

    Building it is the expensive part of source preparation, so it must be
    shared rather than repeated per instance.
    """
    from mne_rt.modalities import _ModalityMixin

    obj = _ModalityMixin()
    model = _CountingModel()
    rois = [_FakeROI("broca"), _FakeROI("wernicke")]

    first = obj._get_roi_kernel(model, rois, True)
    second = obj._get_roi_kernel(model, list(rois), True)
    assert second is first
    assert model.n_builds == 1

    # A different ROI set, or a different resolution, is a different kernel.
    obj._get_roi_kernel(model, [_FakeROI("broca")], True)
    obj._get_roi_kernel(model, rois, False)
    assert model.n_builds == 3


def test_roi_kernel_cache_is_per_model():
    from mne_rt.modalities import _ModalityMixin

    obj = _ModalityMixin()
    rois = [_FakeROI("broca")]
    model_a, model_b = _CountingModel(), _CountingModel()
    obj._get_roi_kernel(model_a, rois, True)
    obj._get_roi_kernel(model_b, rois, True)
    assert model_a.n_builds == model_b.n_builds == 1


def test_roi_kernel_cache_distinguishes_same_named_rois():
    """Two ROIs may share a name but cover different labels.

    Keying on the name alone would hand the second instance the first one's
    kernel, silently measuring the wrong region.
    """
    from mne_rt.modalities import _ModalityMixin
    from mne_rt.source import ROI

    obj = _ModalityMixin()
    model = _CountingModel()
    left = [ROI(name="target", members=("Left-Hippocampus",), kind="volume")]
    right = [ROI(name="target", members=("Right-Hippocampus",), kind="volume")]

    k_left = obj._get_roi_kernel(model, left, True)
    k_right = obj._get_roi_kernel(model, right, True)
    assert model.n_builds == 2
    assert k_left != k_right


def test_roi_kernel_cache_holds_its_model_alive():
    """The cache must not key on an address a later model could reuse."""
    from mne_rt.modalities import _ModalityMixin

    obj = _ModalityMixin()
    rois = [_FakeROI("broca")]
    model = _CountingModel()
    obj._get_roi_kernel(model, rois, True)
    # A cache keyed by id() could match a new model that reused the address.
    assert any(model is key[0] for key in obj._roi_kernels)


def test_cfc_says_what_to_install_when_pactools_cannot_import(monkeypatch):
    import sys

    monkeypatch.setitem(sys.modules, "pactools", None)
    with pytest.raises(ImportError, match=r"scipy<2"):
        _prepared(_make_dummy_modality_mixin(), "cfc_sensor")


def test_cfc_prints_nothing_per_window(capsys):
    """pactools' progress bar went to the terminal on every window."""
    try:  # ImportError, not only a missing module: pactools needs scipy's interp2d
        import pactools  # noqa: F401
    except ImportError:
        pytest.skip("pactools cannot be imported")
    cfc = _prepared(_make_dummy_modality_mixin(), "cfc_sensor", {"frange_1": [4, 8]})
    capsys.readouterr()
    cfc.timed(_make_alpha_eeg()[:1])
    assert capsys.readouterr().out == ""


# Per-pair values for the connectivity viewer


def test_edge_values_are_the_float_they_were():
    """Everything downstream (z-score, EMA, protocols, saving) sees a float."""
    from mne_rt.modalities import EdgeValues

    v = EdgeValues(0.5, [0.25, 0.75], [("C3", "C4"), ("F3", "F4")], "coh", space="sensor")
    assert v == 0.5 and isinstance(v, float)
    assert type(v * 2) is float and type(float(v)) is float
    np.testing.assert_array_equal(v.edges, [0.25, 0.75])
    assert v.labels == [("C3", "C4"), ("F3", "F4")]


def test_sensor_connectivity_reports_its_pairs(nf_obj):
    channels = _connectivity_channels(nf_obj)
    val, delay = _prepared(nf_obj, "sensor_connectivity", {"channels": channels}).timed(DATA)
    assert isinstance(val, float)
    assert np.isfinite(val)
    assert delay >= 0
    assert val.labels == [tuple(p) for p in channels]
    assert val.edges.shape == (2,)
    assert float(val) == pytest.approx(val.edges.mean())
    assert val.space == "sensor" and val.metric == "coh"


def test_sensor_graph_uses_the_configured_pairs_and_their_weights(nf_obj, monkeypatch):
    """It paired the first pair's channels with the second's (C3-F3, C4-F4 for
    [[C3, C4], [F3, F4]]), and graph_matrix[array([i, j])] took two whole rows:
    the value averaged 2 x n_channels weights rather than the configured edges."""
    from mne_rt import modalities

    names = nf_obj.rec_info["ch_names"]
    n = len(names)
    graph = np.arange(n * n, dtype=float).reshape(n, n)
    monkeypatch.setattr(modalities, "learn_graph", lambda *a, **k: graph)
    channels = [[names[0], names[1]], [names[2], names[3]]]
    val, _ = _prepared(nf_obj, "sensor_graph", {"channels": channels}).timed(DATA)
    assert val.labels == [(names[0], names[1]), (names[2], names[3])]
    np.testing.assert_array_equal(val.edges, [graph[0, 1], graph[2, 3]])
    assert float(val) == pytest.approx((graph[0, 1] + graph[2, 3]) / 2)


def test_connectivity_ratio_reports_both_pairs(nf_obj):
    names = nf_obj.rec_info["ch_names"]
    params = {"channels_num": [names[0], names[1]], "channels_den": [names[2], names[3]]}
    val, _ = _prepared(nf_obj, "connectivity_ratio", params).timed(DATA)
    num, den = val.edges
    assert float(val) == pytest.approx(num / (den + 1e-30))
    assert val.labels == [(names[0], names[1]), (names[2], names[3])]


def test_edge_values_survive_copy_and_pickle():
    import copy
    import pickle

    from mne_rt.modalities import EdgeValues

    v = EdgeValues(0.5, [0.25, 0.75], [("C3", "C4"), ("F3", "F4")], "coh", space="sensor")
    for w in (copy.copy(v), copy.deepcopy(v), pickle.loads(pickle.dumps(v))):
        assert w == 0.5 and w.labels == v.labels
        np.testing.assert_array_equal(w.edges, v.edges)


def test_sensor_graph_explains_the_pair_format(nf_obj):
    names = nf_obj.rec_info["ch_names"]
    old_form = {"channels": [names[:3], names[3:6]]}  # two lists, paired by position
    with pytest.raises(ValueError, match=r"\[ch_A, ch_B\] pairs"):
        _prepared(nf_obj, "sensor_graph", old_form)


def test_graph_learning_solves_graphs_of_more_than_two_nodes():
    """The solver path raised on any graph of 3+ nodes: sensor_graph could not
    run on a real recording. Two signals sharing a rhythm get the strongest edge."""
    from mne_rt._graph import log_degree_barrier

    rng = np.random.default_rng(0)
    t = np.arange(250) / 250.0
    signals = rng.standard_normal((6, 250))
    shared = 3 * np.sin(2 * np.pi * 10 * t)
    signals[1] += shared
    signals[4] += shared
    g = log_degree_barrier(signals, dist_type="sqeuclidean", alpha=1, beta=1)
    assert g.shape == (6, 6) and np.allclose(g, g.T)
    assert g.min() >= 0 and g.max() == pytest.approx(1.0)
    assert g[1, 4] == pytest.approx(g.max())


@pytest.fixture()
def fake_mne_connectivity(monkeypatch):
    """Install a stand-in mne_connectivity; the learner lookup is cached, so reset it."""
    import types

    from mne_rt import _graph as tools

    def install(**attrs):
        monkeypatch.setitem(sys.modules, "mne_connectivity", types.SimpleNamespace(**attrs))
        tools._mne_learn_graph.cache_clear()

    yield install
    tools._mne_learn_graph.cache_clear()


def test_learn_graph_uses_mne_connectivity_s_learner(fake_mne_connectivity):
    """MNE-Connectivity's learn_graph when it is there, scaled to its strongest edge."""
    from mne_rt._graph import learn_graph

    calls = []

    class _Con:
        def __init__(self, dense):
            self._dense = dense

        def get_data(self, output):
            assert output == "dense"
            return self._dense

    def fake(signals, **kwargs):
        calls.append(kwargs)
        n = signals.shape[0]
        dense = np.full((n, n), 2.0)
        np.fill_diagonal(dense, 0.0)
        dense[0, 1] = dense[1, 0] = 4.0
        return _Con(dense)

    fake_mne_connectivity(learn_graph=fake)
    g = learn_graph(np.zeros((3, 10)), dist_type="sqeuclidean", alpha=1.0, beta=0.5)
    assert calls == [
        {"alpha": 1.0, "beta": 0.5, "metric": "sqeuclidean", "max_iter": 10000, "verbose": False}
    ]
    assert g.max() == 1.0 and g[0, 1] == 1.0 and g[0, 2] == 0.5


def test_learn_graph_falls_back_to_mne_rt_s_own(fake_mne_connectivity):
    from mne_rt import _graph as tools

    fake_mne_connectivity()  # an mne-connectivity without learn_graph
    signals = np.random.default_rng(0).standard_normal((4, 100))
    np.testing.assert_allclose(
        tools.learn_graph(signals),
        tools.log_degree_barrier(signals, dist_type="sqeuclidean", alpha=1.0, beta=1.0),
    )


def test_a_window_of_bad_data_gives_no_graph():
    """Not a graph of zeros, which would read as a measured value."""
    from mne_rt._graph import learn_graph

    signals = np.random.default_rng(0).standard_normal((4, 100))
    signals[2, 50] = np.nan
    assert np.all(np.isnan(learn_graph(signals)))


def test_mne_rt_s_learner_matches_mne_connectivity_s():
    """Both scale distances by their mean: with the same alpha and beta they
    give the same graph (by the max, ours was about three times as dense)."""
    mne_connectivity = pytest.importorskip("mne_connectivity")
    if not hasattr(mne_connectivity, "learn_graph"):
        pytest.skip("mne-connectivity < 0.10 has no learn_graph")
    from scipy.signal import sosfiltfilt

    from mne_rt._graph import log_degree_barrier
    from mne_rt._spectral import butter_bandpass

    sos = butter_bandpass(8, 13, 250.0, order=5)
    x = sosfiltfilt(sos, np.random.default_rng(0).standard_normal((20, 250)))
    ours = log_degree_barrier(x, dist_type="sqeuclidean", alpha=1.0, beta=1.0)
    con = mne_connectivity.learn_graph(x, alpha=1.0, beta=1.0, max_iter=10000, verbose=False)
    theirs = np.asarray(con.get_data(output="dense")).reshape(20, 20)
    theirs = theirs / theirs.max()
    assert np.corrcoef(ours.ravel(), theirs.ravel())[0, 1] > 0.99
    assert np.abs(ours - theirs).max() < 0.05


def test_graph_modalities_check_alpha_and_beta_before_the_session(nf_obj):
    names = nf_obj.rec_info["ch_names"]
    params = {"channels": [[names[0], names[1]]], "alpha": 0}
    with pytest.raises(ValueError, match="alpha must be > 0"):
        _prepared(nf_obj, "sensor_graph", params)


def test_graph_modalities_need_three_nodes(nf_obj, monkeypatch):
    """Over two nodes a learned graph is one edge whose weight does not depend
    on the data (source_graph's default config had two ROIs: 1.0 every window)."""
    import types

    from mne_rt import modalities

    rois = [types.SimpleNamespace(name=n) for n in ("a-lh", "a-rh")]
    monkeypatch.setattr(
        modalities._SourceModality, "_prepare_source", lambda self, *a: setattr(self, "_rois", rois)
    )
    with pytest.raises(ValueError, match="at least three"):
        _prepared(nf_obj, "source_graph", {"rois": ["a-lh", "a-rh"], "pair": ["a-lh", "a-rh"]})

    names = nf_obj.rec_info["ch_names"]
    monkeypatch.setattr(type(nf_obj), "_acquired_ch_names", lambda self, **k: names[:2])
    with pytest.raises(ValueError, match="at least three"):
        _prepared(nf_obj, "sensor_graph", {"channels": [[names[0], names[1]]]})


def test_modality_mixin_is_deprecated():
    """Out of the API in 1.4: RTStream's private helpers, under a private name."""
    from mne_rt import RTStream, modalities

    with pytest.warns(FutureWarning, match="SessionContext"):
        old = modalities.ModalityMixin
    assert old is modalities._ModalityMixin and issubclass(RTStream, old)
    with pytest.raises(AttributeError):
        modalities.NotThere  # noqa: B018


# method_kw: the spectral estimate's options, as MNE's compute_psd(method_kw=)


def _with_baseline(seed=0):
    import mne

    obj = _make_dummy_modality_mixin()
    data = _pink_eeg(4, int(20 * _SFREQ_ALPHA), _SFREQ_ALPHA, 10.0, np.random.default_rng(seed))
    obj.raw_baseline = mne.io.RawArray(data, obj.rec_info, verbose=False)
    return obj


_BAND_POWER = ["sensor_power", "band_ratio", "erd_ers", "laterality", "laterality_erd_ers"]


@pytest.mark.parametrize("name", [*_BAND_POWER, "peak_alpha_freq"])
def test_method_kw_reaches_the_estimate(name):
    """A shorter Welch segment changes the value; the default is scipy's own."""
    window = _pink_eeg(4, int(_DURATION_ALPHA * _SFREQ_ALPHA), _SFREQ_ALPHA, 10.3, _RNG_ALPHA)
    default = _prepared(_with_baseline(), name).timed(window)[0]
    explicit = {"peak_alpha_freq": {"nperseg": 512}}.get(name, {"nperseg": 256})
    same = _prepared(_with_baseline(), name, {"method_kw": explicit}).timed(window)[0]
    short = _prepared(_with_baseline(), name, {"method_kw": {"nperseg": 64}}).timed(window)[0]
    assert same == pytest.approx(default)
    assert short != pytest.approx(default)


@pytest.mark.parametrize("name", [*_BAND_POWER, "peak_alpha_freq"])
def test_an_option_the_method_does_not_take_is_refused_before_the_session(name):
    with pytest.raises(TypeError, match="method_kw"):
        _prepared(_with_baseline(), name, {"method_kw": {"npreseg": 64}})


def test_method_kw_reaches_a_multitaper_and_an_fft_estimate():
    window = _pink_eeg(4, int(_DURATION_ALPHA * _SFREQ_ALPHA), _SFREQ_ALPHA, 10.0, _RNG_ALPHA)
    for method, kw in [
        ("multitaper", {"bandwidth": 8.0}),
        ("fft", {"window": "boxcar"}),
        ("welch", {"window": "boxcar"}),  # compute_bandpower's own window, for FFT, once
        ("periodogram", {"window": "hann"}),
    ]:
        params = {"method": method}
        default = _prepared(_with_baseline(), "sensor_power", params).timed(window)[0]
        given = _prepared(_with_baseline(), "sensor_power", {**params, "method_kw": kw})
        assert given.timed(window)[0] != pytest.approx(default)


def test_peak_alpha_freq_refuses_method_kw_with_its_fft():
    with pytest.raises(ValueError, match="takes none"):
        _prepared(_with_baseline(), "peak_alpha_freq", {"method": "fft", "method_kw": {"n": 8}})


@pytest.mark.parametrize("name", ["individual_peak_power", "argmax_freq"])
def test_method_kw_reaches_the_baseline_spectrum(name, monkeypatch):
    import mne

    seen = []
    compute_psd = mne.io.BaseRaw.compute_psd

    def spy(self, *args, **kwargs):
        seen.append(kwargs)
        return compute_psd(self, *args, **kwargs)

    monkeypatch.setattr(mne.io.BaseRaw, "compute_psd", spy)
    _prepared(_with_baseline(), name, {"method_kw": {"n_fft": 512}})
    assert seen and seen[-1]["n_fft"] == 512


def test_entropy_takes_its_spectral_estimate_s_options():
    window = _pink_eeg(4, int(_DURATION_ALPHA * _SFREQ_ALPHA), _SFREQ_ALPHA, 10.0, _RNG_ALPHA)
    obj = _make_dummy_modality_mixin()
    default = _prepared(obj, "entropy").timed(window)[0]
    short = _prepared(obj, "entropy", {"psd_method_kw": {"welch_n_per_seg": 64}}).timed(window)[0]
    assert short != pytest.approx(default)
    with pytest.raises(ValueError, match="psd_method_kw"):
        _prepared(obj, "entropy", {"psd_method_kw": {"bogus": 1}})


def test_welch_on_a_short_window_does_not_warn():
    """scipy warns on every window shorter than its 256-sample default segment."""
    from scipy.signal import welch

    from mne_rt._spectral import compute_bandpower

    x = np.random.default_rng(0).standard_normal((2, 200))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ours = compute_bandpower(x, 256.0, (8, 13), method="welch", relative=False)
    freqs, psd = welch(x, 256.0, axis=1, nperseg=200)
    band = (freqs >= 8) & (freqs <= 13)
    np.testing.assert_allclose(ours, psd[:, band].sum(axis=1) * (freqs[1] - freqs[0]))


@pytest.mark.parametrize(
    "method, kw",
    [("fft", {"nperseg": 64}), ("welch", {"n_fft": 512}), ("multitaper", {"window": "hann"})],
)
def test_an_option_another_method_takes_is_refused_too(method, kw):
    """Not dropped: each method takes only the options it uses."""
    with pytest.raises(TypeError, match="method_kw"):
        _prepared(_with_baseline(), "sensor_power", {"method": method, "method_kw": kw})


def test_an_instance_s_method_kw_replaces_the_base_s():
    """An estimate's options go with its method: an instance changing the method
    takes its own, and the base's and the caller's dicts are left as they are."""
    from mne_rt._params import get_params

    given = {
        "sensor_power": {"method_kw": {"nperseg": 128}},
        "sensor_power@mt": {"method": "multitaper", "method_kw": {"bandwidth": 4.0}},
    }
    mt = get_params(None, "sensor_power", given, instance="sensor_power@mt")
    base = get_params(None, "sensor_power", given)
    assert mt["method_kw"] == {"bandwidth": 4.0}
    assert base["method_kw"] == {"nperseg": 128}
    mt["method_kw"]["bandwidth"] = 8.0
    assert given["sensor_power@mt"]["method_kw"] == {"bandwidth": 4.0}


def test_an_fft_shorter_than_the_data_is_refused_and_an_array_window_taken():
    """n_fft would crop the window; an array window sets Welch's segment itself."""
    window = _pink_eeg(4, int(_DURATION_ALPHA * _SFREQ_ALPHA), _SFREQ_ALPHA, 10.0, _RNG_ALPHA)
    with pytest.raises(ValueError, match="method_kw.*crop"):
        _prepared(_with_baseline(), "sensor_power", {"method": "fft", "method_kw": {"n_fft": 256}})
    n = window.shape[-1]
    for name in ("sensor_power", "peak_alpha_freq"):
        hann = _prepared(_with_baseline(), name, {"method_kw": {"window": np.hanning(n)}})
        assert np.isfinite(hann.timed(window)[0])


def test_compute_bandpower_keeps_1_3_s_behaviour():
    """mne_rt.tools forwards it until 1.6: what it ignored, it still ignores."""
    from mne_rt._spectral import compute_bandpower

    x = np.random.default_rng(0).standard_normal((2, 512))
    for method, kw in [
        ("welch", {"n_fft": 256}),
        ("multitaper", {"window": "boxcar"}),
        ("periodogram", {"window": "hann"}),
    ]:
        plain = compute_bandpower(x, 256.0, (8, 13), method=method, relative=False)
        given = compute_bandpower(x, 256.0, (8, 13), method=method, relative=False, **kw)
        np.testing.assert_allclose(given, plain)
    fft = compute_bandpower(x, 256.0, (8, 13), method="fft", relative=False)
    np.testing.assert_allclose(
        compute_bandpower(x, 256.0, (8, 13), method="fft", relative=False, nperseg=64), fft
    )


@pytest.mark.parametrize("name", ["erd_ers", "laterality_erd_ers"])
@pytest.mark.parametrize(
    "method, kw",
    [("fft", {"n_fft": 512}), ("periodogram", {"window": np.hanning(512)})],
    ids=["fft-n_fft", "periodogram-array-window"],
)
def test_an_option_the_baseline_cannot_take_is_refused_saying_so(name, method, kw):
    """Fitted to the windows' length, it cannot apply to the longer baseline."""
    with pytest.raises(ValueError, match="cannot be used on the baseline"):
        _prepared(_with_baseline(), name, {"method": method, "method_kw": kw})


@pytest.mark.parametrize("name", ["sensor_power", "peak_alpha_freq"])
def test_a_welch_segment_longer_than_the_window_is_refused(name):
    """scipy would shorten it, and warn on every window."""
    with pytest.raises(ValueError, match="nperseg=4096 is longer"):
        _prepared(_with_baseline(), name, {"method_kw": {"nperseg": 4096}})


@pytest.mark.parametrize(
    "params", [{"psd_method": "multitaper"}, {"method": "SVD"}], ids=["multitaper", "svd"]
)
def test_entropy_refuses_options_it_would_drop(params):
    obj = _make_dummy_modality_mixin()
    with pytest.raises(ValueError, match="psd_method_kw is for"):
        _prepared(obj, "entropy", {**params, "psd_method_kw": {"welch_n_per_seg": 64}})


@pytest.mark.parametrize(
    "method, kw",
    [
        ("periodogram", {"nfft": 64}),  # would crop each window
        ("welch", {"return_onesided": False}),  # half the power
        ("welch", {"scaling": "spectrum"}),
        ("multitaper", {"fmax": 40.0}),  # relative power over 0-40 Hz only
        ("multitaper", {"normalization": "length"}),
    ],
)
def test_an_option_that_would_change_the_value_s_scale_is_refused(method, kw):
    with pytest.raises((TypeError, ValueError), match="method_kw"):
        _prepared(_with_baseline(), "sensor_power", {"method": method, "method_kw": kw})


@pytest.mark.parametrize(
    "kw, match",
    [
        ({"welch_n_fft": 1024}, "welch_n_fft=1024 is longer"),  # windows of 512 samples
        ({"welch_n_per_seg": 400}, "welch_n_per_seg=400"),  # n_fft 256 by default
    ],
)
def test_entropy_refuses_a_length_it_would_cut(kw, match):
    """mne-features cuts n_fft to the window, and MNE the segment to n_fft, silently."""
    obj = _make_dummy_modality_mixin()
    with pytest.raises(ValueError, match=match):
        _prepared(obj, "entropy", {"psd_method_kw": kw})
    fine = _prepared(
        obj, "entropy", {"psd_method_kw": {"welch_n_fft": 512, "welch_n_per_seg": 400}}
    )
    window = _pink_eeg(4, int(_DURATION_ALPHA * _SFREQ_ALPHA), _SFREQ_ALPHA, 10.0, _RNG_ALPHA)
    assert np.isfinite(fine.timed(window)[0])
    # Shorter windows than mne-features' default n_fft: cut, as without options.
    short = _prepared(obj, "entropy", {"psd_method_kw": {"welch_n_overlap": 8}}, n_times=128)
    assert np.isfinite(short.timed(window[:, :128])[0])


@pytest.mark.parametrize("name", ["individual_peak_power", "argmax_freq"])
@pytest.mark.parametrize(
    "kw",
    [{"tmax": 5.0}, {"fmin": 2.0}, {"average": None}],
    ids=["tmax", "fmin", "average-none"],
)
def test_the_baseline_spectrum_takes_only_the_estimate_s_options(name, kw):
    """compute_psd's own arguments would fit the background on part of the baseline."""
    with pytest.raises(TypeError, match="method_kw|average"):
        _prepared(_with_baseline(), name, {"method_kw": kw})


def test_another_dict_parameter_still_merges(monkeypatch):
    """Only the estimate's options replace the base's whole; a registered
    modality's own dict parameter merges, as before."""
    import mne_rt._modality
    from mne_rt._params import get_params

    defaults = mne_rt._modality.modality_defaults()
    defaults["sensor_power"]["plot_kw"] = {"color": "r", "lw": 2}
    monkeypatch.setattr(mne_rt._modality, "modality_defaults", lambda: defaults)
    given = {"sensor_power@a": {"plot_kw": {"lw": 3}, "method_kw": {"nperseg": 64}}}
    params = get_params(None, "sensor_power", given, instance="sensor_power@a")
    assert params["plot_kw"] == {"color": "r", "lw": 3}
    assert params["method_kw"] == {"nperseg": 64}


@pytest.mark.parametrize("name", ["individual_peak_power", "argmax_freq"])
def test_a_baseline_segment_longer_than_its_fft_is_refused(name):
    """MNE would cut it to n_fft, 256 by default, without a word."""
    with pytest.raises(ValueError, match="n_per_seg=512 is longer than n_fft=256"):
        _prepared(_with_baseline(), name, {"method_kw": {"n_per_seg": 512}})
    _prepared(_with_baseline(), name, {"method_kw": {"n_per_seg": 512, "n_fft": 512}})


def test_an_object_in_the_params_is_kept_not_copied(monkeypatch):
    """A custom modality's model or sender stays the caller's own object."""
    import threading

    import mne

    import mne_rt._modality
    from mne_rt._params import get_params

    defaults = mne_rt._modality.modality_defaults()
    defaults["sensor_power"]["model"] = None
    monkeypatch.setattr(mne_rt._modality, "modality_defaults", lambda: defaults)
    lock = threading.Lock()  # cannot be deep-copied
    params = get_params(None, "sensor_power", {"sensor_power": {"model": {"lock": lock}}})
    assert params["model"]["lock"] is lock
    info = mne.create_info(["a"], 256.0, "eeg")  # a dict subclass
    params = get_params(None, "sensor_power", {"sensor_power": {"model": info}})
    assert params["model"] is info


# API 8b: spectral_centroid's method, individual_peak_power's windows, connectivity's options


def test_spectral_centroid_takes_a_method():
    """A boxcar periodogram is the untapered FFT; Welch's segments shift the value."""
    window = _pink_eeg(4, _N_SAMPLES_ALPHA, _SFREQ_ALPHA, 10.0, _RNG_ALPHA)
    obj = _make_dummy_modality_mixin()
    fft = _prepared(obj, "spectral_centroid").timed(window)[0]
    flat = {"method": "periodogram", "method_kw": {"window": "boxcar"}}
    assert _prepared(obj, "spectral_centroid", flat).timed(window)[0] == pytest.approx(fft)
    welch = _prepared(obj, "spectral_centroid", {"method": "welch"}).timed(window)[0]
    assert 8 <= welch <= 13 and welch != pytest.approx(fft)


@pytest.mark.parametrize(
    "params, error",
    [
        ({"method_kw": {"window": "hann"}}, ValueError),  # the FFT takes none
        ({"method": "welch", "method_kw": {"npreseg": 64}}, TypeError),
        ({"method": "welch", "method_kw": {"nperseg": 4096}}, ValueError),
        ({"method": "wavelet"}, ValueError),
        ({"frange": (8, 8.4)}, ValueError),  # one bin: a constant value
    ],
    ids=["fft-kw", "unknown-key", "long-segment", "unknown-method", "one-bin"],
)
def test_spectral_centroid_refuses_what_its_method_does_not_take(params, error):
    with pytest.raises(error, match="spectral_centroid"):
        _prepared(_make_dummy_modality_mixin(), "spectral_centroid", params)


@pytest.mark.parametrize(
    "method, kw",
    [
        ("welch", None),
        ("multitaper", None),
        ("welch", {"n_fft": 128}),
        ("multitaper", {"bandwidth": 4.0}),
    ],
)
def test_individual_peak_power_s_windows_use_its_method(method, kw):
    """With options, each window's spectrum is MNE's, as the baseline's."""
    from mne.time_frequency import psd_array_multitaper, psd_array_welch

    from mne_rt._spectral import band_power

    window = _pink_eeg(4, _N_SAMPLES_ALPHA, _SFREQ_ALPHA, 10.0, _RNG_ALPHA)
    mod = _prepared(_with_baseline(), "individual_peak_power", {"method": method, "method_kw": kw})
    if kw is None:
        expected = band_power(window, _SFREQ_ALPHA, mod._band, method).mean()
    else:
        if method == "welch":
            psd, freqs = psd_array_welch(window, _SFREQ_ALPHA, verbose="error", **kw)
        else:
            psd, freqs = psd_array_multitaper(
                window, _SFREQ_ALPHA, normalization="full", verbose="error", **kw
            )
        band = (freqs >= mod._band[0]) & (freqs <= mod._band[1])
        expected = (psd[:, band].sum(axis=1) * (freqs[1] - freqs[0])).mean()
    assert mod.timed(window)[0] == pytest.approx(expected)


def test_individual_peak_power_refuses_an_fft_longer_than_its_windows():
    """The 20 s baseline takes it; the 2 s windows cannot."""
    kw = {"n_per_seg": 1024, "n_fft": 1024}
    with pytest.raises(ValueError, match="method_kw"):
        _prepared(_with_baseline(), "individual_peak_power", {"method_kw": kw})


def test_connectivity_refuses_options_its_mode_or_measure_would_ignore(nf_obj):
    params = {"channels": _connectivity_channels(nf_obj)}
    for extra in ({"method_kw": {"mt_bandwidth": 6.0}}, {"method_kw": {"gc_n_lags": 10}}):
        with pytest.raises(TypeError, match="ignore them"):
            _prepared(nf_obj, "sensor_connectivity", {**params, **extra})


def test_the_connectivity_check_leaves_the_modality_alone(nf_obj, monkeypatch):
    """It tries the function alone: a subclass's __call__ is not run before the session."""
    from mne_rt.modalities import SensorConnectivity

    calls = []
    monkeypatch.setattr(SensorConnectivity, "__call__", lambda self, w: calls.append(w))
    params = {"channels": _connectivity_channels(nf_obj), "method_kw": {"padding": 0.0}}
    _prepared(nf_obj, "sensor_connectivity", params)
    assert calls == []


def test_connectivity_takes_mne_connectivity_s_options(nf_obj):
    params = {"channels": _connectivity_channels(nf_obj), "mode": "multitaper"}
    plain = _prepared(nf_obj, "sensor_connectivity", params).timed(DATA)[0]
    wide = {**params, "method_kw": {"mt_bandwidth": 6.0}}
    given = _prepared(nf_obj, "sensor_connectivity", wide)
    assert given._kw == {"mt_bandwidth": 6.0}
    assert given.timed(DATA)[0] != pytest.approx(plain)


@pytest.mark.parametrize("name", ["sensor_connectivity", "connectivity_ratio"])
@pytest.mark.parametrize(
    "kw, error",
    [({"fmin": 4.0}, TypeError), ({"faverage": False}, TypeError), ({"bogus": 1}, TypeError)],
    ids=["own-band", "own-faverage", "unknown"],
)
def test_connectivity_refuses_options_before_the_session(nf_obj, name, kw, error):
    """The band and the one value per window are the modality's own."""
    names = nf_obj.rec_info["ch_names"]
    pairs = (
        {"channels": _connectivity_channels(nf_obj)}
        if name == "sensor_connectivity"
        else {"channels_num": names[:2], "channels_den": names[2:4]}
    )
    with pytest.raises(error, match="method_kw"):
        _prepared(nf_obj, name, {**pairs, "method_kw": kw})


def test_the_peak_power_check_leaves_the_modality_alone(monkeypatch):
    """It tries the estimate alone: a subclass's __call__ is not run before the session."""
    from mne_rt.modalities import IndividualPeakPower

    calls = []
    monkeypatch.setattr(IndividualPeakPower, "__call__", lambda self, w: calls.append(w))
    _prepared(_with_baseline(), "individual_peak_power", {"method_kw": {"n_fft": 256}})
    assert calls == []
