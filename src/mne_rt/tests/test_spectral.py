"""Tests for mne_rt._spectral: band power, phase, FFT bins, filters, aperiodic fit."""

import math

import numpy as np
import pytest

from mne_rt._spectral import (
    butter_bandpass,
    compute_bandpower,
    compute_fft,
    compute_instantaneous_phase,
    get_canonical_freqs,
    resolve_connectivity_method,
    resolve_n_cycles,
)

SFREQ = 512.0
DURATION = 2.0  # seconds — long enough for sosfiltfilt edge handling
N_SAMPLES = int(SFREQ * DURATION)
N_CHANNELS = 8


def _sine_data(freq_hz, sfreq=SFREQ, n_samples=N_SAMPLES, n_channels=N_CHANNELS, amplitude=1.0):
    """Pure sinusoid at freq_hz, same signal on all channels."""
    t = np.arange(n_samples) / sfreq
    signal = amplitude * np.sin(2 * math.pi * freq_hz * t)
    return np.tile(signal, (n_channels, 1))


# Phase is in [-π, π], amplitude non-negative, both floats


@pytest.mark.parametrize("signal", ["random", "sine"])
def test_phase_and_amplitude_ranges(signal):
    if signal == "random":
        data = np.random.default_rng(0).standard_normal((N_CHANNELS, N_SAMPLES))
    else:
        data = _sine_data(10.0)
    phase, amplitude = compute_instantaneous_phase(data, SFREQ, (8.0, 13.0))
    assert isinstance(phase, float)
    assert isinstance(amplitude, float)
    assert -math.pi <= phase <= math.pi
    assert amplitude >= 0.0


# Amplitude scales with input amplitude


def test_amplitude_proportional_to_input():
    data_1 = _sine_data(10.0, amplitude=1.0)
    data_10 = _sine_data(10.0, amplitude=10.0)
    _, amp_1 = compute_instantaneous_phase(data_1, SFREQ, (8.0, 13.0))
    _, amp_10 = compute_instantaneous_phase(data_10, SFREQ, (8.0, 13.0))
    assert amp_10 == pytest.approx(amp_1 * 10.0, rel=0.05)


# Out-of-band signal produces near-zero amplitude


def test_out_of_band_signal_low_amplitude():
    """Signal at 1 Hz should have very low amplitude when filtered to 8–13 Hz."""
    data = _sine_data(1.0, amplitude=100.0)
    _, amp = compute_instantaneous_phase(data, SFREQ, (8.0, 13.0))
    # After bandpass filtering, out-of-band content should be much attenuated
    assert amp < 10.0


def test_channel_indices_pick_the_channels_averaged():
    data = _sine_data(10.0)
    everything = compute_instantaneous_phase(data, SFREQ, (8.0, 13.0))
    listed = compute_instantaneous_phase(
        data, SFREQ, (8.0, 13.0), channel_indices=list(range(N_CHANNELS))
    )
    one = compute_instantaneous_phase(data, SFREQ, (8.0, 13.0), channel_indices=[0])
    # The channels are identical, so one channel is their mean too.
    np.testing.assert_allclose(listed, everything, atol=1e-10)
    np.testing.assert_allclose(one, everything, atol=1e-6)


# get_canonical_freqs


@pytest.mark.parametrize(
    "name,expected",
    [
        ("delta", [0.5, 4]),
        ("theta", [4, 8]),
        ("alpha", [8, 13]),
        ("beta", [15, 30]),
        ("gamma", [30, 80]),
        ("smr", [12, 15]),
    ],
)
def test_get_canonical_freqs_known_bands(name, expected):
    assert get_canonical_freqs(name) == expected


def test_get_canonical_freqs_unknown_raises():
    with pytest.raises(ValueError, match="not defined"):
        get_canonical_freqs("not_a_band")


# compute_bandpower

_BP_SFREQ = 256.0
_BP_N_SAMPLES = int(_BP_SFREQ * 2)


def _alpha_data(n_ch=4, n_samp=_BP_N_SAMPLES, sfreq=_BP_SFREQ, freq=10.0):
    t = np.arange(n_samp) / sfreq
    return np.tile(np.sin(2 * np.pi * freq * t), (n_ch, 1))


@pytest.mark.parametrize("method", ["fft", "periodogram", "welch", "multitaper"])
def test_compute_bandpower_finds_a_10_hz_sine_in_alpha(method):
    data = _alpha_data(freq=10.0)
    alpha = compute_bandpower(data, _BP_SFREQ, (8.0, 13.0), method=method, relative=False)
    delta = compute_bandpower(data, _BP_SFREQ, (0.5, 4.0), method=method, relative=False)
    relative = compute_bandpower(data, _BP_SFREQ, (8.0, 13.0), method=method, relative=True)
    assert alpha.shape == (4,)
    assert np.all(alpha > delta)
    assert np.all((relative >= 0.0) & (relative <= 1.0 + 1e-9))


@pytest.mark.parametrize(
    "sfreq, band, lowest",
    [
        pytest.param(1000.0, (8.0, 13.0), 0.4, id="one_bin_in_the_band"),
        pytest.param(250.0, (8.0, 13.0), 0.99, id="250_hz"),
        pytest.param(256.0, (7.0, 13.0), 0.999, id="256_hz"),
    ],
)
def test_compute_bandpower_relative_power_of_a_tone_in_its_band(sfreq, band, lowest):
    """Every bin weighs the same in the band and in the total, so a 10 Hz
    tone's relative power lies in (lowest, 1], even with one bin in the band."""
    tone = 1e-5 * _alpha_data(n_ch=1, n_samp=int(2 * sfreq), sfreq=sfreq)
    relative = compute_bandpower(tone, sfreq, band, method="welch", relative=True)
    assert lowest < relative[0] <= 1.0


@pytest.mark.parametrize("method", ["fft", "periodogram", "welch", "multitaper"])
def test_compute_bandpower_total_is_the_variance_and_an_empty_band_refused(method):
    """All four methods give the signal's variance over the whole spectrum."""
    data = _alpha_data()
    nyquist = _BP_SFREQ / 2
    total = compute_bandpower(data, _BP_SFREQ, (0.0, nyquist), method=method, relative=False)
    assert total == pytest.approx(np.var(data, axis=1), rel=0.01)
    with pytest.raises(ValueError, match="holds no frequency bin"):
        compute_bandpower(data, _BP_SFREQ, (10.1, 10.2), method=method)


def test_compute_bandpower_unsupported_method_raises():
    data = _alpha_data()
    with pytest.raises(ValueError, match="Unsupported method"):
        compute_bandpower(data, _BP_SFREQ, (8.0, 13.0), method="not_a_method")


# compute_fft


def test_compute_fft_shapes():
    fft_window, freq_band, freq_band_idxs, frequencies = compute_fft(
        sfreq=256.0, winsize=1.0, freq_range=(8.0, 13.0)
    )
    assert fft_window.shape == (256,)
    assert len(freq_band) == len(freq_band_idxs)
    assert np.all(frequencies[freq_band_idxs] == freq_band)
    assert np.all(freq_band >= 8.0) and np.all(freq_band <= 13.0)


# butter_bandpass


def test_butter_bandpass_filters_out_of_band_signal():
    from scipy.signal import sosfiltfilt

    sfreq = 256.0
    t = np.arange(int(sfreq * 2)) / sfreq
    # Out-of-band 1 Hz signal should be strongly attenuated by an 8-13 Hz filter
    signal = np.sin(2 * np.pi * 1.0 * t)
    sos = butter_bandpass(l_freq=8.0, h_freq=13.0, sfreq=sfreq, order=4)
    filtered = sosfiltfilt(sos, signal)
    assert np.std(filtered) < np.std(signal) * 0.1


# resolve_connectivity_method


def test_resolve_connectivity_method_maps_imcoh_to_cohy():
    assert resolve_connectivity_method("imcoh") == ("cohy", True)


@pytest.mark.parametrize("method", ["coh", "cohy", "plv", "wpli", "pli", "ciplv"])
def test_resolve_connectivity_method_passthrough(method):
    assert resolve_connectivity_method(method) == (method, False)


def _lagged_pair(seed=3, sfreq=500.0, n_times=2000, phase=0.9):
    """Two channels sharing a 10 Hz component with a genuine (non-zero) lag."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_times) / sfreq
    return np.stack(
        [
            np.sin(2 * np.pi * 10 * t) + 0.5 * rng.standard_normal(n_times),
            np.sin(2 * np.pi * 10 * t + phase) + 0.5 * rng.standard_normal(n_times),
        ]
    )[np.newaxis]


def test_cohy_imag_matches_epochs_imcoh():
    """imag(cohy) is imcoh by definition — check against the epochs implementation.

    ``spectral_connectivity_epochs`` has had ``imcoh`` all along, so this holds
    on every supported mne-connectivity version.

    And against native ``imcoh`` where the version has it:
    ``spectral_connectivity_time`` gained ``imcoh`` in mne-connectivity 0.9;
    before that it raised ``KeyError``. We request ``cohy`` and take the
    imaginary part on every version, so results do not silently change with the
    resolved dependency.
    """
    mne_connectivity = pytest.importorskip("mne_connectivity")
    sfreq = 500.0
    data = _lagged_pair(sfreq=sfreq)
    indices = (np.array([0]), np.array([1]))

    con_time = mne_connectivity.spectral_connectivity_time(
        data,
        freqs=np.linspace(8, 13, 6),
        indices=indices,
        sfreq=sfreq,
        fmin=8,
        fmax=13,
        faverage=True,
        mode="cwt_morlet",
        method="cohy",
        n_cycles=5,
        average=False,
        verbose=False,
    )
    got = float(np.imag(np.asarray(con_time.get_data()).ravel()[0]))

    con_epochs = mne_connectivity.spectral_connectivity_epochs(
        data,
        method="imcoh",
        indices=indices,
        sfreq=sfreq,
        fmin=8,
        fmax=13,
        faverage=True,
        mode="cwt_morlet",
        cwt_freqs=np.linspace(8, 13, 6),
        cwt_n_cycles=5,
        verbose=False,
    )
    expected = float(np.asarray(con_epochs.get_data()).ravel()[0])

    # Different internal normalisations, but they must agree in sign and scale.
    assert np.sign(got) == np.sign(expected)
    assert abs(got - expected) < 0.1

    try:
        native = np.asarray(
            mne_connectivity.spectral_connectivity_time(
                data,
                freqs=np.linspace(8, 13, 6),
                indices=indices,
                sfreq=sfreq,
                fmin=8,
                fmax=13,
                faverage=True,
                mode="cwt_morlet",
                method="imcoh",
                n_cycles=5,
                average=False,
                verbose=False,
            ).get_data()
        ).ravel()[0]
    except KeyError:
        # mne-connectivity < 0.9 — exactly the gap resolve_connectivity_method
        # exists for. The remap must still produce a usable, non-trivial value.
        assert abs(got) > 1e-6
    else:
        np.testing.assert_allclose(got, float(np.real(native)), atol=1e-9)


# resolve_n_cycles


def test_resolve_n_cycles_scalar_broadcasts():
    freqs = np.array([8.0, 10.0, 13.0])
    np.testing.assert_allclose(resolve_n_cycles(freqs, 5, winsize=2.0), [5.0, 5.0, 5.0])


def test_resolve_n_cycles_auto_scales_with_winsize():
    freqs = np.array([4.0, 8.0, 13.0])
    short = resolve_n_cycles(freqs, "auto", winsize=1.0)
    long = resolve_n_cycles(freqs, "auto", winsize=4.0)
    assert np.all(long >= short)
    assert np.all(short >= 2.0)  # never drops below two cycles


def test_resolve_n_cycles_auto_fits_theta_in_one_second():
    """The case the fixed n_cycles=5 could not do: 4 Hz in a 1 s window."""
    freqs = np.linspace(4, 8, 6)
    n_cycles = resolve_n_cycles(freqs, "auto", winsize=1.0)
    assert np.all(n_cycles / freqs <= 1.0)


@pytest.mark.parametrize(
    "args, kwargs, match",
    [
        # 5 cycles at 4 Hz needs 1.25 s: a 1 s window is refused, naming 4 Hz.
        pytest.param(
            (np.array([4.0, 20.0]), 5),
            {"winsize": 1.0},
            "4 Hz",
            id="wavelet_longer_than_window",
        ),
        pytest.param(
            (np.array([10.0]), "sensible"),
            {"winsize": 2.0},
            "'auto'",
            id="unknown_string",
        ),
    ],
)
def test_invalid_arguments_raise(args, kwargs, match):
    with pytest.raises(ValueError, match=match):
        resolve_n_cycles(*args, **kwargs)


def test_resolve_n_cycles_matches_upstream_constraint():
    """Our pre-check must accept exactly what mne-connectivity accepts."""
    freqs = np.array([6.0, 10.0])
    winsize = 1.0
    # boundary: wavelet exactly as long as the window
    n_cycles = freqs * winsize
    np.testing.assert_allclose(resolve_n_cycles(freqs, n_cycles, winsize), n_cycles)
    with pytest.raises(ValueError):
        resolve_n_cycles(freqs, n_cycles * 1.01, winsize)


def test_aperiodic_fit_finds_the_slope_and_the_alpha_peak():
    """fooof (or specparam) is imported when a fit is made, not with mne_rt."""
    import mne

    from mne_rt._spectral import estimate_aperiodic_component

    sfreq, n = 250.0, 250 * 60
    rng = np.random.default_rng(0)
    # 1/f (pink) noise and a 10 Hz rhythm, on four channels.
    spectrum = np.fft.rfft(rng.standard_normal((4, n)), axis=1)
    freqs = np.fft.rfftfreq(n, 1 / sfreq)
    spectrum[:, 1:] /= np.sqrt(freqs[1:])
    t = np.arange(n) / sfreq
    data = np.fft.irfft(spectrum, n=n, axis=1) + 0.5 * np.sin(2 * np.pi * 10 * t)
    raw = mne.io.RawArray(data * 1e-6, mne.create_info(4, sfreq, "eeg"), verbose=False)

    aperiodic, peaks = estimate_aperiodic_component(raw, picks="eeg", method="welch")
    assert 0.6 < aperiodic[1] < 1.4  # the 1/f exponent
    assert any(abs(p[0] - 10) < 1 for p in peaks)
