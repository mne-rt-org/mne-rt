"""Tests for mne_rt.tools.tools (spectral/utility helpers)."""

import math
from pathlib import Path

import numpy as np
import pytest

import mne_rt
from mne_rt.tools.tools import (
    butter_bandpass,
    compute_bandpower,
    compute_fft,
    compute_instantaneous_phase,
    create_blink_template,
    get_canonical_freqs,
    get_params,
    log_degree_barrier,
    remove_blinks_lms,
    resolve_connectivity_method,
    resolve_n_cycles,
    timed,
    weight_to_degree_map,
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


# timed


def test_timed_returns_value_and_elapsed():
    @timed
    def add(a, b):
        return a + b

    value, elapsed = add(2, 3)
    assert value == 5
    assert elapsed >= 0.0


def test_timed_preserves_exceptions():
    @timed
    def boom():
        raise ValueError("nope")

    with pytest.raises(ValueError, match="nope"):
        boom()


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


# get_params


@pytest.fixture()
def config_file():
    return None  # MNE-RT's defaults


_SP = "sensor_power"


@pytest.mark.parametrize(
    "name, overrides, frange, method",
    [
        pytest.param(_SP, {}, [8, 13], "welch", id="defaults"),
        pytest.param(_SP, None, [8, 13], "welch", id="none"),
        pytest.param(_SP, {"frange": [10, 12]}, [10, 12], "welch", id="flat"),
        pytest.param(_SP, {_SP: {"frange": [10, 12]}}, [10, 12], "welch", id="nested"),
        pytest.param(_SP, {"method": "multitaper"}, [8, 13], "multitaper", id="scalar_replaced"),
        pytest.param(
            _SP,
            {"erd_ers": {"frange": [1, 2]}, _SP: {"frange": [10, 12]}},
            [10, 12],
            "welch",
            id="other_modality_ignored",
        ),
        pytest.param(_SP, {"erd_ers": {"frange": [1, 2]}}, [8, 13], "welch", id="absent"),
        # An '@' key alone must not make the dict look like the flat form.
        pytest.param(_SP, {"hjorth@x": {"frange": [1, 2]}}, [8, 13], "welch", id="instance_key"),
        pytest.param(f"{_SP}@alpha", {}, [8, 13], "welch", id="instance_defaults"),
        pytest.param(
            f"{_SP}@theta",
            {_SP: {"method": "multitaper"}},
            [8, 13],
            "multitaper",
            id="base_entry_applies_to_instances",
        ),
        pytest.param(
            f"{_SP}@alpha",
            {_SP: {"frange": [1, 2], "method": "multitaper"}, f"{_SP}@alpha": {"frange": [8, 13]}},
            [8, 13],
            "multitaper",
            id="instance_beats_base",
        ),
        pytest.param(
            f"{_SP}@theta",
            {f"{_SP}@alpha": {"frange": [8, 13]}, f"{_SP}@theta": {"frange": [4, 8]}},
            [4, 8],
            "welch",
            id="instances_are_independent",
        ),
    ],
)
def test_get_params_merges_overrides(config_file, name, overrides, frange, method):
    params = get_params(config_file, name, overrides)
    assert (params["frange"], params["method"]) == (frange, method)


@pytest.mark.parametrize(
    "name, overrides, instance, match",
    [
        pytest.param("not_a_modality", {}, None, "Unknown modality", id="modality"),
        pytest.param("not_a_modality@alpha", {}, None, "Unknown modality", id="base"),
        pytest.param(_SP, {"not_a_param": {}}, None, "Unknown parameter", id="parameter"),
        pytest.param(
            f"{_SP}@alpha", {f"{_SP}@alpha": {"nope": 1}}, None, f"{_SP}@alpha", id="in_instance"
        ),
        pytest.param(_SP, {}, "hjorth@alpha", "not an instance of", id="instance_of_another"),
    ],
)
def test_get_params_refuses(config_file, name, overrides, instance, match):
    with pytest.raises(ValueError, match=match):
        get_params(config_file, name, overrides, instance=instance)


def test_get_params_does_not_mutate_config_between_calls(config_file):
    params1 = get_params(config_file, _SP, {})
    params1["frange"][0] = 999
    assert get_params(config_file, _SP, {})["frange"] == [8, 13]


def test_get_params_instance_kwarg_matches_inline_form(config_file):
    """Passing the base plus instance= is how record_main avoids re-splitting."""
    overrides = {f"{_SP}@alpha": {"frange": [10, 12]}}
    inline = get_params(config_file, f"{_SP}@alpha", overrides)
    split = get_params(config_file, _SP, overrides, instance=f"{_SP}@alpha")
    assert inline == split == {**inline, "frange": [10, 12]}


def test_get_params_reads_a_deprecated_config_file(tmp_path):
    """A YAML file's entries replace the defaults of the modalities it lists."""
    path = tmp_path / "config.yml"
    path.write_text("NF_modality:\n  sensor_power:\n    frange: [4, 8]\n", encoding="utf-8")
    with pytest.warns(FutureWarning, match="config_file"):
        assert get_params(str(path), _SP, None) == {"frange": [4, 8]}
    with pytest.warns(FutureWarning, match="config_file"):
        assert get_params(str(path), "band_ratio", None)["frange_2"] == [4, 8]


@pytest.mark.parametrize("text", ["", "sensor_power:\n  frange: [4, 8]\n", "NF_modality: 3\n"])
def test_get_params_refuses_a_config_file_without_nf_modality(tmp_path, text):
    """Entries outside `NF_modality` would otherwise be ignored without a word."""
    path = tmp_path / "config.yml"
    path.write_text(text, encoding="utf-8")
    with pytest.warns(FutureWarning), pytest.raises(ValueError, match="NF_modality"):
        get_params(str(path), _SP, None)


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


def test_create_blink_template_without_iclabel_backend_fails_fast(monkeypatch):
    """Plain-install regression (#205): with neither onnxruntime nor PyTorch
    importable, fail with install instructions before fitting ICA (``raw`` is
    None here, so any later failure would look completely different)."""
    import importlib.util

    real_find_spec = importlib.util.find_spec

    def fake_find_spec(name, *args, **kwargs):
        if name in {"onnxruntime", "torch"}:
            return None
        return real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", fake_find_spec)
    with pytest.raises(ImportError, match="onnxruntime"):
        create_blink_template(None)


def test_create_blink_template_runs_with_iclabel_backend():
    """The plain-install path (#205): with a backend present, template
    creation runs ICA + ICLabel to completion. Whether this synthetic blink
    clears the 0.5 probability threshold is ICLabel's call, so accept either
    ``None`` or a finite topography of the right shape."""
    import mne

    from mne_rt.tools.tools import _has_iclabel_backend

    if not _has_iclabel_backend():
        pytest.skip("no ICLabel backend (onnxruntime/torch) installed")
    rng = np.random.default_rng(0)
    sfreq = 256.0
    data = rng.normal(0, 1e-6, (8, int(10 * sfreq)))
    t = np.arange(data.shape[1]) / sfreq
    blink = np.exp(-0.5 * ((t - 5.0) / 0.08) ** 2)
    data[0] += 100e-6 * blink
    data[1] += 50e-6 * blink
    info = mne.create_info(["Fp1", "Fp2", "F3", "F4", "C3", "C4", "P3", "P4"], sfreq, "eeg")
    info.set_montage("easycap-M1", on_missing="ignore")
    raw = mne.io.RawArray(data, info, verbose=False)
    template = create_blink_template(raw, max_iter=100, n_components=4)
    if template is not None:
        assert template.shape == (8,)
        assert np.all(np.isfinite(template))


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


# remove_blinks_lms


def test_remove_blinks_lms_is_one_adaptive_lms_filter():
    """The one-off form of AdaptiveLMSFilter, tested in test_lms.py."""
    from mne_rt.preprocessing.lms import AdaptiveLMSFilter

    data = np.random.default_rng(0).standard_normal((6, 500))
    kwargs = dict(ref_ch_idx=1, n_taps=3, mu=0.05, sfreq=256.0)
    np.testing.assert_array_equal(
        remove_blinks_lms(data, **kwargs), AdaptiveLMSFilter(**kwargs).transform(data)
    )


# weight_to_degree_map


def test_weight_to_degree_map_shapes():
    """With all edge weights = 1, every node's degree equals n_nodes - 1 (a
    fully-connected unweighted graph); the adjoint maps back to the edges."""
    n_nodes = 5
    n_edges = n_nodes * (n_nodes - 1) // 2
    k, kt = weight_to_degree_map(n_nodes)
    d = k(np.ones(n_edges))
    assert d.shape == (n_nodes,)
    np.testing.assert_allclose(d, np.full(n_nodes, n_nodes - 1))
    assert kt(d).shape == (n_edges,)


# log_degree_barrier (2-node analytic fast path — no pyunlocbox needed)


def test_log_degree_barrier_two_node_shape():
    """A symmetric, non-negative 2 x 2 adjacency with a zero diagonal."""
    signals = np.array([[0.0, 1.0, 2.0], [1.0, 1.0, 1.0]])
    mat = log_degree_barrier(signals, dist_type="euclidean", alpha=1.0, beta=0.1)
    assert mat.shape == (2, 2)
    assert mat[0, 0] == 0.0 and mat[1, 1] == 0.0
    assert mat[0, 1] == pytest.approx(mat[1, 0])
    assert np.all(mat >= 0.0)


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

    from mne_rt.tools.tools import estimate_aperiodic_component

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


# _compute_inv_operator — source-space plumbing


@pytest.fixture(scope="module")
def whole_volume(baseline_raw, fs_subjects_dir):
    """The whole-brain 5 mm volume model, beamformer-only: built once, as three
    tests read it and each build takes several seconds."""
    from mne_rt.tools import _compute_inv_operator

    inv, fwd, noise_cov, src, _ = _compute_inv_operator(
        baseline_raw, subjects_fs_dir=fs_subjects_dir, src_type="volume", make_inverse=False
    )
    return inv, fwd, noise_cov, src


@pytest.mark.slow
def test_compute_inv_operator_surface_unchanged(baseline_raw, fs_subjects_dir):
    """The default path must stay a surface model with a minimum-norm inverse."""
    from mne.minimum_norm import InverseOperator

    from mne_rt.tools import _compute_inv_operator

    inv, fwd, noise_cov, src, _ = _compute_inv_operator(
        baseline_raw, subjects_fs_dir=fs_subjects_dir
    )
    assert isinstance(inv, InverseOperator)
    assert src.kind == "surface"
    assert fwd["nsource"] == 20484  # fsaverage ico-5, both hemispheres
    assert noise_cov is not None


@pytest.mark.slow
def test_lcmv_round_trip_on_a_volume_source_space(baseline_raw, whole_volume):
    """The volume model is a beamformer-only, whole-brain grid; a beamformer
    built from its forward and covariances applies to a window."""
    import mne
    from mne.beamformer import apply_lcmv_raw, make_lcmv

    inv, fwd, noise_cov, src = whole_volume
    assert inv is None  # beamformer-only session
    assert src.kind == "volume"
    assert fwd["nsource"] > 10000  # prebuilt 5 mm whole-brain grid

    # exactly what RTStream._prepare_raw_array does to each window
    window = mne.io.RawArray(baseline_raw.get_data()[:, :250], baseline_raw.info, verbose=False)
    window.set_eeg_reference("average", projection=True, verbose=False)
    data_cov = mne.compute_raw_covariance(window, method="empirical", verbose=False)

    filters = make_lcmv(
        window.info,
        fwd,
        data_cov,
        reg=0.05,
        noise_cov=noise_cov,
        pick_ori="max-power",
        weight_norm="unit-noise-gain",
        rank=None,
        verbose=False,
    )
    assert filters["is_free_ori"] is False  # required by the cached-kernel path
    stc = apply_lcmv_raw(window, filters, verbose=False)
    assert stc.data.shape[1] == 250
    assert np.all(np.isfinite(stc.data))


@pytest.mark.slow
def test_volume_labels_restriction_shrinks_the_source_space(
    baseline_raw, fs_subjects_dir, whole_volume
):
    """The performance lever: build the grid from the ROIs, not the whole brain."""
    from mne_rt.tools import _compute_inv_operator

    whole = whole_volume[1]
    _, restricted, _, _, _ = _compute_inv_operator(
        baseline_raw,
        subjects_fs_dir=fs_subjects_dir,
        src_type="volume",
        volume_labels=[
            "ctx-lh-parsopercularis",
            "ctx-lh-parstriangularis",
            "ctx-lh-superiortemporal",
            "ctx-lh-supramarginal",
            "Left-Hippocampus",
        ],
        make_inverse=False,
    )
    assert restricted["nsource"] < whole["nsource"] / 10


@pytest.mark.slow
def test_volume_inverse_forces_free_orientation(baseline_raw, fs_subjects_dir):
    """loose=0.2 is illegal without a cortical surface; it must be coerced."""
    from mne_rt.tools import _compute_inv_operator

    inv, _, _, _, _ = _compute_inv_operator(
        baseline_raw,
        subjects_fs_dir=fs_subjects_dir,
        src_type="volume",
        loose=0.2,
        depth=0.8,
        make_inverse=True,
    )
    assert inv is not None


def test_compute_inv_operator_rejects_bad_src_type(baseline_raw):
    from mne_rt.tools import _compute_inv_operator

    with pytest.raises(ValueError, match="src_type"):
        _compute_inv_operator(baseline_raw, src_type="mixed")


def test_fsaverage_dir_is_the_subjects_dir_s(tmp_path, monkeypatch):
    """BrainPlot fetched and drew MNE's fsaverage, whatever subjects_fs_dir held."""
    from mne_rt.tools import tools

    fetched = tmp_path / "mne_data" / "fsaverage"
    monkeypatch.setattr(tools, "fetch_fsaverage", lambda verbose=None: str(fetched))
    own = tmp_path / "subjects" / "fsaverage"
    (own / "surf").mkdir(parents=True)
    assert tools._fsaverage_dir(tmp_path / "subjects") == own
    assert tools._fsaverage_dir(str(tmp_path / "subjects")) == own
    assert tools._fsaverage_dir(own) == own  # fsaverage itself
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))  # what Windows expands ~ from
    assert tools._fsaverage_dir("~/subjects") == own
    (tmp_path / "empty").mkdir()
    assert tools._fsaverage_dir(tmp_path / "empty") == fetched  # none there: MNE's
    assert tools._fsaverage_dir(None) == fetched
