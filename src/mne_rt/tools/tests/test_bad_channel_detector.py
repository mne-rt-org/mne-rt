"""Tests for BadChannelDetector."""

import numpy as np
import pytest

_SEED = 42
RNG = np.random.default_rng(_SEED)
SFREQ = 256.0
N_CH = 8
N_SAMPLES = 512  # 2-second window at 256 Hz


@pytest.fixture(autouse=True)
def _fresh_rng():
    """Each test draws from a generator of its own, seeded the same, so its
    data does not depend on which tests ran before it."""
    global RNG
    RNG = np.random.default_rng(_SEED)


# Fixtures


@pytest.fixture()
def fake_info():
    """Minimal MNE-compatible info dict with no channel positions."""
    pytest.importorskip("mne")
    import mne

    ch_names = [f"EEG{i:03d}" for i in range(N_CH)]
    info = mne.create_info(ch_names=ch_names, sfreq=SFREQ, ch_types="eeg")
    return info


@pytest.fixture()
def detector(fake_info):
    from mne_rt.tools import BadChannelDetector

    return BadChannelDetector(fake_info, method=["flat", "variance", "hf_noise"])


@pytest.fixture()
def clean_data():
    """EEG-amplitude data (≈ 10–50 µV RMS) that should not be flagged."""
    return RNG.standard_normal((N_CH, N_SAMPLES)) * 20e-6  # 20 µV RMS


# Constructor validation


@pytest.mark.parametrize(
    "kwargs",
    [
        pytest.param({"method": "invalid_criterion"}, id="method"),
        pytest.param({"flat_threshold": -1e-8}, id="flat_threshold"),
        pytest.param({"min_bad_frac": 0.0}, id="min_bad_frac"),
    ],
)
def test_invalid_arguments_raise(fake_info, kwargs):
    from mne_rt.tools import BadChannelDetector

    with pytest.raises(ValueError):
        BadChannelDetector(fake_info, **kwargs)


def test_method_all(fake_info):
    from mne_rt.tools import BadChannelDetector

    det = BadChannelDetector(fake_info, method="all")
    assert len(det._methods) >= 2  # at least flat + variance + hf_noise


def test_method_list(fake_info):
    from mne_rt.tools import BadChannelDetector

    det = BadChannelDetector(fake_info, method=["flat", "variance"])
    assert "flat" in det._methods
    assert "variance" in det._methods
    assert "hf_noise" not in det._methods


# Initial state


def test_initial_state(detector):
    assert detector.bad_channels_ == []
    assert detector.n_windows_ == 0
    assert all(v == 0.0 for v in detector.scores_.values())


# Flat channel detection


def test_flat_channel_detected(fake_info, clean_data):
    from mne_rt.tools import BadChannelDetector

    det = BadChannelDetector(
        fake_info,
        method=["flat"],
        flat_threshold=1e-7,
        history_windows=5,
        min_bad_frac=0.5,
    )
    flat_data = clean_data.copy()
    flat_data[0, :] = 0.0  # channel 0 is dead

    ch_names = list(fake_info["ch_names"])
    bad = []
    for _ in range(6):
        bad = det.update(flat_data)

    assert ch_names[0] in bad


def test_good_channels_not_flagged_as_flat(fake_info, clean_data):
    """The flat criterion alone: normal-amplitude data is never flat. (With
    every criterion, random draws occasionally flag a channel as noisy.)"""
    from mne_rt.tools import BadChannelDetector

    detector = BadChannelDetector(fake_info, method=["flat"])
    for _ in range(35):  # fill history
        detector.update(clean_data)
    assert detector.bad_channels_ == []


# Variance (noisy) channel detection


def test_noisy_channel_detected(fake_info, clean_data):
    from mne_rt.tools import BadChannelDetector

    det = BadChannelDetector(
        fake_info,
        method=["variance"],
        variance_threshold=3.0,
        history_windows=5,
        min_bad_frac=0.6,
    )
    noisy_data = clean_data.copy()
    noisy_data[3, :] *= 1000  # channel 3 is 1000× louder

    ch_names = list(fake_info["ch_names"])
    bad = []
    for _ in range(6):
        bad = det.update(noisy_data)

    assert ch_names[3] in bad


# HF noise detection


def test_hf_noise_channel_detected(fake_info):
    from mne_rt.tools import BadChannelDetector

    det = BadChannelDetector(
        fake_info,
        method=["hf_noise"],
        hf_threshold=3.0,
        hf_cutoff=40.0,
        history_windows=5,
        min_bad_frac=0.6,
    )
    normal = RNG.standard_normal((N_CH, N_SAMPLES)) * 20e-6
    # Inject pure high-frequency noise into channel 5
    t = np.arange(N_SAMPLES) / SFREQ
    normal[5, :] += 500e-6 * np.sin(2 * np.pi * 80 * t)  # 80 Hz burst

    ch_names = list(fake_info["ch_names"])
    bad = []
    for _ in range(6):
        bad = det.update(normal)

    assert ch_names[5] in bad


# update() shape mismatch


def test_update_wrong_shape(detector):
    with pytest.raises(ValueError):
        detector.update(np.zeros((N_CH + 1, N_SAMPLES)))


# Scores in [0, 1]


def test_scores_range(detector, clean_data):
    """Each update counts a window; every score is a fraction of them."""
    for _ in range(10):
        detector.update(clean_data)
    assert detector.n_windows_ == 10
    for score in detector.scores_.values():
        assert 0.0 <= score <= 1.0


# get_bad_channels / get_scores


def test_get_scores_returns_dict(detector, clean_data, fake_info):
    detector.update(clean_data)
    assert isinstance(detector.get_bad_channels(), list)
    scores = detector.get_scores()
    assert isinstance(scores, dict)
    # It read `fake_info` without the fixture, never failing only because
    # `if False` skipped the expression.
    assert set(scores) == set(fake_info["ch_names"])


# Rolling vote — min_bad_frac


def test_single_bad_window_does_not_flag_with_high_threshold(fake_info, clean_data):
    from mne_rt.tools import BadChannelDetector

    det = BadChannelDetector(
        fake_info,
        method=["flat"],
        flat_threshold=1e-7,
        history_windows=10,
        min_bad_frac=0.9,  # must be bad in 90% of windows
    )
    noisy_data = clean_data.copy()
    noisy_data[0, :] = 0.0

    ch_names = list(fake_info["ch_names"])
    # Only one bad window, then 9 good ones
    det.update(noisy_data)
    for _ in range(9):
        det.update(clean_data)

    # With min_bad_frac=0.9, 1 bad in 10 windows (score=0.1) should not flag
    assert ch_names[0] not in det.bad_channels_


# reset


def test_reset_clears_state(detector, clean_data):
    for _ in range(10):
        detector.update(clean_data)
    detector.reset()
    assert detector.n_windows_ == 0
    assert detector.bad_channels_ == []
    assert all(v == 0.0 for v in detector.scores_.values())


def test_reset_preserves_params(fake_info):
    from mne_rt.tools import BadChannelDetector

    det = BadChannelDetector(
        fake_info, method=["flat"], flat_threshold=5e-8, history_windows=20, min_bad_frac=0.3
    )
    det.reset()
    assert det.flat_threshold == 5e-8
    assert det.history_windows == 20
    assert det.min_bad_frac == 0.3


# repr


def test_repr(detector):
    r = repr(detector)
    assert "BadChannelDetector" in r
    assert "n_channels" in r


@pytest.mark.parametrize("method", ["correlation", "all"])
def test_correlation_flags_only_the_disconnected_channel(method):
    """Regression: the correlations were divided by the number of samples once
    more, so every channel's was ~1/n and, with ``method="all"`` and a montage,
    every channel was declared bad. C4 has the others' amplitude and spectrum,
    a rhythm out of phase with theirs, so only the correlation can catch it."""
    import mne

    from mne_rt.tools import BadChannelDetector

    ch_names = "Fp1 Fp2 F3 F4 Fz C3 C4 Cz P3 P4 Pz O1 O2 T7 T8 F7".split()
    info = mne.create_info(ch_names, SFREQ, ch_types="eeg")
    info.set_montage("easycap-M1")
    t = np.arange(int(20 * SFREQ)) / SFREQ
    data = 10e-6 * np.sin(2 * np.pi * 10 * t) + 3e-6 * RNG.standard_normal((len(ch_names), t.size))
    data[ch_names.index("C4")] = 10e-6 * np.cos(2 * np.pi * 10 * t) + 3e-6 * RNG.standard_normal(
        t.size
    )

    detector = BadChannelDetector(info, method=method)
    win = int(SFREQ)
    for start in range(0, t.size - win + 1, win // 2):
        bads = detector.update(data[:, start : start + win])
    assert bads == ["C4"]


def test_a_dead_channel_does_not_take_its_neighbours_with_it():
    import mne

    from mne_rt.tools import BadChannelDetector

    ch_names = "Fp1 Fp2 F3 F4 Fz C3 C4 Cz P3 P4 Pz O1 O2 T7 T8 F7".split()
    info = mne.create_info(ch_names, SFREQ, ch_types="eeg")
    info.set_montage("easycap-M1")
    t = np.arange(int(20 * SFREQ)) / SFREQ
    data = 10e-6 * np.sin(2 * np.pi * 10 * t) + 6e-6 * RNG.standard_normal((len(ch_names), t.size))
    data[ch_names.index("Cz")] = 1e-9 * RNG.standard_normal(t.size)

    detector = BadChannelDetector(info, method="all")
    win = int(SFREQ)
    for start in range(0, t.size - win + 1, win // 2):
        bads = detector.update(data[:, start : start + win])
    assert bads == ["Cz"]


def test_channel_types_are_compared_among_themselves():
    """MEG channels are not flat at EEG's threshold, and each type is scored
    against its own: a noisy EEG channel is found next to MEG channels."""
    import mne

    from mne_rt.tools import BadChannelDetector

    rng = np.random.default_rng(0)
    n_eeg, n_mag, sfreq = 8, 8, 256.0
    names = [f"E{i}" for i in range(n_eeg)] + [f"M{i}" for i in range(n_mag)]
    info = mne.create_info(names, sfreq, ["eeg"] * n_eeg + ["mag"] * n_mag)
    det = BadChannelDetector(info, method=["flat", "variance", "hf_noise"], history_windows=5)
    for _ in range(5):
        data = np.vstack(
            [10e-6 * rng.standard_normal((n_eeg, 256)), 1e-12 * rng.standard_normal((n_mag, 256))]
        )
        data[2] *= 20  # one noisy EEG channel
        data[n_eeg + 3] = 0.0  # one dead magnetometer
        bad = det.update(data)
    assert bad == ["E2", "M3"]


def test_a_dead_meg_channel_is_flat_but_a_live_one_is_not():
    import mne

    from mne_rt.tools import BadChannelDetector

    info = mne.create_info(["MAG", "GRAD"], 256.0, ["mag", "grad"])
    det = BadChannelDetector(info, method="flat", history_windows=1)
    rng = np.random.default_rng(1)
    live = np.vstack([1e-12 * rng.standard_normal(256), 1e-11 * rng.standard_normal(256)])
    assert det.update(live) == []
    assert det.update(live * 1e-5) == ["MAG", "GRAD"]


def test_flat_threshold_can_be_set_per_channel_type():
    import mne

    from mne_rt.tools import BadChannelDetector

    info = mne.create_info(["EEG", "MAG", "REF"], 256.0, ["eeg", "mag", "ref_meg"])
    data = np.vstack([np.full(256, 5e-7), np.full(256, 5e-15), np.full(256, 1e-12)])
    assert BadChannelDetector(info, method="flat", history_windows=1).update(data) == []
    det = BadChannelDetector(info, method="flat", flat_threshold={"mag": 1e-14}, history_windows=1)
    assert det.update(data) == ["MAG"]
