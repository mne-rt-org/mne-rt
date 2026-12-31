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
    from mne_rt.preprocessing import BadChannelDetector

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
    from mne_rt.preprocessing import BadChannelDetector

    with pytest.raises(ValueError):
        BadChannelDetector(fake_info, **kwargs)


def _corrupt_flat(data):
    data[0] = 0.0
    return 0


def _corrupt_noisy(data):
    data[3] *= 1000
    return 3


def _corrupt_hf(data):
    data[5] += 500e-6 * np.sin(2 * np.pi * 80 * np.arange(N_SAMPLES) / SFREQ)
    return 5


@pytest.mark.parametrize(
    "method, kwargs, corrupt, flagged",
    [
        pytest.param(["flat"], {"flat_threshold": 1e-7}, _corrupt_flat, True, id="flat"),
        pytest.param(["variance"], {"variance_threshold": 3.0}, _corrupt_noisy, True, id="noisy"),
        pytest.param(["hf_noise"], {"hf_threshold": 3.0}, _corrupt_hf, True, id="hf_noise"),
        # Only the criteria asked for: a loud channel is not flat.
        pytest.param(["flat"], {}, _corrupt_noisy, False, id="only_the_methods_given"),
    ],
)
def test_each_criterion_flags_its_kind_of_bad_channel(
    fake_info, clean_data, method, kwargs, corrupt, flagged
):
    from mne_rt.preprocessing import BadChannelDetector

    det = BadChannelDetector(
        fake_info, method=method, history_windows=5, min_bad_frac=0.6, **kwargs
    )
    data = clean_data.copy()
    bad_ch = fake_info["ch_names"][corrupt(data)]
    for _ in range(6):
        bad = det.update(data)
    assert (bad_ch in bad) == flagged


def test_good_channels_not_flagged_as_flat(fake_info, clean_data):
    """The flat criterion alone: normal-amplitude data is never flat. (With
    every criterion, random draws occasionally flag a channel as noisy.)"""
    from mne_rt.preprocessing import BadChannelDetector

    detector = BadChannelDetector(fake_info, method=["flat"])
    for _ in range(35):  # fill history
        detector.update(clean_data)
    assert detector.bad_channels_ == []


# update() shape mismatch


def test_update_wrong_shape(detector):
    with pytest.raises(ValueError):
        detector.update(np.zeros((N_CH + 1, N_SAMPLES)))


def test_scores_are_a_fraction_of_the_windows_per_channel(detector, clean_data, fake_info):
    for _ in range(10):
        detector.update(clean_data)
    assert detector.n_windows_ == 10
    scores = detector.get_scores()
    assert set(scores) == set(fake_info["ch_names"])
    assert all(0.0 <= score <= 1.0 for score in scores.values())
    assert detector.get_bad_channels() == detector.bad_channels_


# Rolling vote — min_bad_frac


def test_single_bad_window_does_not_flag_with_high_threshold(fake_info, clean_data):
    from mne_rt.preprocessing import BadChannelDetector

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


def test_reset_starts_over(detector, fake_info, clean_data):
    from mne_rt.preprocessing import BadChannelDetector

    flat = clean_data.copy()
    flat[0] = 0.0
    for _ in range(10):
        detector.update(flat)
    assert detector.bad_channels_
    detector.reset()
    fresh = BadChannelDetector(fake_info, method=["flat", "variance", "hf_noise"])
    assert detector.bad_channels_ == fresh.bad_channels_ == []
    assert detector.n_windows_ == 0
    assert detector.scores_ == fresh.scores_
    # A forgotten history would keep the flat channel bad on a clean window.
    assert detector.update(clean_data) == fresh.update(clean_data) == []


@pytest.mark.parametrize("method", ["correlation", "all"])
def test_correlation_flags_only_the_disconnected_channel(method):
    """Regression: the correlations were divided by the number of samples once
    more, so every channel's was ~1/n and, with ``method="all"`` and a montage,
    every channel was declared bad. C4 has the others' amplitude and spectrum,
    a rhythm out of phase with theirs, so only the correlation can catch it."""
    import mne

    from mne_rt.preprocessing import BadChannelDetector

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

    from mne_rt.preprocessing import BadChannelDetector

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

    from mne_rt.preprocessing import BadChannelDetector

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

    from mne_rt.preprocessing import BadChannelDetector

    info = mne.create_info(["MAG", "GRAD"], 256.0, ["mag", "grad"])
    det = BadChannelDetector(info, method="flat", history_windows=1)
    rng = np.random.default_rng(1)
    live = np.vstack([1e-12 * rng.standard_normal(256), 1e-11 * rng.standard_normal(256)])
    assert det.update(live) == []
    assert det.update(live * 1e-5) == ["MAG", "GRAD"]


def test_flat_threshold_can_be_set_per_channel_type():
    import mne

    from mne_rt.preprocessing import BadChannelDetector

    info = mne.create_info(["EEG", "MAG", "REF"], 256.0, ["eeg", "mag", "ref_meg"])
    data = np.vstack([np.full(256, 5e-7), np.full(256, 5e-15), np.full(256, 1e-12)])
    assert BadChannelDetector(info, method="flat", history_windows=1).update(data) == []
    det = BadChannelDetector(info, method="flat", flat_threshold={"mag": 1e-14}, history_windows=1)
    assert det.update(data) == ["MAG"]
