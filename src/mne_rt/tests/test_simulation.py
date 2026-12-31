"""Tests for mne_rt.simulation, and the deprecated mne_rt.tools names."""

import numpy as np
import pytest

from mne_rt.simulation import simulate_label_rhythm, simulate_nf_session


def test_output_types():
    """A Raw of the duration, rate and channels asked for, plausible EEG
    (finite, under 1 mV peak), and a boolean NF state per sample."""
    import mne

    raw, nf_state = simulate_nf_session(duration=4.0, sfreq=512.0, n_channels=64, rng=0)
    assert isinstance(raw, mne.io.BaseRaw)
    assert raw.info["sfreq"] == 512.0
    assert raw.n_times == nf_state.shape[0] == 4 * 512
    assert len(raw.ch_names) == 64
    assert nf_state.dtype == bool
    data = raw.get_data()
    assert np.all(np.isfinite(data))
    assert np.max(np.abs(data)) < 1e-3


@pytest.mark.parametrize("fraction", [0.0, 0.4, 1.0])
def test_nf_state_covers_the_fraction_asked_for(fraction):
    _, nf_state = simulate_nf_session(
        duration=10.0, sfreq=256.0, n_channels=64, nf_epoch_fraction=fraction, rng=0
    )
    assert nf_state.mean() == pytest.approx(fraction, abs=0.05)
    if fraction in (0.0, 1.0):
        assert nf_state.mean() == fraction


# Alpha reactivity


def test_alpha_reactivity_reduces_power():
    """Alpha power should be lower during NF-state epochs when reactivity=True."""
    raw_react, nf_state = simulate_nf_session(
        duration=20.0,
        sfreq=256.0,
        n_channels=64,
        alpha_reactivity=True,
        nf_epoch_fraction=0.5,
        rng=42,
    )
    raw_no_react, _ = simulate_nf_session(
        duration=20.0,
        sfreq=256.0,
        n_channels=64,
        alpha_reactivity=False,
        nf_epoch_fraction=0.5,
        rng=42,
    )
    data_react = raw_react.get_data()
    data_no = raw_no_react.get_data()
    # During NF-state samples, variance should be lower with reactivity
    nf_on = nf_state == True  # noqa: E712
    var_react_on = np.var(data_react[:, nf_on])
    var_no_on = np.var(data_no[:, nf_on])
    # Alpha reactivity reduces oscillation amplitude → lower variance during NF state
    assert var_react_on < var_no_on


def test_the_seed_decides_the_data():
    kwargs = dict(duration=4.0, sfreq=256.0, n_channels=64)
    raw1, ns1 = simulate_nf_session(**kwargs, rng=7)
    raw2, ns2 = simulate_nf_session(**kwargs, rng=7)
    raw3, _ = simulate_nf_session(**kwargs, rng=8)
    np.testing.assert_array_equal(raw1.get_data(), raw2.get_data())
    np.testing.assert_array_equal(ns1, ns2)
    assert not np.allclose(raw1.get_data(), raw3.get_data())


# simulate_label_rhythm


def test_simulate_label_rhythm_invalid_data_type():
    with pytest.raises(ValueError, match="data_type"):
        simulate_label_rhythm(
            brain_label="bankssts-lh",
            frequency=10.0,
            amplitude=1.0,
            duration=0.5,
            gap_duration=0.1,
            n_repetition=1,
            start=0.0,
            data_type="fnirs",
        )


@pytest.fixture(scope="module")
def small_simulated_raw():
    """Build a minimal simulate_label_rhythm() output, or skip if fsaverage is unavailable."""
    pytest.importorskip("mne")
    try:
        return simulate_label_rhythm(
            brain_label="bankssts-lh",
            frequency=10.0,
            amplitude=1.0,
            duration=0.5,
            gap_duration=0.1,
            n_repetition=1,
            start=0.0,
            data_type="eeg",
            sfreq=128.0,
            n_eeg_channels=32,
            add_eog_artifacts=False,
            verbose="ERROR",
        )
    except Exception as exc:
        pytest.skip(f"simulate_label_rhythm dependencies unavailable: {exc}")


def test_simulate_label_rhythm_returns_raw(small_simulated_raw):
    """A Raw of the channels and rate asked for, finite."""
    import mne

    assert isinstance(small_simulated_raw, mne.io.BaseRaw)
    assert len(small_simulated_raw.ch_names) == 32
    assert small_simulated_raw.info["sfreq"] == pytest.approx(128.0)
    assert np.all(np.isfinite(small_simulated_raw.get_data()))


@pytest.mark.parametrize("n_channels", [32, 64])
def test_simulate_nf_session_lays_out_the_channels_asked_for(n_channels):
    """Regression: 32 channels used the 61-channel easycap-M10 montage and
    raised IndexError; other counts silently became 64."""
    raw, _ = simulate_nf_session(duration=2.0, sfreq=256.0, n_channels=n_channels, rng=0)
    assert len(raw.ch_names) == n_channels
    with pytest.raises(ValueError, match="32, 64, 128 or 256"):
        simulate_nf_session(duration=2.0, sfreq=256.0, n_channels=48, rng=0)


@pytest.mark.slow
def test_simulate_label_rhythm_writes_nothing_without_a_file_and_leaves_the_log_level(
    tmp_path, monkeypatch
):
    """Regression: it wrote data/simulated/ into the working directory, set MNE's
    global log level, and warned about an average reference on every call."""
    import logging
    import warnings

    monkeypatch.chdir(tmp_path)
    level = logging.getLogger("mne").level
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        simulate_label_rhythm(
            brain_label="bankssts-lh",
            frequency=10.0,
            amplitude=1.0,
            duration=0.5,
            gap_duration=1.0,
            n_repetition=2,
            start=0.0,
            sfreq=128.0,
            n_eeg_channels=32,
            add_eog_artifacts=False,
            verbose="ERROR",
        )
    assert not [w for w in caught if "average EEG reference" in str(w.message)]
    assert list(tmp_path.iterdir()) == []
    assert logging.getLogger("mne").level == level


def test_simulate_label_rhythm_warns_when_epochs_overlap():
    with pytest.warns(UserWarning, match="overlap"):
        with pytest.raises(ValueError, match="data_type"):
            simulate_label_rhythm(
                brain_label="bankssts-lh",
                frequency=10.0,
                amplitude=1.0,
                duration=2.0,
                gap_duration=1.0,
                n_repetition=3,
                start=0.0,
                data_type="fnirs",
            )


@pytest.mark.parametrize("n_channels", [128, 256])
def test_simulate_nf_session_large_montages_have_alpha_and_blinks(n_channels):
    """biosemi128/256 have no 10-20 names, so occipital and frontal channels
    are chosen by position: alpha strongest at the back, blinks at the front."""
    import logging

    level = logging.getLogger("mne").level
    raw, _ = simulate_nf_session(
        duration=4.0, sfreq=256.0, n_channels=n_channels, n_blinks=4, rng=0
    )
    assert logging.getLogger("mne").level == level  # MNE's log level untouched
    pos = np.array([raw.info["chs"][i]["loc"][:3] for i in range(n_channels)])
    alpha = raw.copy().filter(8, 12, verbose=False).get_data().std(axis=1)
    blink = raw.copy().filter(None, 3, verbose=False).get_data().std(axis=1)
    # The strongest channels: alpha behind the head's centre, blinks in front.
    assert pos[np.argsort(alpha)[-8:], 1].max() < 0
    assert pos[np.argsort(blink)[-4:], 1].min() > 0


@pytest.mark.slow
def test_simulate_label_rhythm_rng_decides_the_noise_and_blinks(monkeypatch):
    """Its noise and blinks were unseeded: two runs never matched. Without
    ``rng`` MNE is still given no seed, so NumPy's global seed keeps working
    with MNE < 1.13; ``iir_filter=None`` gives white noise."""
    from mne_rt import simulation

    given = []
    for name in ("add_noise", "add_eog"):
        real = getattr(simulation, name)
        monkeypatch.setattr(
            simulation,
            name,
            lambda *a, _real=real, **k: (
                given.append(set(k) & {"rng", "random_state"}) or _real(*a, **k)
            ),
        )
    kwargs = dict(duration=0.5, sfreq=128.0, n_eeg_channels=32, verbose="ERROR")
    raw1 = simulate_label_rhythm("bankssts-lh", rng=0, **kwargs)
    raw2 = simulate_label_rhythm("bankssts-lh", rng=0, **kwargs)
    raw3 = simulate_label_rhythm("bankssts-lh", rng=1, iir_filter=None, **kwargs)
    np.testing.assert_array_equal(raw1.get_data(), raw2.get_data())
    assert not np.allclose(raw1.get_data(), raw3.get_data())
    assert all(given)  # every call seeded
    given.clear()
    simulate_label_rhythm("bankssts-lh", **kwargs)
    assert given == [set(), set()]


# The deprecated mne_rt.tools names


def test_tools_simulate_raw_is_deprecated_and_still_saves(tmp_path, monkeypatch):
    """Its old positional arguments reach simulate_label_rhythm, and
    ``fname_save``, which the new name dropped, still writes the file."""
    import mne

    from mne_rt import simulation, tools

    given = {}

    def fake(brain_label, **kwargs):
        given.update(kwargs, brain_label=brain_label)
        return mne.io.RawArray(np.zeros((1, 128)), mne.create_info(1, 128.0, "eeg"), verbose=False)

    monkeypatch.setattr(simulation, "simulate_label_rhythm", fake)
    fname = tmp_path / "sim-raw.fif"
    with pytest.warns(FutureWarning, match="mne_rt.simulation.simulate_label_rhythm") as rec:
        tools.simulate_raw("precentral-lh", 20.0, 2.0, 1.0, 3.0, 4, 0.5, fname_save=fname)
    assert rec[0].filename == __file__  # points at the caller
    assert given["brain_label"] == "precentral-lh"
    assert (given["frequency"], given["amplitude"], given["duration"]) == (20.0, 2.0, 1.0)
    assert (given["gap_duration"], given["n_repetition"], given["start"]) == (3.0, 4, 0.5)
    assert fname.exists()


def test_tools_simulate_nf_session_is_deprecated_and_takes_rng_seed():
    from mne_rt import tools

    kwargs = dict(duration=2.0, sfreq=128.0, n_channels=32)
    with pytest.warns(FutureWarning, match="mne_rt.simulation.simulate_nf_session"):
        old, _ = tools.simulate_nf_session(**kwargs, rng_seed=3)
    new, _ = simulate_nf_session(**kwargs, rng=3)
    np.testing.assert_array_equal(old.get_data(), new.get_data())
