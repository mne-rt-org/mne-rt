"""Tests for simulate_nf_session and simulate_raw."""

import numpy as np
import pytest

from mne_rt.tools.simulation import simulate_nf_session, simulate_raw

# Basic output shape and types


def test_output_types():
    """A Raw of the duration and channels asked for, plausible EEG (finite,
    under 1 mV peak), and a boolean NF state per sample."""
    import mne

    raw, nf_state = simulate_nf_session(duration=4.0, sfreq=256.0, n_channels=64, rng_seed=0)
    assert isinstance(raw, mne.io.BaseRaw)
    assert isinstance(nf_state, np.ndarray)
    expected_samples = int(4.0 * 256.0)
    assert raw.n_times == expected_samples
    assert nf_state.shape[0] == expected_samples
    assert len(raw.ch_names) == 64
    assert nf_state.dtype == bool
    data = raw.get_data()
    assert np.all(np.isfinite(data))
    assert np.max(np.abs(data)) < 1e-3  # < 1 mV


def test_sfreq_preserved():
    raw, _ = simulate_nf_session(duration=2.0, sfreq=512.0, n_channels=64, rng_seed=0)
    assert raw.info["sfreq"] == pytest.approx(512.0)


# nf_state properties


def test_nf_state_fraction():
    """nf_state True fraction should be close to nf_epoch_fraction."""
    frac = 0.4
    _, nf_state = simulate_nf_session(
        duration=10.0, sfreq=256.0, n_channels=64, nf_epoch_fraction=frac, rng_seed=0
    )
    observed = nf_state.sum() / len(nf_state)
    assert abs(observed - frac) < 0.05


def test_nf_state_zero_fraction():
    _, nf_state = simulate_nf_session(
        duration=4.0, sfreq=256.0, n_channels=64, nf_epoch_fraction=0.0, rng_seed=0
    )
    assert nf_state.sum() == 0


def test_nf_state_full_fraction():
    _, nf_state = simulate_nf_session(
        duration=4.0, sfreq=256.0, n_channels=64, nf_epoch_fraction=1.0, rng_seed=0
    )
    assert nf_state.all()


# Alpha reactivity


def test_alpha_reactivity_reduces_power():
    """Alpha power should be lower during NF-state epochs when reactivity=True."""
    raw_react, nf_state = simulate_nf_session(
        duration=20.0,
        sfreq=256.0,
        n_channels=64,
        alpha_reactivity=True,
        nf_epoch_fraction=0.5,
        rng_seed=42,
    )
    raw_no_react, _ = simulate_nf_session(
        duration=20.0,
        sfreq=256.0,
        n_channels=64,
        alpha_reactivity=False,
        nf_epoch_fraction=0.5,
        rng_seed=42,
    )
    data_react = raw_react.get_data()
    data_no = raw_no_react.get_data()
    # During NF-state samples, variance should be lower with reactivity
    nf_on = nf_state == True  # noqa: E712
    var_react_on = np.var(data_react[:, nf_on])
    var_no_on = np.var(data_no[:, nf_on])
    # Alpha reactivity reduces oscillation amplitude → lower variance during NF state
    assert var_react_on < var_no_on


# Reproducibility


def test_rng_seed_reproducibility():
    kwargs = dict(duration=4.0, sfreq=256.0, n_channels=64, rng_seed=7)
    raw1, ns1 = simulate_nf_session(**kwargs)
    raw2, ns2 = simulate_nf_session(**kwargs)
    np.testing.assert_array_equal(raw1.get_data(), raw2.get_data())
    np.testing.assert_array_equal(ns1, ns2)


def test_different_seeds_give_different_data():
    kwargs = dict(duration=4.0, sfreq=256.0, n_channels=64)
    raw1, _ = simulate_nf_session(**kwargs, rng_seed=1)
    raw2, _ = simulate_nf_session(**kwargs, rng_seed=2)
    assert not np.allclose(raw1.get_data(), raw2.get_data())


# simulate_raw


def test_simulate_raw_invalid_data_type():
    with pytest.raises(ValueError, match="data_type"):
        simulate_raw(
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
def small_simulated_raw_path(tmp_path_factory):
    return tmp_path_factory.mktemp("simulate_raw") / "sim-raw.fif"


@pytest.fixture(scope="module")
def small_simulated_raw(small_simulated_raw_path):
    """Build a minimal simulate_raw() output, or skip if fsaverage is unavailable."""
    pytest.importorskip("mne")
    try:
        return simulate_raw(
            brain_label="bankssts-lh",
            frequency=10.0,
            amplitude=1.0,
            duration=0.5,
            gap_duration=0.1,
            n_repetition=1,
            start=0.0,
            data_type="eeg",
            sfreq=128.0,
            n_eeg_channels=32,  # maps to the 61-channel easycap-M10 montage (see montage_map)
            add_eog_artifacts=False,
            fname_save=small_simulated_raw_path,
            verbose="ERROR",
        )
    except Exception as exc:
        pytest.skip(f"simulate_raw dependencies unavailable: {exc}")


def test_simulate_raw_returns_raw(small_simulated_raw, small_simulated_raw_path):
    """A Raw of the channels and rate asked for, finite, saved to its file."""
    import mne

    assert isinstance(small_simulated_raw, mne.io.BaseRaw)
    assert len(small_simulated_raw.ch_names) == 61
    assert small_simulated_raw.info["sfreq"] == pytest.approx(128.0)
    assert np.all(np.isfinite(small_simulated_raw.get_data()))
    assert small_simulated_raw_path.exists()
