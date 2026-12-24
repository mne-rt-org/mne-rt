"""record_calibration and fit_decoder: cued epochs to a fitted, attached decoder."""

from __future__ import annotations

import mne
import numpy as np
import pytest

from mne_rt.tests._helpers import _make_rt_stream

pytestmark = pytest.mark.usefixtures("fast_clock")

SFREQ = 256.0
CH_NAMES = "F3 Fz F4 FC3 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP4 P3 P4".split()
BLOCK = 4.0


def _info():
    info = mne.create_info(CH_NAMES, SFREQ, ch_types="eeg")
    info.set_montage("easycap-M1")
    return info


def _motor_imagery(n_blocks=12, seed=0):
    """Blocks alternating right and left hand: the mu rhythm opposite weakens."""
    info = _info()
    pos = np.array([info.get_montage().get_positions()["ch_pos"][ch] for ch in CH_NAMES])
    rng = np.random.default_rng(seed)
    n = int(n_blocks * BLOCK * SFREQ)
    t = np.arange(n) / SFREQ
    hand = np.where((t // BLOCK).astype(int) % 2 == 0, "right", "left")
    data = 5e-6 * rng.standard_normal((len(CH_NAMES), n))
    for side, ch in (("left", "C4"), ("right", "C3")):
        spatial = np.exp(-np.linalg.norm(pos - pos[CH_NAMES.index(ch)], axis=1) / 0.03)
        mu = np.sin(2 * np.pi * 11 * t + rng.uniform(0, 2 * np.pi))
        data += np.outer(spatial, np.where(hand == side, 2e-6, 8e-6) * mu)
    return data, info


def _calibration_session(tmp_path, n_blocks=12, **kwargs):
    data, info = _motor_imagery(n_blocks)
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(data, info)
    nf.connect_marker_array(
        codes=[1, 2] * (n_blocks // 2),
        onsets=[BLOCK * k for k in range(n_blocks)],
        marker_id={"right": 1, "left": 2},
    )
    return nf


def test_epochs_are_labelled_by_the_cue_running(tmp_path):
    nf = _calibration_session(tmp_path)
    try:
        epochs = nf.record_calibration(40.0, winsize=1.0, discard=0.5)
    finally:
        nf.disconnect()
    assert set(epochs.event_id) == {"right", "left"}
    assert epochs.get_data().shape[1:] == (len(CH_NAMES), int(SFREQ))
    counts = {c: len(epochs[c]) for c in epochs.event_id}
    # A 4 s block, 0.5 s discarded, 1 s epochs every 0.5 s: at most 6 per block.
    assert all(n >= 10 for n in counts.values()), counts
    # Labelled by its own cue's block, by the signal, not by how many each cue
    # got (a busy runner can lose a block's epochs): during "right" the mu rhythm
    # over C3 is the weaker of the two, during "left" over C4. Nearly every epoch:
    # one late cue can leave an epoch over two blocks, which noise then decides.
    freqs = np.fft.rfftfreq(int(SFREQ), 1 / SFREQ)
    mu = (freqs >= 9) & (freqs <= 13)
    for cue, weak, strong in (("right", "C3", "C4"), ("left", "C4", "C3")):
        power = (np.abs(np.fft.rfft(epochs[cue].get_data(picks=[weak, strong]))) ** 2)[..., mu]
        assert np.mean(power[:, 0].sum(-1) < power[:, 1].sum(-1)) >= 0.9, cue
    assert epochs is nf.calibration_epochs
    raw = mne.io.read_raw_fif(
        next(tmp_path.rglob("*_task-calibration_run-01_eeg.fif")), verbose=False
    )
    assert set(raw.annotations.description) <= {"right", "left"}
    assert len(raw.annotations) >= 9


def test_conditions_select_the_epochs_kept(tmp_path):
    nf = _calibration_session(tmp_path)
    try:
        # Nothing survives a 10 s discard in 4 s blocks, the first one included.
        with (
            pytest.warns(UserWarning, match="No calibration epochs for"),
            pytest.raises(RuntimeError, match="No calibration epochs"),
        ):
            nf.record_calibration(20.0, discard=10.0)
    finally:
        nf.disconnect()

    nf = _calibration_session(tmp_path)
    try:
        epochs = nf.record_calibration(20.0, conditions=["left"])
    finally:
        nf.disconnect()
    assert list(epochs.event_id) == ["left"]


def test_fit_decoder_scores_and_attaches(tmp_path):
    nf = _calibration_session(tmp_path)
    try:
        nf.record_calibration(40.0)
        decoder = nf.fit_decoder(cv=4)
    finally:
        nf.disconnect()
    assert nf.decoder is decoder and decoder.fitted
    assert sorted(decoder.classes_) == ["left", "right"]
    assert decoder.n_times_ == int(SFREQ)
    assert nf.decoder_cv["accuracy"] > 0.8, nf.decoder_cv
    # The larger class's share, of the epochs it got: a busy runner can lose a block's.
    n = nf.decoder_cv["n_epochs"]
    assert nf.decoder_cv["chance"] == pytest.approx(max(n.values()) / sum(n.values()))


def test_fit_decoder_with_picks_fits_those_channels(tmp_path):
    nf = _calibration_session(tmp_path)
    try:
        nf.record_calibration(30.0)
        decoder = nf.fit_decoder(picks=["C3", "Cz", "C4"], cv=0)
    finally:
        nf.disconnect()
    assert decoder.n_channels_ == 3
    assert nf.decoder_cv is None


@pytest.mark.parametrize(
    "call, error, match",
    [
        ("calibrate_without_markers", RuntimeError, "marker stream"),
        ("unknown_condition", ValueError, "not in the marker stream"),
        ("fit_without_epochs", RuntimeError, "record_calibration"),
        ("fit_one_condition", ValueError, "at least two conditions"),
    ],
)
def test_refusals(tmp_path, call, error, match):
    data, info = _motor_imagery(4)
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(data, info)
    try:
        with pytest.raises(error, match=match):
            if call == "calibrate_without_markers":
                nf.record_calibration(2.0)
            elif call == "fit_without_epochs":
                nf.fit_decoder()
            else:
                nf.connect_marker_array(codes=[1], onsets=[0.0], marker_id={"right": 1})
                if call == "unknown_condition":
                    nf.record_calibration(2.0, conditions=["rest"])
                else:
                    nf.record_calibration(6.0)
                    nf.fit_decoder()
    finally:
        nf.disconnect()


def test_session_decodes_with_the_calibrated_decoder(tmp_path):
    nf = _calibration_session(tmp_path, n_blocks=20)
    try:
        nf.record_calibration(40.0)
        nf.fit_decoder(cv=0)
        nf.record_main(
            duration=30.0,
            modality="decode",
            winsize=1.0,
            signal_smoothing=1.0,
            viewers=[],
            save=(),
        )
        proba = np.asarray(nf.nf_data["decode"])
        conditions = np.asarray(nf.window_conditions)
    finally:
        nf.disconnect()
    right = list(nf.decoder.classes_).index("right")
    p_right = proba if nf.mod_params_dict["decode"]["class_index"] == right else 1 - proba
    assert p_right[conditions == "right"].mean() > p_right[conditions == "left"].mean() + 0.2


def test_session_warns_on_another_winsize(tmp_path):
    nf = _calibration_session(tmp_path)
    try:
        nf.record_calibration(20.0, winsize=1.0)
        nf.fit_decoder(cv=0)
        with pytest.warns(
            UserWarning, match="fitted on 1 s epochs but the session's windows are 2 s"
        ):
            nf.record_main(duration=4.0, modality="decode", winsize=2.0, viewers=[], save=())
    finally:
        nf.disconnect()


def test_a_bad_channel_is_left_out_of_calibration_and_session(tmp_path):
    nf = _calibration_session(tmp_path)
    try:
        nf.rec_info["bads"] = ["Fz"]  # as find_bad_channels() marks it
        epochs = nf.record_calibration(20.0)
        decoder = nf.fit_decoder(cv=0)
        nf.record_main(duration=3.0, modality="decode", winsize=1.0, viewers=[], save=())
    finally:
        nf.disconnect()
    assert "Fz" not in epochs.ch_names
    assert decoder.n_channels_ == len(CH_NAMES) - 1
    assert len(nf.nf_data["decode"]) > 0


def test_cross_validation_is_near_chance_without_a_signal(tmp_path):
    """Overlapping epochs of one block stay in one fold, so noise scores near chance."""
    n_blocks = 12
    rng = np.random.default_rng(3)
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(5e-6 * rng.standard_normal((len(CH_NAMES), int(60 * SFREQ))), _info())
    nf.connect_marker_array(
        codes=[1, 2] * (n_blocks // 2),
        onsets=[BLOCK * k for k in range(n_blocks)],
        marker_id={"right": 1, "left": 2},
    )
    try:
        nf.record_calibration(44.0, step=0.25)
        nf.fit_decoder(cv=5)
    finally:
        nf.disconnect()
    assert nf.decoder_cv["accuracy"] < 0.75, nf.decoder_cv


def test_artifact_correction_is_said_not_to_apply(tmp_path):
    data, info = _motor_imagery(4)
    nf = _make_rt_stream(tmp_path, montage="easycap-M1", artifact_correction="asr")
    nf.connect_to_array(data, info)
    nf.connect_marker_array(codes=[1, 2], onsets=[0.0, 4.0], marker_id={"right": 1, "left": 2})
    try:
        with pytest.warns(UserWarning, match="not the calibration epochs") as record:
            nf.record_calibration(8.0)
    finally:
        nf.disconnect()
    assert record[0].filename == __file__


@pytest.mark.filterwarnings("ignore:No calibration epochs")
def test_each_run_is_saved_and_holds_only_its_own_data(tmp_path):
    from mne_rt.rt_stream import _sleep

    nf = _calibration_session(tmp_path)
    try:
        _sleep(3.0)  # the stream's buffer now holds data from before the call
        nf.record_calibration(6.0)
        nf.record_calibration(6.0)
    finally:
        nf.disconnect()
    runs = sorted(tmp_path.rglob("*_task-calibration_run-*_eeg.fif"))
    assert [p.name.split("_run-")[1] for p in runs] == ["01_eeg.fif", "02_eeg.fif"]
    for path in runs:
        raw = mne.io.read_raw_fif(path, verbose=False)
        assert raw.times[-1] < 6.6
