"""Bad channels found on the baseline, and the ``bad_channels`` and
``bad_windows`` entries of record_main's ``track``."""

from __future__ import annotations

import csv
import json
import logging
import warnings

import numpy as np
import pytest

from mne_rt.tests._helpers import _CountingProtocol, _make_rt_stream
from mne_rt.viz import SessionMonitor

pytestmark = pytest.mark.usefixtures("fast_clock")

SFREQ = 256.0


def _eeg(info, duration, *, flat=(), bursts=(), seed=0):
    """A 10 Hz rhythm shared by every channel plus a little noise of their own,
    so neighbours correlate as on a scalp; ``flat`` channels carry nothing and
    ``bursts`` are ``(start_s, stop_s)`` spans of 300 µV on half the channels."""
    rng = np.random.default_rng(seed)
    n = int(duration * SFREQ)
    t = np.arange(n) / SFREQ
    data = 20e-6 * np.sin(2 * np.pi * 10 * t) + 3e-6 * rng.standard_normal(
        (len(info["ch_names"]), n)
    )
    for start, stop in bursts:
        span = slice(int(start * SFREQ), int(stop * SFREQ))
        data[: data.shape[0] // 2, span] += 300e-6 * rng.standard_normal((data.shape[0] // 2, 1))
    for ch in flat:
        data[info["ch_names"].index(ch)] = 0.0
    return data


def _with_baseline(nf, info, baseline):
    """The baseline set directly, so it is clean whatever the stream plays."""
    import mne

    nf.raw_baseline = mne.io.RawArray(baseline, info.copy(), verbose=False)


def test_find_bad_channels_leaves_a_flat_channel_out(tmp_path, array_info):
    flat = array_info["ch_names"][3]
    nf = _make_rt_stream(tmp_path, bandpass_freq=(1.0, 40.0))
    data = _eeg(array_info, 20.0, flat=[flat])
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        _with_baseline(nf, array_info, data)
        assert nf.find_bad_channels() == [flat]
        assert flat in nf.rec_info["bads"]
        assert flat not in nf._acquired_ch_names()
        window, _ = nf._read_window(0.5)
        assert window.shape[0] == len(array_info["ch_names"]) - 1
        assert nf.find_bad_channels() == []  # nothing new the second time
    finally:
        nf.save()


def test_find_bad_channels_finds_nothing_on_clean_channels(tmp_path, array_info):
    nf = _make_rt_stream(tmp_path, bandpass_freq=(1.0, 40.0))
    data = _eeg(array_info, 20.0)
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        _with_baseline(nf, array_info, data)
        assert nf.find_bad_channels() == []
    finally:
        nf.save()


@pytest.mark.parametrize("bandpass_freq", [None, (1.0, 40.0)])
def test_find_bad_channels_warns_without_a_bandpass(tmp_path, array_info, bandpass_freq):
    """No band-pass: drifts and line noise stay in the scored windows, and
    the call says so. With one, it stays quiet."""
    nf = _make_rt_stream(tmp_path, bandpass_freq=bandpass_freq)
    data = _eeg(array_info, 20.0)
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        _with_baseline(nf, array_info, data)
        if bandpass_freq is None:
            with pytest.warns(RuntimeWarning, match="without a band-pass"):
                assert nf.find_bad_channels() == []
        else:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                assert nf.find_bad_channels() == []
            assert not [w for w in caught if "without a band-pass" in str(w.message)]
    finally:
        nf.save()


@pytest.mark.parametrize(
    "attr", ["asr", "gedai", "maxwell_filter", "orica", "decoder", "inv", "fwd", "src"]
)
def test_find_bad_channels_refuses_once_something_is_fitted(tmp_path, array_info, attr):
    nf = _make_rt_stream(tmp_path)
    data = _eeg(array_info, 20.0)
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        _with_baseline(nf, array_info, data)
        setattr(nf, attr, object())
        with pytest.raises(RuntimeError, match="right after record_baseline"):
            nf.find_bad_channels()
    finally:
        setattr(nf, attr, None)
        nf.save()


def test_find_bad_channels_needs_a_baseline(tmp_path):
    with pytest.raises(RuntimeError, match="record_baseline"):
        _make_rt_stream(tmp_path).find_bad_channels()


def test_bad_windows_are_rejected_and_saved_as_missing(tmp_path, array_info):
    pytest.importorskip("pyriemann")
    nf = _make_rt_stream(tmp_path)
    # A burst every 4 s: a window that touches one is far outside the baseline.
    data = _eeg(array_info, 16.0, bursts=[(2.0, 2.5), (6.0, 6.5), (10.0, 10.5), (14.0, 14.5)])
    protocol = _CountingProtocol()
    monitor = SessionMonitor(0)
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        _with_baseline(nf, array_info, _eeg(array_info, 30.0, seed=1))
        nf.record_main(
            duration=12.0,
            modality="sensor_power",
            protocol=protocol,
            viewers=[],
            track={"bad_windows": True},
            save=("tsv",),
            outputs=[monitor],
        )
        rejected = np.array(nf.window_rejected, bool)
        # A page's trace: each series one entry per window, so the rewards
        # shaded under it are the windows' own.
        recent = monitor.state()["feedback"]["recent"]["sensor_power"]
        assert len(recent["rewarded"]) == len(recent["values"]) == len(rejected)
        assert not np.array(recent["rewarded"])[rejected].any()
        values = np.array(nf.nf_data["sensor_power"])
        # Each window whole, from the recording: the kept pieces are its new samples only.
        rec, t0, _ = nf._continuous_raw()
        starts = np.round((np.array(nf.window_onsets) - t0) * SFREQ).astype(int)
        n_win = int(round(np.median(nf.window_durations) * SFREQ))
        # The first window may start before the stream had filled its buffer.
        loud = np.array([np.abs(rec[:, max(i, 0) : i + n_win]).max() > 100e-6 for i in starts])
        assert rejected.any() and not rejected.all()
        # The potato rejects the windows the bursts reach, and only those.
        assert (rejected == loud).mean() >= 0.9
        assert np.isnan(values[rejected]).all() and np.isfinite(values[~rejected]).all()
        assert len(protocol.values) == (~rejected).sum()
        assert np.all(np.array(nf.reward_data["sensor_power"])[rejected] == 0.0)
        assert nf.bad_window_rate == pytest.approx(rejected.mean())
        saved = nf.save(bids_tsv=True)
    except BaseException:
        nf.save()
        raise
    finally:
        monitor.close()
    payload = json.loads(saved["nf_data"].read_text())  # valid JSON: no NaN in it
    assert payload["meta"]["bad_window_rate"] == pytest.approx(rejected.mean())
    assert payload["windows"]["rejected"] == rejected.astype(int).tolist()
    assert [v is None for v in payload["data"]["sensor_power"]] == rejected.tolist()
    with open(saved["nf_tsv"], newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    assert [r["rejected"] for r in rows] == [str(int(v)) for v in rejected]
    assert [r["sensor_power"] == "n/a" for r in rows] == rejected.tolist()


def test_rejected_windows_leave_the_z_scoring_alone(tmp_path, array_info):
    """The running mean is learned from used windows only."""
    pytest.importorskip("pyriemann")
    nf = _make_rt_stream(tmp_path)
    data = _eeg(array_info, 16.0, bursts=[(3.0, 4.0), (9.0, 10.0)])
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        _with_baseline(nf, array_info, _eeg(array_info, 30.0, seed=1))
        nf.record_main(
            duration=12.0,
            modality="sensor_power",
            viewers=[],
            normalize={"warmup": 4},
            track={"bad_windows": True},
        )
        values = np.array(nf.nf_data["sensor_power"])
        used = values[~np.array(nf.window_rejected, bool)][4:]
        # Bursts are 100x the rhythm's power: had they reached the running
        # statistics, the used windows would sit far from zero.
        assert np.all(np.abs(used) < 10)
    finally:
        nf.save()


def test_bad_windows_need_a_long_enough_baseline(tmp_path, array_info):
    pytest.importorskip("pyriemann")
    nf = _make_rt_stream(tmp_path)
    data = _eeg(array_info, 16.0)
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        with pytest.raises(RuntimeError, match="record_baseline"):
            nf.record_main(duration=2.0, viewers=[], track={"bad_windows": True})
        _with_baseline(nf, array_info, data[:, : int(5 * SFREQ)])
        with pytest.raises(ValueError, match="at least 10 baseline windows"):
            nf.record_main(duration=2.0, viewers=[], track={"bad_windows": True})
    finally:
        nf.save()


def test_a_channel_going_bad_is_reported_not_dropped(tmp_path, array_info, caplog):
    flat = array_info["ch_names"][5]
    nf = _make_rt_stream(tmp_path)
    data = _eeg(array_info, 16.0, flat=[flat])
    logger = logging.getLogger("mne_rt")
    logger.addHandler(caplog.handler)
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        nf.record_main(
            duration=4.0,
            modality="sensor_power",
            viewers=[],
            track={"bad_channels": {"method": "flat", "history_windows": 4}},
        )
        assert list(nf.bad_channels_found) == [flat]
        assert all(c.shape[0] == len(array_info["ch_names"]) for c in nf._raw_chunks)
        assert sum(f"Channel {flat} looks bad" in r.getMessage() for r in caplog.records) == 1
        assert nf._session_meta()["bad_channels_found"] == nf.bad_channels_found
    finally:
        logger.removeHandler(caplog.handler)
        nf.save()


def test_untracked_sessions_record_none(tmp_path, array_info):
    nf = _make_rt_stream(tmp_path)
    try:
        nf.connect_to_array(_eeg(array_info, 8.0), array_info, n_repeat=np.inf)
        nf.record_main(duration=2.0, viewers=[])
        meta = nf._session_meta()
        assert meta["bad_window_rate"] is None and meta["bad_channels_found"] is None
        assert nf.window_rejected == []
    finally:
        nf.save()


def test_a_transient_at_the_start_names_no_channel(tmp_path, array_info, monkeypatch):
    """One flagged window is not a full history: nothing is reported."""
    from mne_rt.preprocessing.bad_channel_detector import BadChannelDetector

    verdicts = iter([True])  # every channel flat in the first window only
    monkeypatch.setattr(
        BadChannelDetector,
        "_criterion_flat",
        lambda self, data: np.full(data.shape[0], next(verdicts, False)),
    )
    nf = _make_rt_stream(tmp_path)
    try:
        nf.connect_to_array(_eeg(array_info, 16.0), array_info, n_repeat=np.inf)
        nf.record_main(
            duration=4.0,
            viewers=[],
            track={"bad_channels": {"method": "flat", "history_windows": 4}},
        )
        assert nf.bad_channels_found == {}
    finally:
        nf.save()


def test_rejected_windows_leave_the_latency_summary_finite(tmp_path, array_info):
    pytest.importorskip("pyriemann")
    nf = _make_rt_stream(tmp_path)
    data = _eeg(array_info, 16.0, bursts=[(2.0, 3.0), (8.0, 9.0)])
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        _with_baseline(nf, array_info, _eeg(array_info, 30.0, seed=1))
        nf.record_main(
            duration=10.0,
            modality="sensor_power",
            viewers=[],
            track={"bad_windows": True},
            estimate_delays=True,
        )
        assert any(nf.window_rejected)
        delays = nf.method_delays["sensor_power"]
        assert len(delays) == len(nf.window_rejected) - sum(nf.window_rejected)
        assert np.isfinite(delays).all()
    finally:
        nf.save()


def test_lms_says_when_its_reference_is_marked_bad(tmp_path, array_info):
    ref = array_info["ch_names"][0]
    nf = _make_rt_stream(tmp_path, artifact_correction="lms")
    try:
        nf.connect_to_array(_eeg(array_info, 8.0), array_info, n_repeat=np.inf)
        nf.rec_info["bads"] = [ref]
        with pytest.raises(ValueError, match="reference channel .* is marked bad"):
            nf.record_main(duration=2.0, viewers=[], ref_channel=ref)
    finally:
        nf.rec_info["bads"] = []
        nf.save()


def test_artifact_rate_uses_peak_to_peak_amplitude(tmp_path, array_info):
    """A constant offset is not an artifact; a swing around zero is."""
    rng = np.random.default_rng(0)
    n_ch = len(array_info["ch_names"])
    n = int(6 * SFREQ)
    t = np.arange(n) / SFREQ

    def rate(data, session):
        nf = _make_rt_stream(tmp_path, session=session)
        try:
            nf.connect_to_array(data, array_info, n_repeat=np.inf)
            nf.record_main(duration=6.0, viewers=[], track={"artifact_rate": 100.0})
        finally:
            saved = nf.save()
        # Each window's flag is saved, so a replay can show which windows they were.
        flags = json.loads(saved["nf_data"].read_text())["windows"]["artifact"]
        assert flags == nf.window_artifact and np.mean(flags) == nf.artifact_rate
        return nf.artifact_rate

    # By absolute value the offset session would score 1.0 and the swing 0.0.
    offset = 150e-6 + 1e-6 * rng.standard_normal((n_ch, n))
    assert rate(offset, "01") < 0.5

    swing = 60e-6 * np.sin(2 * np.pi * 10 * t) + 1e-6 * rng.standard_normal((n_ch, n))
    assert rate(swing, "02") == 1.0


def test_artifact_rate_leaves_non_brain_channels_out(tmp_path, array_info, caplog):
    """EOG blinks and stim pulses are not EEG artifacts; a session with no EEG
    or MEG channel says its rate is not tracked."""
    import mne

    n = int(6 * SFREQ)
    t = np.arange(n) / SFREQ
    info = mne.create_info(
        array_info["ch_names"] + ["EOG1", "STI"],
        SFREQ,
        ["eeg"] * len(array_info["ch_names"]) + ["eog", "stim"],
    )
    info.set_montage(array_info.get_montage())
    data = 1e-6 * np.random.default_rng(0).standard_normal((len(info["ch_names"]), n))
    data[-2] = 300e-6 * np.sin(2 * np.pi * 0.5 * t)  # blinks
    data[-1] = 5.0 * (np.arange(n) % int(SFREQ) == 0)  # a trigger every second

    nf = _make_rt_stream(tmp_path)
    try:
        nf.connect_to_array(data, info, n_repeat=np.inf)
        nf.record_main(duration=6.0, viewers=[], track={"artifact_rate": 100.0})
        assert nf.artifact_rate == 0.0
    finally:
        nf.save()

    nf = _make_rt_stream(tmp_path, session="02")
    try:
        nf.connect_to_array(data, info, n_repeat=np.inf)
        logging.getLogger("mne_rt").addHandler(caplog.handler)  # it does not propagate
        nf.record_main(duration=2.0, picks=["EOG1"], viewers=[], track={"artifact_rate": 100.0})
        assert "not tracked" in caplog.text
    finally:
        logging.getLogger("mne_rt").removeHandler(caplog.handler)
        nf.save()


def test_artifact_rate_still_checks_untyped_channels(tmp_path):
    """Streams without channel types arrive as misc: still checked in µV."""
    import mne

    n = int(6 * SFREQ)
    info = mne.create_info([f"X{i}" for i in range(4)], SFREQ, "misc")
    data = 300e-6 * np.sin(2 * np.pi * 10 * np.arange(n) / SFREQ) * np.ones((4, 1))
    nf = _make_rt_stream(tmp_path, montage=None)
    try:
        nf.connect_to_array(data, info, n_repeat=np.inf)
        nf.record_main(duration=4.0, viewers=[], track={"artifact_rate": 100.0})
        assert nf.artifact_rate == 1.0
    finally:
        nf.save()


def test_artifact_rate_says_meg_keeps_its_own_limits(tmp_path, caplog):
    import mne

    n = int(4 * SFREQ)
    info = mne.create_info([f"MEG{i:03d}" for i in range(4)], SFREQ, "mag")
    data = 1e-13 * np.random.default_rng(0).standard_normal((4, n))
    nf = _make_rt_stream(tmp_path, montage=None, data_type="meg")
    try:
        nf.connect_to_array(data, info, n_repeat=np.inf)
        logging.getLogger("mne_rt").addHandler(caplog.handler)  # it does not propagate
        nf.record_main(duration=2.0, viewers=[], track={"artifact_rate": 50.0})
        assert "MEG channels use 4000 fT" in caplog.text
        assert nf.artifact_rate == 0.0
    finally:
        logging.getLogger("mne_rt").removeHandler(caplog.handler)
        nf.save()


def test_a_flat_channel_leaves_the_snr_of_the_others(tmp_path, array_info):
    """A flat channel's in-band share is 0/0: it made every window's SNR n/a."""
    flat = array_info["ch_names"][-1]

    def snr(data, session):
        nf = _make_rt_stream(tmp_path, session=session)
        try:
            nf.connect_to_array(data, array_info, n_repeat=np.inf)
            nf.record_main(duration=4.0, viewers=[], track={"snr": (8.0, 13.0)})
            return np.array(nf.snr_data)
        finally:
            nf.save()

    with_flat = snr(_eeg(array_info, 20.0, flat=(flat,)), "01")
    assert np.isfinite(with_flat).all()
    clean = snr(_eeg(array_info, 20.0), "02")
    # The same rhythm on the other channels: the same SNR, give or take the noise.
    assert np.median(with_flat) == pytest.approx(np.median(clean), abs=1.0)
