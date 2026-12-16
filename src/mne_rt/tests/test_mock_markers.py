"""connect_mock_markers: a replayed recording's annotations as the session's markers."""

from __future__ import annotations

import mne
import numpy as np
import pytest

from mne_rt.rt_stream import _version_tuple
from mne_rt.tests._helpers import _make_rt_stream

_needs_mne_lsl_19 = pytest.mark.skipif(
    _version_tuple(__import__("mne_lsl").__version__) < (1, 9),
    reason="mne-lsl < 1.9 cannot mark a zero-duration annotation",
)


@pytest.fixture
def annotated_fif(tmp_path):
    """12 s of EEG whose annotations alternate "left" and "right" every 2 s."""
    montage = mne.channels.make_standard_montage("easycap-M1")
    info = mne.create_info(montage.ch_names[:8], 256.0, "eeg")
    info.set_montage(montage)
    data = 1e-6 * np.random.default_rng(0).standard_normal((8, int(12 * 256)))
    raw = mne.io.RawArray(data, info, verbose=False)
    onsets = np.arange(0.0, 12.0, 2.0)
    raw.set_annotations(mne.Annotations(onsets, 0.0, ["left", "right"] * 3))
    fname = tmp_path / "annotated-raw.fif"
    raw.save(fname, verbose=False)
    return fname


@_needs_mne_lsl_19
def test_annotations_label_the_windows(tmp_path, annotated_fif):
    nf = _make_rt_stream(tmp_path, montage=None)
    try:
        nf.connect_to_lsl(mock_lsl=True, fname=str(annotated_fif), timeout=15.0)
        nf.connect_mock_markers()
        assert nf.marker_id == {"left": 1, "right": 2}
        nf.record_main(duration=8.0, modality="sensor_power", winsize=1.0, viewers=[], save=())
        conditions = [c for c in nf.window_conditions if c is not None]
    finally:
        nf.save()
    assert set(conditions) == {"left", "right"}
    # Each 2 s block gives a run of windows of one condition, alternating.
    runs = [c for k, c in enumerate(conditions) if k == 0 or c != conditions[k - 1]]
    assert all(a != b for a, b in zip(runs, runs[1:]))
    assert len(runs) >= 3


@_needs_mne_lsl_19
def test_refused_without_a_mock_player_or_annotations(tmp_path, short_mock_fif, array_info):
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(np.zeros((array_info["nchan"], 512)), array_info)
    with pytest.raises(RuntimeError, match="mock_lsl=True"):
        nf.connect_mock_markers()
    nf.disconnect()

    nf = _make_rt_stream(tmp_path, montage=None)
    try:
        nf.connect_to_lsl(mock_lsl=True, fname=str(short_mock_fif), timeout=15.0)
        with pytest.raises(ValueError, match="no annotations"):
            nf.connect_mock_markers()
    finally:
        nf.save()


@_needs_mne_lsl_19
def test_durations_end_conditions_and_bad_spans_are_not_conditions(tmp_path):
    montage = mne.channels.make_standard_montage("easycap-M1")
    info = mne.create_info(montage.ch_names[:8], 256.0, "eeg")
    info.set_montage(montage)
    raw = mne.io.RawArray(
        1e-6 * np.random.default_rng(0).standard_normal((8, int(16 * 256))), info, verbose=False
    )
    # 2 s cues every 4 s, with rest between, and a bad span over one rest.
    onsets = [0.0, 4.0, 8.0, 12.0, 6.0]
    raw.set_annotations(
        mne.Annotations(onsets, [2.0, 2.0, 2.0, 2.0, 1.0], ["left", "right"] * 2 + ["BAD_muscle"])
    )
    fname = tmp_path / "durations-raw.fif"
    raw.save(fname, verbose=False)

    nf = _make_rt_stream(tmp_path, montage=None)
    try:
        nf.connect_to_lsl(mock_lsl=True, fname=str(fname), timeout=15.0)
        nf.connect_mock_markers()
        assert nf.marker_id == {"left": 2, "right": 3}  # BAD_muscle is channel 1
        epochs = nf.record_calibration(10.0, winsize=0.5, step=0.25, discard=0.0)
        nf.record_main(duration=10.0, modality="sensor_power", winsize=1.0, viewers=[], save=())
        conditions = list(nf.window_conditions)
    finally:
        nf.save()
    # Where the replay is depends on timing; only cues and the rests between appear.
    assert None in conditions[2:]
    assert set(conditions) - {None} and set(conditions) <= {"left", "right", None}
    # Epochs lie within the 2 s cues: at most 7 per cue of 0.5 s every 0.25 s.
    n_cues = 4  # 2 s cues every 4 s, from wherever the replay is in 10 s
    assert 0 < len(epochs) <= 7 * n_cues


def test_refused_on_an_mne_lsl_that_cannot_mark_zero_durations(tmp_path, monkeypatch):
    import mne_lsl

    monkeypatch.setattr(mne_lsl, "__version__", "1.8.0")
    nf = _make_rt_stream(tmp_path, montage=None)
    with pytest.raises(RuntimeError, match="mne-lsl 1.9"):
        nf.connect_mock_markers()
