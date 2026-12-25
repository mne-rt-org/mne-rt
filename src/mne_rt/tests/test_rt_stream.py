"""RTStream construction and validation, corrector fitting, source
configuration, bad channels, the head model, and the brain display's inverse.
"""

from __future__ import annotations

import pathlib
from pathlib import Path

import numpy as np
import pytest

from mne_rt.tests._helpers import _make_array_data, _make_baseline_raw, _make_rt_stream

pytestmark = pytest.mark.usefixtures("fast_clock")


@pytest.mark.parametrize(
    "bandpass, notch, suppressed",
    [
        (None, None, ()),
        ((5, 140), None, (1,)),
        (None, 50.0, (50,)),
        ((5, 140), [50.0, 100.0], (1, 50, 100)),
        (None, (50, 100), (50, 100)),
        (None, np.array([50.0, 100.0]), (50, 100)),
    ],
)
def test_filtered_baseline(tmp_path, bandpass, notch, suppressed):
    import mne

    sfreq = 500
    freqs = (1, 10, 50, 100)
    t = np.arange(10 * sfreq) / sfreq
    signal = sum(np.sin(2 * np.pi * freq * t) for freq in freqs) * 1e-6
    signal[:sfreq] = 0  # A causal filter cannot respond before the signal starts.
    nf = _make_rt_stream(tmp_path, bandpass_freq=bandpass, notch_freq=notch)
    nf.raw_baseline = mne.io.RawArray(
        [signal], mne.create_info(["Cz"], sfreq, "eeg"), verbose=False
    )

    filtered = nf._filtered_baseline()[0]

    np.testing.assert_array_equal(filtered[:sfreq], 0)
    np.testing.assert_array_equal(nf.raw_baseline.get_data()[0], signal)
    # The final second spans whole cycles, after filter transients have settled.
    amplitudes = 2 * np.abs(np.fft.rfft(filtered[-sfreq:])) / sfreq
    for freq in freqs:
        expected = 0 if freq in suppressed else 1e-6
        assert amplitudes[freq] == pytest.approx(expected, abs=0.05e-6)


def _baseline_of(nf, signal, sfreq=500):
    import mne

    nf.raw_baseline = mne.io.RawArray(
        np.atleast_2d(signal), mne.create_info(["Cz"], sfreq, "eeg"), verbose=False
    )


def test_filtered_baseline_starts_at_the_data_level(tmp_path):
    """An electrode offset does not ring through the filters, as on the stream."""
    sfreq = 500
    t = np.arange(10 * sfreq) / sfreq
    signal = 5e-3 + 1e-6 * np.sin(2 * np.pi * 10 * t)
    nf = _make_rt_stream(tmp_path, notch_freq=50.0)
    nf.notch_freq = 50.0  # set by hand after construction, as a float
    _baseline_of(nf, signal)
    filtered = nf._filtered_baseline()[0]
    assert np.ptp(filtered - 5e-3) < 3e-6


def test_filtered_baseline_is_not_filtered_twice(tmp_path):
    """A baseline recorded through the stream's own filters is returned as is."""
    nf = _make_rt_stream(tmp_path, bandpass_freq=(1.0, 40.0), notch_freq=50.0)
    signal = np.random.default_rng(0).standard_normal(5000) * 1e-6
    _baseline_of(nf, signal)
    nf._prefiltered_baseline = nf.raw_baseline
    np.testing.assert_array_equal(nf._filtered_baseline()[0], signal)
    _baseline_of(nf, signal)  # one set by hand afterwards is filtered
    assert not np.allclose(nf._filtered_baseline()[0], signal)


def test_an_array_stream_filters_causally_as_its_baseline_is(tmp_path):
    """ArrayStream filters as a live stream does, so the baseline matches it."""
    import mne

    from mne_rt.rt_stream import ArrayStream

    sfreq = 500
    signal = np.random.default_rng(1).standard_normal(10 * sfreq) * 1e-6
    signal[: 2 * sfreq] = 0  # a causal filter cannot respond before the signal
    info = mne.create_info(["Cz"], sfreq, "eeg")
    stream = ArrayStream(signal[np.newaxis], info)
    stream.filter(1.0, 40.0).notch_filter([50.0, 100.0])
    nf = _make_rt_stream(tmp_path, bandpass_freq=(1.0, 40.0), notch_freq=(50, 100))
    _baseline_of(nf, signal, sfreq)
    nf.stream = stream
    np.testing.assert_allclose(nf._filtered_baseline(), stream._source)
    np.testing.assert_array_equal(stream._source[0, : 2 * sfreq], 0)
    assert np.abs(stream._source[0, 2 * sfreq :]).max() > 0


def test_a_session_is_laid_out_under_its_subject_and_session(tmp_path):
    nf = _make_rt_stream(tmp_path, subject_id="newsub", session="pre")
    assert (nf.subject_id, nf.session) == ("newsub", "pre")
    assert Path(nf.subjects_dir) == tmp_path
    assert nf.subject_dir == tmp_path / "sub-newsub" / "ses-pre"


@pytest.mark.parametrize(
    "override",
    [
        {"subject_id": ""},
        {"session": ""},
        {"data_type": "fnirs"},
        {"artifact_correction": "invalid_method"},
        {"notch_freq": -50},
        {"notch_freq": [50, 0]},
        {"notch_freq": []},
    ],
    ids=lambda o: next(iter(o)),
)
def test_invalid_arguments_raise(subjects_dir, override):
    """The error names the argument at fault."""
    from mne_rt import RTStream

    kwargs = dict(subject_id="sub01", session="01", subjects_dir=subjects_dir, montage="easycap-M1")
    with pytest.raises(ValueError, match=next(iter(override))):
        RTStream(**{**kwargs, **override})


def test_modality_params_setter(tmp_path):
    nf = _make_rt_stream(tmp_path)
    nf.modality_params = {"sensor_power": {"frange": [8, 12]}}
    assert nf.modality_params["sensor_power"]["frange"] == [8, 12]
    with pytest.raises(ValueError):
        nf.modality_params = "not_a_dict"
    with pytest.raises(ValueError, match="blocks"):
        nf.run_blocks(blocks=[])


def test_fit_asr_before_baseline_raises(tmp_path):
    nf = _make_rt_stream(tmp_path)
    with pytest.raises(RuntimeError, match="record_baseline"):
        nf.fit_asr()


def test_fit_asr_happy_path(tmp_path):
    from mne_rt.tools import ASRDenoiser

    nf = _make_rt_stream(tmp_path)
    nf.raw_baseline = _make_baseline_raw()
    nf.fit_asr(cutoff=3.0)
    assert isinstance(nf.asr, ASRDenoiser)
    assert nf.asr.thresholds.shape == (8,)


def test_fit_cwl_before_baseline_raises(tmp_path):
    nf = _make_rt_stream(tmp_path)
    with pytest.raises(RuntimeError, match="record_baseline"):
        nf.fit_cwl(reference_picks=["CWL1"])


def test_fit_cwl_requires_nonempty_known_picks(tmp_path):
    nf = _make_rt_stream(tmp_path, artifact_correction="cwl")
    nf.raw_baseline = _make_baseline_raw(n_channels=8)
    nf.rec_info = nf.raw_baseline.info
    with pytest.raises(ValueError, match="reference_picks"):
        nf.fit_cwl(reference_picks=[])
    with pytest.raises(ValueError, match="does not exist"):
        nf.fit_cwl(reference_picks=["NOT_A_CHANNEL"])


def test_cwl_resolves_names_after_bads_shift_acquired_indices(tmp_path):
    nf = _make_rt_stream(tmp_path, artifact_correction="cwl")
    nf.raw_baseline = _make_baseline_raw(n_channels=5)
    nf.rec_info = nf.raw_baseline.info
    nf.rec_info["bads"] = ["EEG000"]
    nf.fit_cwl(reference_picks=["EEG001", "EEG002"])

    acquired = nf._acquired_ch_names()
    assert acquired == ["EEG001", "EEG002", "EEG003", "EEG004"]
    assert nf._cwl_reference_picks == [0, 1]
    assert nf._cwl_eeg_picks == [2, 3]


def test_fit_cwl_happy_path(tmp_path):
    from mne_rt.tools import CWLReferenceDenoiser

    nf = _make_rt_stream(tmp_path, artifact_correction="cwl")
    nf.raw_baseline = _make_baseline_raw(n_channels=8)
    nf.rec_info = nf.raw_baseline.info
    nf.fit_cwl(reference_picks=["EEG000", "EEG001"], ridge=1e-3)
    assert isinstance(nf.cwl, CWLReferenceDenoiser)
    assert nf.cwl.reference_picks == [0, 1]
    assert nf.cwl.ridge == 1e-3


def test_fit_gedai_before_baseline_raises(tmp_path):
    nf = _make_rt_stream(tmp_path)
    with pytest.raises(RuntimeError, match="record_baseline"):
        nf.fit_gedai()


def test_fit_gedai_band_filter_mode(tmp_path):
    from mne_rt.tools import GEDAIDenoiser

    nf = _make_rt_stream(tmp_path)
    nf.raw_baseline = _make_baseline_raw()
    nf.rec_info = nf.raw_baseline.info
    nf.fit_gedai(band=(8.0, 13.0), use_leadfield=False)
    assert isinstance(nf.gedai, GEDAIDenoiser)


@pytest.mark.parametrize("multiband", [True, "causal"])
@pytest.mark.parametrize("cycles", [None, 4])
def test_fit_gedai_multiband_options(tmp_path, monkeypatch, multiband, cycles):
    from unittest.mock import Mock

    import mne_rt.rt_stream as module

    model = Mock(n_bands=8, latency=12.78)
    constructor = Mock(return_value=model)
    monkeypatch.setattr(module, "AdaptiveMultibandGEDAIDenoiser", constructor)
    nf = _make_rt_stream(tmp_path)
    nf.raw_baseline = _make_baseline_raw()
    nf.rec_info = nf.raw_baseline.info
    nf.fit_gedai(
        use_leadfield=False,
        multiband=multiband,
        cycles_per_wavelet=cycles,
        causal_wavelet_low_cutoff=1.0,
        causal_prefilter_mode="none",
        causal_broadband_pass=False,
    )
    expected_cycles = cycles if cycles is not None else 6
    assert constructor.call_args.kwargs["cycles_per_wavelet"] == expected_cycles
    assert constructor.call_args.kwargs["wavelet_low_cutoff"] == 1.0
    assert nf.gedai is model
    assert constructor.call_args.kwargs["prefilter_mode"] == "none"
    assert constructor.call_args.kwargs["broadband_pass"] is False
    model.fit.assert_called_once()


@pytest.mark.parametrize(
    "bandpass, warns",
    [
        (None, False),
        ((1.0, 40.0), False),
        ((4.0, 30.0), False),
        ((None, 30.0), False),
        ((6.0, 40.0), True),
        ((1.0, 25.0), True),
        ((8.0, 13.0), True),
    ],
)
def test_fit_gedai_multiband_warns_on_a_narrow_session_filter(
    tmp_path, monkeypatch, bandpass, warns
):
    """Its calibration on the unfiltered baseline was checked down to 4-30 Hz only."""
    import warnings
    from unittest.mock import Mock

    import mne_rt.rt_stream as module

    monkeypatch.setattr(
        module, "AdaptiveMultibandGEDAIDenoiser", Mock(return_value=Mock(n_bands=8, latency=1.0))
    )
    nf = _make_rt_stream(tmp_path)
    nf.bandpass_freq = bandpass
    nf.raw_baseline = _make_baseline_raw()
    nf.rec_info = nf.raw_baseline.info
    if warns:
        with pytest.warns(RuntimeWarning, match="4-30 Hz"):
            nf.fit_gedai(use_leadfield=False, multiband="causal")
    else:
        with warnings.catch_warnings():
            warnings.filterwarnings("error", message=".*4-30 Hz")
            nf.fit_gedai(use_leadfield=False, multiband="causal")


def test_fit_gedai_multiband_refuses_meg(tmp_path):
    """Multiband SENSAI only implements gedai's EEG objective; refuse MEG rather
    than calibrate it with the wrong model."""
    nf = _make_rt_stream(tmp_path)
    nf.raw_baseline = _make_baseline_raw()
    nf.data_type = "meg"
    with pytest.raises(ValueError, match="EEG only"):
        nf.fit_gedai(use_leadfield=False, multiband="causal")


@pytest.mark.parametrize("multiband", ["windowed", "invalid", 1, None])
def test_fit_gedai_rejects_unsupported_multiband_mode(tmp_path, multiband):
    nf = _make_rt_stream(tmp_path)
    nf.raw_baseline = _make_baseline_raw()
    with pytest.raises(ValueError, match="multiband"):
        nf.fit_gedai(use_leadfield=False, multiband=multiband)


def test_fit_gedai_preserves_positional_verbose(tmp_path, monkeypatch):
    from unittest.mock import Mock

    import mne_rt.rt_stream as module

    model = Mock()
    constructor = Mock(return_value=model)
    monkeypatch.setattr(module, "GEDAIDenoiser", constructor)
    nf = _make_rt_stream(tmp_path)
    nf.raw_baseline = _make_baseline_raw()
    nf.rec_info = nf.raw_baseline.info
    nf.fit_gedai((8.0, 13.0), 0.01, False, "ERROR")
    assert nf.gedai is model
    model.fit_from_raw.assert_called_once()


def test_fit_maxwell_before_connect_raises(tmp_path):
    nf = _make_rt_stream(tmp_path, data_type="meg")
    with pytest.raises(RuntimeError, match="connect_to_lsl"):
        nf.fit_maxwell()


def test_fit_maxwell_happy_path(tmp_path, meg_info):
    nf = _make_rt_stream(tmp_path, data_type="meg", montage=None)
    nf.rec_info = meg_info
    nf.fit_maxwell()
    assert nf.maxwell_filter.mode == "sss"


def test_run_orica_sets_instance(tmp_path):
    from mne_rt.tools import ORICA

    nf = _make_rt_stream(tmp_path)
    nf.run_orica(n_channels=8, block_size=64)
    assert isinstance(nf.orica, ORICA)


@pytest.mark.parametrize(
    "kwargs, atlas",
    [
        ({}, "aparc"),
        # 'aparc' is an annot with no .mgz, so a volume session must not use it.
        ({"source_space": "volume"}, "aparc+aseg"),
        ({"source_space": "volume", "source_atlas": "aseg"}, "aseg"),
    ],
)
def test_the_source_atlas_follows_the_source_space(tmp_path, kwargs, atlas):
    nf = _make_rt_stream(tmp_path, **kwargs)
    assert nf.source_space == kwargs.get("source_space", "surface")
    assert nf.source_atlas == atlas
    assert nf.src is None and nf.data_cov is None


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"source_space": "mixed"}, "source_space"),
        ({"source_pos": 0}, "source_pos"),
        ({"source_pos": -1}, "source_pos"),
        ({"source_pos": "5"}, "source_pos"),
    ],
)
def test_invalid_source_arguments_raise(tmp_path, kwargs, match):
    with pytest.raises(ValueError, match=match):
        _make_rt_stream(tmp_path, **kwargs)


def test_source_pos_stored(tmp_path):
    assert _make_rt_stream(tmp_path, source_pos=3.0).source_pos == 3.0


def _bads_info(n_channels=16):
    """Info with digitised positions, no bads yet."""
    import mne

    from mne_rt._montage import make_standard_montage

    montage = make_standard_montage("colin27_1020")  # standard_1020 before MNE 1.13
    names = [c for c in montage.ch_names if c not in ("T3", "T4", "T5", "T6")][:n_channels]
    info = mne.create_info(names, 250.0, "eeg")
    info.set_montage(montage)
    return info, names


def _connected(tmp_path, info, names, duration=24.0):
    nf = _make_rt_stream(tmp_path, montage=None)
    data = np.random.default_rng(0).standard_normal((len(names), int(250.0 * duration))) * 1e-6
    nf.connect_to_array(data, info, n_repeat=np.inf)
    return nf


def test_acquired_ch_names_excludes_bads(tmp_path):
    """get_data() drops bads; rec_info keeps them. The two must not be confused."""
    info, names = _bads_info()
    nf = _connected(tmp_path, info, names)
    try:
        nf.rec_info["bads"] = [names[2], names[7]]
        acquired = nf._acquired_ch_names()
        assert names[2] not in acquired and names[7] not in acquired
        assert len(acquired) == len(names) - 2
        # rec_info still lists them, which the forward model and Maxwell need
        assert names[2] in nf.rec_info["ch_names"]
        window = nf.stream.get_data(1.0)[0]
        assert window.shape[0] == len(acquired)
    finally:
        nf.save()


def test_record_baseline_with_a_bad_channel_marked_after_connect(tmp_path):
    """Regression: this raised before a session could start.

    Bads are normally identified *after* connecting — during the baseline, or
    by BadChannelDetector — so excluding them at connect time would not help.
    """
    info, names = _bads_info()
    nf = _connected(tmp_path, info, names)
    try:
        nf.rec_info["bads"] = [names[2]]
        nf.record_baseline(baseline_duration=2.0, winsize=1.0)
        assert len(nf.raw_baseline.ch_names) == len(names) - 1
    finally:
        nf.save()


def test_record_main_with_a_bad_channel(tmp_path):
    info, names = _bads_info()
    nf = _connected(tmp_path, info, names)
    try:
        nf.rec_info["bads"] = [names[2]]
        nf.record_main(
            duration=2.0,
            winsize=1.0,
            modality=["sensor_power"],
            viewers=[],
        )
        assert len(nf.nf_data["sensor_power"]) > 0
    finally:
        nf.save()


def test_connectivity_indices_follow_the_acquired_channels(tmp_path):
    """A bad channel shifts every position in the acquired array.

    Indices built from rec_info would silently select the wrong pair.
    """
    info, names = _bads_info()
    nf = _connected(tmp_path, info, names)
    try:
        nf.rec_info["bads"] = [names[0]]  # shifts everything after it
        nf.picks = None
        nf.winsize = 1.0
        nf._sfreq = 250.0
        nf.params = {
            "frange": [8, 13],
            "channels": [[names[3], names[5]]],
            "method": "coh",
            "mode": "cwt_morlet",
            "n_cycles": 5,
        }
        prep = nf._sensor_connectivity_prep()
        acquired = nf._acquired_ch_names()
        assert prep["indices"][0][0] == acquired.index(names[3])
        assert prep["indices"][1][0] == acquired.index(names[5])
    finally:
        nf.save()


def test_no_bad_channels_leaves_indexing_unchanged(tmp_path, array_info):
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info, duration=5.0)
    nf.connect_to_array(data, array_info, n_repeat=np.inf)
    try:
        assert nf._acquired_ch_names() == list(nf.rec_info["ch_names"])
        assert nf._acquired_info() is nf.rec_info
    finally:
        nf.save()


def test_record_baseline_does_not_build_a_head_model(tmp_path, array_info, monkeypatch):
    """A sensor-space baseline must not reach across the network.

    `compute_inv_operator` calls `fetch_fsaverage()`, ~700 MB from osf.io, and
    `record_baseline` used to call it unconditionally -- so four sensor-space
    tests that never look at a source depended on that download, and failed
    whenever OSF was slow.
    """
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    calls = []
    monkeypatch.setattr(type(nf), "compute_inv_operator", lambda self, *a, **kw: calls.append(1))
    try:
        nf.connect_to_array(_make_array_data(array_info), array_info)
        nf.record_baseline(baseline_duration=1.0, winsize=0.5)

        assert nf.raw_baseline is not None
        assert calls == []
        assert nf.src is None
        assert list(pathlib.Path(nf.subject_dir).rglob("*_inv.fif")) == []
    finally:
        nf.save()


def test_head_model_is_built_on_first_request(tmp_path, array_info, monkeypatch):
    """Deferred, not dropped: whatever needs it triggers the build."""
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    calls = []

    def _fake_compute(self, *a, **kw):
        calls.append(1)
        self.src = object()

    monkeypatch.setattr(type(nf), "compute_inv_operator", _fake_compute)
    try:
        nf.connect_to_array(_make_array_data(array_info), array_info)
        nf.record_baseline(baseline_duration=1.0, winsize=0.5)
        assert calls == []

        nf._ensure_head_model("A source modality")
        assert calls == [1]

        # Built once, then reused.
        nf._ensure_head_model("A source modality")
        assert calls == [1]
    finally:
        nf.save()


def test_head_model_without_a_baseline_says_so(tmp_path):
    """The error has to name the missing step, not the missing attribute."""
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    with pytest.raises(RuntimeError, match="record_baseline"):
        nf._ensure_head_model("The brain-activation display")


def test_gedai_leadfield_mode_builds_the_head_model(tmp_path, array_info, monkeypatch):
    """`fit_gedai` gates on `self.fwd`, which nothing else populates now.

    Without this it would fall through to band-filter mode -- a different
    denoising algorithm -- with only a log line to say so.
    """
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    asked = []

    def _fake_ensure(self, reason, **kw):
        asked.append(reason)
        # What the real build leaves behind, which is what the branch reads.
        # Random rather than zeros: GEDAI decomposes it, and a singular
        # leadfield yields NaNs.
        rng = np.random.default_rng(0)
        self.fwd = {"sol": {"data": rng.standard_normal((len(array_info["ch_names"]), 20))}}

    monkeypatch.setattr(type(nf), "_ensure_head_model", _fake_ensure)
    try:
        nf.connect_to_array(_make_array_data(array_info), array_info)
        nf.record_baseline(baseline_duration=1.0, winsize=0.5)
        nf.fit_gedai(use_leadfield=True)
        assert asked == ["GEDAI leadfield mode"]
        assert nf.fwd is not None
    finally:
        nf.save()


def test_head_model_guard_checks_what_the_caller_needs(tmp_path, array_info, monkeypatch):
    """`compute_inv_operator(make_inverse=False)` leaves `src` set but `inv` None.

    Testing only `src` would report the model present and let the
    brain-activation display fail silently later.
    """
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    calls = []

    def _fake_compute(self, *a, **kw):
        calls.append(kw.get("make_inverse"))
        self.src = object()
        self.inv = object() if kw.get("make_inverse") else None

    monkeypatch.setattr(type(nf), "compute_inv_operator", _fake_compute)
    nf.raw_baseline = object()

    # A beamformer needs no inverse, so a forward-only model satisfies it.
    nf.src, nf.inv = object(), None
    nf._ensure_head_model("A beamformer")
    assert calls == []

    # The brain display dereferences `inv`, so it must not be told to proceed.
    nf._ensure_head_model("The brain-activation display", need_inverse=True)
    assert calls == [True]


def test_filters_are_applied_once_per_connection(tmp_path, array_info):
    """mne-lsl appends to the filter chain, so a second block would band-pass twice."""
    nf = _make_rt_stream(tmp_path, montage="easycap-M1", bandpass_freq=(1.0, 40.0))
    nf.connect_to_array(_make_array_data(array_info, duration=40.0), array_info, n_repeat=np.inf)
    applied = []
    original = type(nf.stream).filter

    def _spy(self, *a, **kw):
        applied.append((a, kw))
        return original(self, *a, **kw)

    nf.stream.filter = _spy.__get__(nf.stream)
    nf.run_blocks(
        blocks=[
            dict(
                duration=3.0,
                winsize=1.0,
                modality="sensor_power",
                viewers=[],
            ),
            dict(
                duration=3.0,
                winsize=1.0,
                modality="sensor_power",
                viewers=[],
            ),
        ],
        rest_duration=0.0,
    )

    assert len(applied) == 1


def test_disconnecting_clears_the_filter_flag(tmp_path, array_info):
    """mne-lsl empties its filter chain on disconnect.

    Leaving the flag set would run the next session unfiltered, silently.
    """
    nf = _make_rt_stream(tmp_path, montage="easycap-M1", bandpass_freq=(1.0, 40.0))
    nf.connect_to_array(_make_array_data(array_info, duration=20.0), array_info, n_repeat=np.inf)
    nf.record_main(
        duration=3.0,
        winsize=1.0,
        modality="sensor_power",
        viewers=[],
    )

    assert nf._filters_applied is False


def test_executor_survives_a_thread_that_outlives_the_join(tmp_path, array_info):
    """The pool is shut down when record_main returns, but not unbound.

    Shut down: nothing joined it, so the brain-plot task could still be
    running. Not unbound: rebinding it to None would make a still-running
    acquisition thread submit into `None`, killing it before it stores its raw
    chunks.
    """
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info, duration=20.0), array_info, n_repeat=np.inf)
    try:
        nf.record_main(
            duration=3.0,
            winsize=1.0,
            modality="sensor_power",
            viewers=[],
        )
        assert nf.executor is not None
        assert nf.executor._shutdown
    finally:
        if nf.stream.connected:
            nf.stream.disconnect()


@pytest.mark.parametrize(
    "kwargs", [{"subject_fs_id": "sample"}, {"source_space": "volume"}], ids=["subject", "volume"]
)
def test_brain_kernel_refuses_what_the_display_cannot_draw(tmp_path, kwargs):
    """The display draws fsaverage's cortex: other subjects or a volume source
    space indexed out of range and left it blank, silently."""
    nf = _make_rt_stream(tmp_path)
    for key, value in kwargs.items():
        setattr(nf, key, value)
    with pytest.raises(ValueError, match="fsaverage"):
        nf._brain_kernel()


@pytest.mark.slow
def test_brain_kernel_matches_apply_inverse_raw(tmp_path, array_info):
    """The brain display applies the inverse as one precomputed matrix instead
    of preparing it again for every window (73 ms -> under 1 ms)."""
    import mne
    from mne.minimum_norm import apply_inverse_raw

    # As test_source's fsaverage tests do: OSF being slow is not a failure here.
    try:
        fs_dir = mne.datasets.fetch_fsaverage(verbose=False)
    except Exception as exc:  # pragma: no cover - network/OSF dependent
        pytest.skip(f"fsaverage unavailable: {exc}")
    nf = _make_rt_stream(tmp_path, subjects_fs_dir=str(fs_dir.parent))
    try:
        nf.connect_to_array(_make_array_data(array_info, 20.0), array_info, n_repeat=np.inf)
        nf.rec_info["bads"] = [array_info["ch_names"][2]]
        nf.record_baseline(baseline_duration=4.0, winsize=1.0)
        nf._ensure_head_model("test", need_inverse=True)
        kernel, vertices = nf._brain_kernel()
        w = np.random.default_rng(0).standard_normal((kernel.shape[1], 256)) * 1e-5
        raw = nf._prepare_raw_array(w, use_picks=False)
        ref = apply_inverse_raw(raw, nf.inv, lambda2=1.0 / 9, pick_ori="normal", verbose=False)
        # Relative to the largest value: entries near zero differ by rounding only.
        scale = np.abs(ref.data).max()
        np.testing.assert_allclose(kernel @ w, ref.data, rtol=0, atol=1e-10 * scale)
        assert [len(v) for v in vertices] == [10242, 10242]
    finally:
        nf.save()


def test_brain_source_values_power_activation_and_edge_cases():
    """Above Nyquist the band raised on every window; a very short window
    raised in sosfiltfilt's default padding."""
    from mne_rt.rt_stream import _brain_source_values

    rng = np.random.default_rng(0)
    kernel = rng.standard_normal((50, 4))
    w = rng.standard_normal((4, 250))
    cache = {}
    power, scale = _brain_source_values(kernel, w, (8.0, 13.0), 250.0, cache)
    assert scale > 0
    assert power.shape == (50,) and np.nanpercentile(power, 98) == pytest.approx(1.0)
    assert (8.0, 13.0) in cache  # the filter is built once per band
    act, scale = _brain_source_values(kernel, w, None, 250.0, cache)
    assert scale == pytest.approx(np.percentile(np.abs((kernel @ w).mean(1)), 98))
    np.testing.assert_allclose(act * scale, np.abs((kernel @ w).mean(1)))
    short, _ = _brain_source_values(kernel, w[:, :12], (8.0, 13.0), 250.0, cache)
    assert np.all(np.isfinite(short))
    with pytest.raises(ValueError, match="above what"):
        _brain_source_values(kernel, w, (150.0, 200.0), 250.0, cache)


def test_brain_source_values_ignore_a_nan_source_for_the_scale():
    """One NaN made every value NaN through the percentile."""
    from mne_rt.rt_stream import _brain_source_values

    kernel = np.eye(3)
    kernel[2] = np.nan  # one source without a usable estimate
    w = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    vals, _ = _brain_source_values(kernel, w, None, 250.0, {})
    assert np.isfinite(vals[:2]).all() and np.isnan(vals[2])
    # Still scaled to the 98th percentile of the finite ones, not left raw.
    assert np.nanpercentile(vals, 98) == pytest.approx(1.0)


def test_only_in_memory_streams_run_on_the_fast_clock(array_info):
    """A sped-up clock must never pace a session on a real LSL stream."""
    from mne_lsl.lsl import local_clock

    from mne_rt import rt_stream
    from mne_rt.rt_stream import ArrayStream, _session_timing

    stream = ArrayStream(_make_array_data(array_info, duration=1.0), array_info)
    assert _session_timing(stream) == (rt_stream._clock, rt_stream._sleep)
    assert _session_timing(object())[0] is local_clock  # e.g. a StreamLSL


@pytest.mark.real_time
def test_the_in_memory_clock_is_lsl_s_at_speed_one():
    from mne_lsl.lsl import local_clock

    from mne_rt.rt_stream import _clock

    assert abs(_clock() - local_clock()) < 1e-3
