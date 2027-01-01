"""The record_main loop: failures and their recovery, modalities and
correctors in the loop, combiners, instanced modalities and z-scoring.
"""

from __future__ import annotations

import json
import pathlib
import time
from itertools import product
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from mne_rt import Modality, viz
from mne_rt.modalities import BandRatio, SensorPower
from mne_rt.tests._helpers import (
    _HEADLESS,
    _CountingProtocol,
    _failing_after,
    _make_array_data,
    _make_rt_stream,
)

pytestmark = pytest.mark.usefixtures("fast_clock")


def test_connect_to_array_record_main_end_to_end(tmp_path, array_info):
    """#49's control: record_main now re-raises a failure of the acquisition
    thread, so a run where nothing fails must still return normally (None)."""
    nf = _make_rt_stream(tmp_path, montage="easycap-M1", bandpass_freq=(1.0, 40.0), notch_freq=50.0)
    data = _make_array_data(array_info, duration=20.0)
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        nf.record_baseline(baseline_duration=1.0, winsize=0.5)
        returned = nf.record_main(
            duration=2.0,
            modality="sensor_power",
            viewers=[],
        )
        assert returned is None
        assert len(nf.nf_data["sensor_power"]) > 0
    finally:
        nf.save()


def test_record_main_raises_when_acquisition_fails(tmp_path, array_info, monkeypatch):
    """#49: a failure in the acquisition thread was logged and swallowed, so
    record_main returned as if the run had succeeded."""
    import threading

    thread_hook = []
    monkeypatch.setattr(threading, "excepthook", thread_hook.append)

    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    try:
        nf.connect_to_array(
            _make_array_data(array_info, duration=20.0), array_info, n_repeat=np.inf
        )
        nf.record_baseline(baseline_duration=1.0, winsize=0.5)
        with pytest.raises(RuntimeError, match="stream died"):
            nf.record_main(
                duration=5.0,
                modality=_failing_after(2, RuntimeError("stream died")),
                **_HEADLESS,
            )
        # What was recorded before the failure is kept, and saved as for a
        # successful run ...
        assert len(nf.nf_data["failing"]) == 2
        assert list(tmp_path.rglob("*_beh.json"))
        # ... and the traceback is not printed a second time by the thread.
        assert thread_hook == []
    finally:
        nf.save()


def test_failed_run_is_saved_with_whole_windows_only(tmp_path, array_info):
    """A window that fails part-way is rolled back: the second modality failing
    must not leave the first one, the onsets, the counters or the protocol that
    had already judged it a window ahead."""
    import json

    from mne_rt.protocols import ThresholdProtocol

    protocol = ThresholdProtocol(threshold=0.0, adaptive=True)
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    try:
        nf.connect_to_array(
            _make_array_data(array_info, duration=20.0), array_info, n_repeat=np.inf
        )
        nf.record_baseline(baseline_duration=1.0, winsize=0.5)
        failing = _failing_after(3, RuntimeError("second modality died"), BandRatio)
        with pytest.raises(RuntimeError, match="second modality died"):
            nf.record_main(
                duration=5.0,
                modality=["sensor_power", failing],
                protocol={"sensor_power": protocol},
                **_HEADLESS,
            )
        assert {m: len(v) for m, v in nf.nf_data.items()} == {"sensor_power": 3, "failing": 3}
        assert protocol._n_evaluated == 3 and len(protocol._values_history) == 3
        assert len(nf.window_onsets) == len(nf.window_durations) == 3
        assert nf.n_total_windows == 3
        assert len(nf._raw_chunks) == 3  # the raw FIF ends on the same window
        (saved,) = tmp_path.rglob("*_beh.json")
        meta = json.loads(saved.read_text())["meta"]
        assert meta["n_windows"] == {"sensor_power": 3, "failing": 3}
    finally:
        nf.save()


def test_a_failing_save_does_not_hide_the_acquisition_error(tmp_path, array_info, monkeypatch):
    """The acquisition error is raised, keeping its own cause; the save error
    is attached to it as a note."""
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    try:
        nf.connect_to_array(
            _make_array_data(array_info, duration=20.0), array_info, n_repeat=np.inf
        )
        nf.record_baseline(baseline_duration=1.0, winsize=0.5)
        died = RuntimeError("stream died")
        died.__context__ = ValueError("root cause")

        def broken_save(*args, **kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(nf, "save", broken_save)
        with pytest.raises(RuntimeError, match="stream died") as info:
            nf.record_main(duration=5.0, modality=_failing_after(1, died), **_HEADLESS)
        # Neither error is lost, and the save error does not replace the cause.
        assert repr(info.value.__context__) == "ValueError('root cause')"
        assert any("disk full" in note for note in info.value.__notes__)
    finally:
        monkeypatch.undo()  # before saving, or a failure above is hidden by this one
        nf.save()


@pytest.mark.real_time
def test_record_main_raises_when_the_acquisition_thread_hangs(tmp_path, array_info, monkeypatch):
    """A modality that never returns used to hang record_main for good: the
    headless join had no timeout, and the executor shutdown then waited on the
    stuck task. Now the run is saved up to its last whole window, and what was
    saved does not change when the thread wakes up later."""
    import threading

    from mne_rt import rt_stream

    monkeypatch.setattr(rt_stream, "_ACQ_STOP_TIMEOUT", 1.0)
    release = threading.Event()
    calls = {"n": 0}

    class HangsAfterTwo(SensorPower):
        name = "hangs"

        def __call__(self, window):
            calls["n"] += 1
            if calls["n"] > 2:
                release.wait(30)
            return 1.0

    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    try:
        nf.connect_to_array(
            _make_array_data(array_info, duration=20.0), array_info, n_repeat=np.inf
        )
        nf.record_baseline(baseline_duration=1.0, winsize=0.5)
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="did not stop"):
            nf.record_main(duration=2.0, modality=HangsAfterTwo(), **_HEADLESS)
        assert time.monotonic() - t0 < 15
        assert len(nf.nf_data["hangs"]) == 2
        assert len(nf.window_onsets) == len(nf._raw_chunks) == nf.n_total_windows == 2
        # The thread wakes up and finishes its window: nothing saved changes.
        release.set()
        time.sleep(1.0)
        assert len(nf.nf_data["hangs"]) == 2
        assert len(nf.window_onsets) == len(nf._raw_chunks) == 2
    finally:
        release.set()
        nf.save()


@pytest.mark.real_time
def test_ctrl_c_during_a_headless_run_stops_saves_and_reraises(tmp_path, array_info, monkeypatch):
    """Ctrl-C used to leave record_main with the thread still reading the
    stream and nothing saved."""
    import threading

    real_join = threading.Thread.join
    pressed = []

    def interrupted_join(self, timeout=None):
        # The first wait on the acquisition thread only: the one that ends the run.
        if self.name == "mne-rt-acquisition" and not pressed:
            pressed.append(True)
            time.sleep(1.0)  # a few windows in
            raise KeyboardInterrupt
        return real_join(self, timeout)

    monkeypatch.setattr(threading.Thread, "join", interrupted_join)
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    try:
        nf.connect_to_array(
            _make_array_data(array_info, duration=20.0), array_info, n_repeat=np.inf
        )
        nf.record_baseline(baseline_duration=1.0, winsize=0.5)
        with pytest.raises(KeyboardInterrupt):
            nf.record_main(duration=30.0, modality="sensor_power", **_HEADLESS)
        n = len(nf.nf_data["sensor_power"])
        assert 0 < n == len(nf.window_onsets)
        assert list(tmp_path.rglob("*_beh.json"))
        time.sleep(1.0)  # the thread was stopped, so nothing is added later
        assert len(nf.nf_data["sensor_power"]) == n
    finally:
        monkeypatch.undo()
        nf.save()


def test_microstates_record_main_save_and_report(tmp_path, array_info):
    """The template array travels through modality_params; a session using it
    must record, save and report without trying to serialise it."""
    rng = np.random.default_rng(0)
    sfreq = array_info["sfreq"]
    n = int(20.0 * sfreq)
    maps = rng.standard_normal((3, len(array_info["ch_names"])))
    states = np.repeat(rng.integers(3, size=n // 25 + 1), 25)[:n]  # ~100 ms segments
    data = maps[states].T * np.sin(2 * np.pi * 10 * np.arange(n) / sfreq) * 1e-5
    data += rng.standard_normal(data.shape) * 1e-7

    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        nf.record_baseline(baseline_duration=1.0, winsize=0.5)
        nf.record_main(
            duration=2.0,
            modality="microstates",
            modality_params={
                "microstates": {
                    "templates": maps,
                    "template_ch_names": array_info["ch_names"],
                    "target_state": 1,
                }
            },
            viewers=[],
        )
        values = np.asarray(nf.nf_data["microstates"])
        assert values.size > 0 and np.all((values >= 0) & (values <= 1))
    finally:
        saved = nf.save()
    assert Path(saved["nf_data"]).is_file()
    assert Path(nf.create_report(open_browser=False)).is_file()


@pytest.mark.real_time
def test_microstates_with_individual_maps_fitted_on_the_baseline(tmp_path, array_info):
    """#44's second approach, with no extra machinery: fit pycrostates on the
    session's own baseline, choose the state to train, pass the fitted model."""
    pytest.importorskip("pycrostates")
    from pycrostates.cluster import ModKMeans

    rng = np.random.default_rng(1)
    sfreq = array_info["sfreq"]
    n = int(30.0 * sfreq)
    maps = rng.standard_normal((3, len(array_info["ch_names"])))
    # state 1 — the one trained — dominates, so training the wrong map would
    # read ~0.2 instead of ~0.6
    states = np.repeat(rng.choice(3, size=n // 25 + 1, p=[0.2, 0.6, 0.2]), 25)[:n]
    data = maps[states].T * np.sin(2 * np.pi * 10 * np.arange(n) / sfreq) * 1e-5
    data += rng.standard_normal(data.shape) * 1e-7

    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        nf.record_baseline(baseline_duration=4.0, winsize=0.5)

        model = ModKMeans(n_clusters=3, n_init=10, random_state=0)
        # the documented recipe: prepare the baseline as each window is prepared
        baseline = (
            nf.raw_baseline.copy()
            .filter(2, 20, verbose=False)
            .set_eeg_reference("average", verbose=False)
        )
        model.fit(baseline, verbose=False)
        # The manual step: pick the fitted map to train — here, the one matching
        # true map 1 — and name it, as one would after model.plot().
        corr = [abs(np.corrcoef(c, maps[1])[0, 1]) for c in model.cluster_centers_]
        names = ["other_a", "other_b"]
        names.insert(int(np.argmax(corr)), "target")
        model.rename_clusters(new_names=names)

        nf.record_main(
            duration=3.0,
            modality="microstates",
            modality_params={"microstates": {"templates": model, "target_state": "target"}},
            viewers=[],
        )
        values = np.asarray(nf.nf_data["microstates"])
        assert values.size > 0
        # State 1's share (~0.6), not another map's (~0.2): the bound sits between
        # them, as one macOS run averaged 0.449 over its few windows.
        assert 0.35 < values.mean() < 0.8
    finally:
        nf.save()


# Real time: GEDAI's per-window compute, 10x longer in session time, outran the
# hop on CI runners and tripped its missing-samples check.
@pytest.mark.real_time
# A stall longer than a window (load on a CI runner) once left a gap of samples
# that causal GEDAI never saw, and it stopped the session.
@pytest.mark.parametrize("stall", [0.0, 0.8])
def test_causal_gedai_record_main_uses_sensai_and_delayed_windows(tmp_path, array_info, stall):
    pytest.importorskip("gedai")
    import time
    from unittest.mock import patch

    from mne_rt.preprocessing.adaptive_gedai import AdaptiveMultibandGEDAIDenoiser

    nf = _make_rt_stream(
        tmp_path,
        montage="easycap-M1",
        artifact_correction="gedai",
        bandpass_freq=(1.0, 40.0),
        notch_freq=50.0,
    )
    data = _make_array_data(array_info, duration=20.0)
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        nf.record_baseline(baseline_duration=1.0, winsize=0.5)
        nf.gedai = AdaptiveMultibandGEDAIDenoiser(
            data.shape[0],
            array_info["sfreq"],
            broadband_pass=False,
            prefilter_mode="none",
            wavelet_low_cutoff=1,
        ).fit(data[:, :1024], leadfield=np.eye(data.shape[0]))
        nf.blink_template = np.arange(data.shape[0], dtype=float)
        original, calls = nf.gedai.update_and_denoise, [0]

        def _maybe_stall(chunk):
            calls[0] += 1
            if calls[0] == 30:
                time.sleep(stall)
            return original(chunk)

        with patch.object(nf.gedai, "update_and_denoise", wraps=_maybe_stall) as update:
            nf.record_main(
                duration=3.0,
                winsize=0.5,
                modality="sensor_power",
                viewers=[],
            )
        assert len(nf.nf_data["sensor_power"]) > 0
        assert update.call_count > len(nf.nf_data["sensor_power"])
        assert all(len(call.args) == 1 and not call.kwargs for call in update.call_args_list)
        assert max(call.args[0].shape[1] for call in update.call_args_list) <= round(
            0.05 * array_info["sfreq"]
        )
        assert len(nf.window_onsets) == len(nf.nf_data["sensor_power"])
        assert np.all(np.diff(nf.window_onsets) > 0)
    finally:
        nf.save()


def _make_fitted_decoder(info, n_epochs=20):
    from mne_rt import RTDecode

    rng = np.random.default_rng(0)
    n_ch = len(info["ch_names"])
    X = rng.standard_normal((n_epochs, n_ch, int(info["sfreq"])))
    y = np.array([0, 1] * (n_epochs // 2))
    return RTDecode(info=info, n_components=2).fit(X, y, verbose=False)


@pytest.mark.parametrize(
    "fitted, exc, match", [(None, TypeError, "RTDecode"), (False, RuntimeError, "fit")]
)
def test_set_decoder_takes_a_fitted_rtdecode_only(tmp_path, array_info, fitted, exc, match):
    from mne_rt import RTDecode

    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    with pytest.raises(exc, match=match):
        nf.set_decoder(object() if fitted is None else RTDecode(info=array_info))


def test_decode_modality_without_decoder_raises(tmp_path, array_info):
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info)
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        with pytest.raises(RuntimeError, match="set_decoder"):
            nf.record_main(duration=1.0, modality="decode", viewers=["raw"])
    finally:
        nf.save()


def test_connect_to_array_decode_modality_end_to_end(tmp_path, array_info):
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info, duration=20.0)
    decoder = _make_fitted_decoder(array_info)
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        nf.set_decoder(decoder)
        nf.record_main(duration=2.0, modality="decode", viewers=["raw"])
        assert len(nf.nf_data["decode"]) > 0
        assert all(0.0 <= v <= 1.0 for v in nf.nf_data["decode"])
    finally:
        nf.save()


def _run_with_combiner(tmp_path, array_info, combiner, duration=2.0, **kwargs):
    """Run a short two-modality session and return the session object."""
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info, duration=20.0)
    nf.connect_to_array(data, array_info, n_repeat=np.inf)
    try:
        nf.record_main(
            duration=duration,
            winsize=1.0,
            modality=["sensor_power", "hjorth"],
            combiner=combiner,
            normalize={"warmup": 2},
            **{"viewers": [], **kwargs},
        )
    finally:
        nf.save()
    return nf


def test_nfplot_gets_each_modality_s_part_of_the_combined_value(tmp_path, array_info, monkeypatch):
    from mne_rt import _acquisition
    from mne_rt.combiners import WeightedSumCombiner

    combiner = WeightedSumCombiner(weights={"sensor_power": 1.0, "hjorth": 3.0})
    # Each warm window's parts, as computed: what the display draws depends
    # on how many frames its pump gets in, which a slow machine makes few.
    computed = []
    real_parts = _acquisition._combiner_parts

    def _parts(comb, values, mods):
        parts = real_parts(comb, values, mods)
        computed.append((comb.combine(values), parts))
        return parts

    monkeypatch.setattr(_acquisition, "_combiner_parts", _parts)
    pushed = []
    real_push = viz.NFPlot.push

    def _push(self, vals, *a, parts=None, **k):
        pushed.append((list(vals), parts))
        real_push(self, vals, *a, parts=parts, **k)

    monkeypatch.setattr(viz.NFPlot, "push", _push)
    # Long enough for windows past the z-score warm-up on a slow runner, where
    # two seconds sometimes gave none.
    _run_with_combiner(tmp_path, array_info, combiner, duration=5.0, viewers=["nf"])

    assert computed  # once warmed up, every window
    for mixed, parts in computed:
        assert parts is not None and sum(parts) == pytest.approx(mixed)
    # On the display: the parts beside the three traces, not as traces, and
    # ramped with the values, so still adding up to the combined one.
    assert all(len(v) == 3 for v, _ in pushed)
    for vals, parts in pushed:
        if parts is not None and np.all(np.isfinite(parts)):
            assert sum(parts) == pytest.approx(vals[2])


def test_osc_and_lsl_get_the_values_alone_with_a_combiner(tmp_path, array_info):
    """The parts ride to NFPlot with the values: added to the list OSC and LSL
    send, their length check failed, and the feedback stopped for the session."""
    from mne_rt.combiners import WeightedSumCombiner

    class _Sender:
        def __init__(self):
            self.sends = []

        def send_all(self, names, values):
            assert len(names) == len(values)
            self.sends.append(list(values))

        push = send_all

    osc, lsl = _Sender(), _Sender()
    _run_with_combiner(
        tmp_path,
        array_info,
        WeightedSumCombiner(weights={"sensor_power": 1.0, "hjorth": 1.0}),
        viewers=["nf"],
        outputs=[osc, lsl],
    )
    assert osc.sends and lsl.sends
    assert all(len(v) == 3 for v in osc.sends + lsl.sends)  # two modalities and the combined


def test_combiner_adds_a_combined_trace(tmp_path, array_info):
    """A combined trace beside the per-modality ones: the combiner's output
    once z-scoring is warmed up, held at zero before, and saved.

    Held at zero, against a scale discontinuity at the end of warmup:
    _apply_zscore passes values through in their native units until each
    modality has `normalize`'s warmup windows behind it. Combining then would mix
    V²/Hz with a dimensionless index, and the combined trace would jump by
    orders of magnitude the moment normalisation engaged — fitting any attached
    protocol's baseline on meaningless numbers.
    """
    import json

    from mne_rt import WeightedSumCombiner

    combiner = WeightedSumCombiner(weights={"sensor_power": 0.6, "hjorth": 0.4})
    nf = _run_with_combiner(tmp_path, array_info, combiner)

    assert "combined" in nf.nf_data
    assert len(nf.nf_data["combined"]) > 0
    # the per-modality traces are kept, not replaced
    assert len(nf.nf_data["sensor_power"]) == len(nf.nf_data["combined"])
    assert len(nf.nf_data["hjorth"]) == len(nf.nf_data["combined"])

    warm = 2 - 1  # a warmup of 2 in the helper; normalised from that index on
    power = np.asarray(nf.nf_data["sensor_power"])[warm:]
    hjorth = np.asarray(nf.nf_data["hjorth"])[warm:]
    combined = np.asarray(nf.nf_data["combined"])[warm:]
    np.testing.assert_allclose(combined, 0.6 * power + 0.4 * hjorth, rtol=1e-9)
    assert nf.nf_data["combined"][0] == 0.0
    assert any(v != 0.0 for v in nf.nf_data["combined"][1:])

    payload = json.loads(nf.save()["nf_data"].read_text())
    assert "combined" in payload["data"]


def test_geometric_mean_with_zscoring_warns(tmp_path, array_info):
    """z-scores go negative; GeometricMeanCombiner logs them and collapses."""
    from mne_rt import GeometricMeanCombiner

    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info, duration=10.0)
    nf.connect_to_array(data, array_info, n_repeat=np.inf)
    try:
        with pytest.warns(RuntimeWarning, match="positive inputs"):
            nf.record_main(
                duration=1.0,
                winsize=1.0,
                modality=["sensor_power", "hjorth"],
                combiner=GeometricMeanCombiner(features=["sensor_power", "hjorth"]),
                viewers=[],
                normalize={"warmup": 2},
            )
    finally:
        nf.save()


def test_zscored_norm_combiner_does_not_warn(tmp_path, array_info, recwarn):
    """It normalises internally, skips warmup zeros, and evaluates post-warmup 0.0."""
    from mne_rt import ZScoredNormCombiner

    class _ZeroAfterWarmup(ZScoredNormCombiner):
        def combine(self, values):
            super().combine(values)
            return 0.0

    data = _make_array_data(array_info, duration=10.0)
    for comb_cls, warmup in ((ZScoredNormCombiner, 3), (_ZeroAfterWarmup, 2)):
        nf = _make_rt_stream(tmp_path / f"w{warmup}", montage="easycap-M1")
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        proto = _CountingProtocol()
        try:
            nf.record_main(
                duration=5.0,
                winsize=0.5,
                modality=["sensor_power", "hjorth"],
                combiner=comb_cls(features=["sensor_power", "hjorth"], warmup=warmup),
                protocol={"combined": proto},
                viewers=[],
            )
        finally:
            nf.save()
        skip = warmup - 1
        assert nf.rewarded_data["combined"][:skip] == [False] * skip
        assert proto.values == nf.nf_data["combined"][skip:]
        assert len(proto.values) >= 1
    assert not [w for w in recwarn if "normalize=True" in str(w.message)]


def test_a_failing_combiner_does_not_hang_the_session(tmp_path, array_info):
    """combine() is user code; raising must not skip the loop's shutdown."""

    class _Exploding:
        features = ["sensor_power"]

        def combine(self, values):
            raise RuntimeError("boom")

    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info, duration=10.0)
    nf.connect_to_array(data, array_info, n_repeat=np.inf)
    proto = _CountingProtocol()
    try:
        nf.record_main(
            duration=1.0,
            winsize=1.0,
            modality=["sensor_power"],
            combiner=_Exploding(),
            protocol={"combined": proto},
            viewers=[],
        )
    finally:
        nf.save()
    # the session completed, and the failed windows fell back to 0.0
    assert nf.nf_data["combined"]
    assert len(nf.nf_data["combined"]) == len(nf.nf_data["sensor_power"])
    assert all(v == 0.0 for v in nf.nf_data["combined"])
    assert proto.values == []
    assert nf.rewarded_data["combined"] == [False] * len(nf.nf_data["combined"])


def _ws(*names):
    from mne_rt import WeightedSumCombiner

    return WeightedSumCombiner(weights=dict.fromkeys(names, 1.0))


@pytest.mark.parametrize(
    "kwargs, exc, match",
    [
        # The combined trace shares namespaces with scales, labels and saved columns.
        *[
            pytest.param(
                {"combiner": _ws("sensor_power"), "combined_name": name},
                ValueError,
                "already in use",
                id=f"reserved_{name}",
            )
            for name in ("snr_db", "entropy", "reward_x", "rewarded_x", "threshold_x")
        ],
        pytest.param(
            {"combiner": _ws("sensor_power"), "combined_name": "sensor_power"},
            ValueError,
            "collides",
            id="combined_name_collision",
        ),
        pytest.param({"combiner": object()}, TypeError, "combine", id="no_combine_method"),
        pytest.param(
            {"combiner": _ws("sensor_power", "laterality")},
            ValueError,
            "laterality",
            id="combiner_needs_an_inactive_modality",
        ),
        pytest.param(
            {"modality": ["sensor_power@a", "sensor_power@a"]},
            ValueError,
            "listed more than once",
            id="duplicate_instance",
        ),
        # Each malformed form is in test_naming.py; one shows record_main parses.
        pytest.param(
            {"modality": ["sensor_power@bad label"]},
            ValueError,
            "may only contain",
            id="malformed_instance",
        ),
        pytest.param(
            {"modality": ["source_connectivity@theta"], "picks": "first_four"},
            ValueError,
            "'picks' must be None",
            id="picks_for_an_instanced_source_modality",
        ),
    ],
)
def test_record_main_refuses_before_it_starts(tmp_path, array_info, kwargs, exc, match):
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info, duration=5.0), array_info, n_repeat=np.inf)
    if kwargs.get("picks") == "first_four":
        kwargs = {**kwargs, "picks": array_info["ch_names"][:4]}
    with pytest.raises(exc, match=match):
        nf.record_main(**{"duration": 1.0, "modality": ["sensor_power"], "viewers": [], **kwargs})


def test_combined_trace_can_drive_a_protocol(tmp_path, array_info):
    from mne_rt import WeightedSumCombiner, ZScoreProtocol

    combiner = WeightedSumCombiner(weights={"sensor_power": 1.0, "hjorth": 1.0})
    nf = _run_with_combiner(
        tmp_path,
        array_info,
        combiner,
        protocol={"combined": ZScoreProtocol(warmup_windows=1)},
    )
    assert "combined" in nf.reward_data
    assert len(nf.reward_data["combined"]) == len(nf.nf_data["combined"])


def test_combiner_without_zscore_warns_about_scale(tmp_path, array_info):
    """Mixing raw features of different magnitudes needs normalisation."""
    from mne_rt import WeightedSumCombiner

    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info, duration=10.0)
    nf.connect_to_array(data, array_info, n_repeat=np.inf)
    try:
        with pytest.warns(RuntimeWarning, match="normalize=True"):
            nf.record_main(
                duration=1.0,
                winsize=1.0,
                modality=["sensor_power", "hjorth"],
                combiner=WeightedSumCombiner(weights={"sensor_power": 1.0, "hjorth": 1.0}),
                viewers=[],
            )
    finally:
        nf.save()


def _run_instanced(tmp_path, array_info, modality, **kwargs):
    """Run a short session and return the session object."""
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info, duration=20.0)
    nf.connect_to_array(data, array_info, n_repeat=np.inf)
    try:
        nf.record_main(
            duration=2.0,
            winsize=1.0,
            modality=modality,
            **{"viewers": [], **kwargs},
        )
    finally:
        nf.save()
    return nf


def test_two_instances_of_one_modality_are_independent(tmp_path, array_info):
    """The load-bearing test: two bands of one measure, two distinct traces.

    If ``precomps`` or ``mod_params_dict`` collapsed on the shared base name,
    both instances would compute the same band and the traces would be equal.
    And one protocol object per instance, each evaluated exactly once a
    window: a shared object would be fired twice per window with two different
    values, silently corrupting any protocol that accumulates state.
    """
    p_alpha, p_theta = _CountingProtocol(), _CountingProtocol()
    nf = _run_instanced(
        tmp_path,
        array_info,
        ["sensor_power@alpha", "sensor_power@theta"],
        modality_params={
            "sensor_power@alpha": {"frange": [8, 13]},
            "sensor_power@theta": {"frange": [4, 8]},
        },
        protocol={"sensor_power@alpha": p_alpha, "sensor_power@theta": p_theta},
    )

    assert set(nf.nf_data) == {"sensor_power@alpha", "sensor_power@theta"}
    alpha = nf.nf_data["sensor_power@alpha"]
    theta = nf.nf_data["sensor_power@theta"]
    assert len(alpha) == len(theta) > 0
    assert alpha != theta

    assert nf.mod_params_dict["sensor_power@alpha"]["frange"] == [8, 13]
    assert nf.mod_params_dict["sensor_power@theta"]["frange"] == [4, 8]

    n_windows = len(alpha)
    assert len(p_alpha.values) == len(p_theta.values) == n_windows
    assert p_alpha.values != p_theta.values
    assert len(nf.reward_data["sensor_power@alpha"]) == n_windows


def test_base_params_are_shared_across_instances(tmp_path, array_info):
    nf = _run_instanced(
        tmp_path,
        array_info,
        ["sensor_power@alpha", "sensor_power@theta"],
        modality_params={
            "sensor_power": {"method": "multitaper"},
            "sensor_power@alpha": {"frange": [8, 13]},
            "sensor_power@theta": {"frange": [4, 8]},
        },
    )
    for name in ("sensor_power@alpha", "sensor_power@theta"):
        assert nf.mod_params_dict[name]["method"] == "multitaper"


def test_plain_and_instanced_names_coexist(tmp_path, array_info):
    nf = _run_instanced(tmp_path, array_info, ["sensor_power", "sensor_power@theta"])
    assert set(nf.nf_data) == {"sensor_power", "sensor_power@theta"}


def test_picks_allowed_when_only_the_label_says_source(tmp_path, array_info):
    """The sensor/source test must read the base, not the whole name."""
    nf = _run_instanced(
        tmp_path,
        array_info,
        ["sensor_power@source"],
        picks=array_info["ch_names"][:4],
    )
    assert "sensor_power@source" in nf.nf_data


def test_protocol_validation_happens_before_resources_are_created(tmp_path, array_info):
    """record_main has no teardown path, so it must reject before it allocates.

    Raising after the thread pool and the Qt windows exist would leave both
    orphaned.
    """
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info)
    nf.connect_to_array(data, array_info, n_repeat=np.inf)
    with pytest.raises(ValueError, match="active instance"):
        nf.record_main(
            duration=1.0,
            modality=["sensor_power@alpha", "sensor_power@theta"],
            protocol={"sensor_power": _CountingProtocol()},
            viewers=[],
        )
    assert getattr(nf, "executor", None) is None


@pytest.mark.parametrize("wrapped", [False, True])
def test_a_two_value_protocol_is_refused_before_the_session(tmp_path, array_info, wrapped):
    """Regression: MultiBandProtocol was accepted, then the session crashed on
    its first window, as record_main gives a protocol one value."""
    from mne_rt.protocols import MultiBandProtocol, ShamProtocol, ThresholdProtocol

    proto = MultiBandProtocol(ThresholdProtocol(threshold=0.0), ThresholdProtocol(threshold=0.0))
    if wrapped:
        proto = ShamProtocol(proto)
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info), array_info, n_repeat=np.inf)
    with pytest.raises(ValueError, match="two values"):
        nf.record_main(
            duration=1.0,
            modality="sensor_power",
            protocol=proto,
            viewers=[],
        )
    assert getattr(nf, "executor", None) is None


def test_protocol_keyed_by_unknown_modality_rejected(tmp_path, array_info):
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info)
    nf.connect_to_array(data, array_info, n_repeat=np.inf)
    with pytest.raises(ValueError, match="does not name an active modality"):
        nf.record_main(
            duration=1.0,
            modality=["sensor_power@alpha"],
            protocol={"hjorth": _CountingProtocol()},
            viewers=[],
        )


def test_combiner_over_two_instances(tmp_path, array_info):
    from mne_rt import WeightedSumCombiner

    combiner = WeightedSumCombiner(weights={"sensor_power@alpha": 0.5, "sensor_power@theta": 0.5})
    nf = _run_instanced(
        tmp_path,
        array_info,
        ["sensor_power@alpha", "sensor_power@theta"],
        modality_params={
            "sensor_power@alpha": {"frange": [8, 13]},
            "sensor_power@theta": {"frange": [4, 8]},
        },
        combiner=combiner,
        normalize={"warmup": 2},
    )
    assert "combined" in nf.nf_data
    assert len(nf.nf_data["combined"]) == len(nf.nf_data["sensor_power@alpha"])


def test_combiner_naming_an_instanced_base_suggests_the_instances(tmp_path, array_info):
    from mne_rt import WeightedSumCombiner

    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info)
    nf.connect_to_array(data, array_info, n_repeat=np.inf)
    with pytest.raises(ValueError, match="Did you mean"):
        nf.record_main(
            duration=1.0,
            modality=["sensor_power@alpha", "sensor_power@theta"],
            combiner=WeightedSumCombiner(weights={"sensor_power": 1.0}),
            viewers=[],
        )


def test_instanced_names_round_trip_through_save(tmp_path, array_info):
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info, duration=20.0)
    nf.connect_to_array(data, array_info, n_repeat=np.inf)
    try:
        nf.record_main(
            duration=2.0,
            winsize=1.0,
            modality=["sensor_power@alpha", "sensor_power@theta"],
            protocol={"sensor_power@alpha": _CountingProtocol(threshold=-1e30)},
            viewers=[],
        )
    finally:
        nf.save(bids_tsv=True)

    beh = next(pathlib.Path(nf.subject_dir).rglob("*_beh.json"))
    payload = json.loads(beh.read_text())
    assert set(payload["meta"]["modalities"]) == {"sensor_power@alpha", "sensor_power@theta"}
    assert payload["meta"]["modality_bases"] == {
        "sensor_power@alpha": "sensor_power",
        "sensor_power@theta": "sensor_power",
    }
    assert "sensor_power@alpha" in payload["data"]
    assert "reward_sensor_power@alpha" in payload["data"]

    tsv = next(pathlib.Path(nf.subject_dir).rglob("*_beh.tsv"))
    header = tsv.read_text().splitlines()[0].split("\t")
    assert "sensor_power@alpha" in header and "sensor_power@theta" in header


def test_osc_addresses_are_sanitised_and_distinct(tmp_path, array_info):
    """'@' must not reach an OSC address, and the two must stay distinct; any
    other FeedbackSender gets the names as they are, in the same session."""
    from mne_rt import FeedbackSender

    class _FakeOSC:  # 1.3's OSCSender shape, an object with send_all
        def __init__(self):
            self.sent = []

        def send_all(self, modalities, values):
            self.sent.append(list(modalities))
            modalities.append("ts")  # a list, as 1.3 passed, and its own

    class _Own(FeedbackSender):
        def __init__(self):
            self.sent = []

        def send_all(self, modalities, values):
            self.sent.append(list(modalities))
            modalities.append("ts")  # the loop's own names are not changed by it

    sender, own = _FakeOSC(), _Own()
    nf = _run_instanced(
        tmp_path,
        array_info,
        ["sensor_power@alpha", "sensor_power@theta"],
        outputs=[sender, own],
    )
    assert sender.sent and len(own.sent) == len(sender.sent)
    for names in sender.sent:
        assert names == ["sensor_power_alpha", "sensor_power_theta"]
        assert not any("@" in n for n in names)
    assert all(names == ["sensor_power@alpha", "sensor_power@theta"] for names in own.sent)
    assert nf.feedback_outputs == ["osc", "custom"]


def test_per_instance_delays_are_recorded(tmp_path, array_info):
    nf = _run_instanced(
        tmp_path,
        array_info,
        ["sensor_power@alpha", "sensor_power@theta"],
        estimate_delays=True,
    )
    assert set(nf.method_delays) == {"sensor_power@alpha", "sensor_power@theta"}
    assert all(v for v in nf.method_delays.values())
    read = np.asarray(nf.latencies["sample_to_read"])
    out = np.asarray(nf.latencies["sample_to_output"])
    assert read.size and read.size == out.size  # every window was sent
    # An array's samples are stamped on its nominal grid, which can run ahead of
    # the clock under load: ages can be slightly negative here, not on a device.
    assert np.all(np.isfinite(read)) and np.all(out >= read)


def _zscored_session(tmp_path, array_info, **kwargs):
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info, duration=40.0)
    nf.connect_to_array(data, array_info, n_repeat=np.inf)
    try:
        nf.record_main(
            duration=12.0,
            winsize=1.0,
            modality="sensor_power",
            **{"viewers": [], "normalize": True, **kwargs},
        )
    finally:
        nf.save()
    return nf


def test_zscored_trace_is_on_the_order_of_one(tmp_path, array_info):
    """Band power is ~1e-13, so an absolute std floor swamped it entirely.

    Before this was fixed the "z-scores" came out ~1e-8. The loose bound is
    deliberate — the point is the order of magnitude, not the exact spread.
    """
    nf = _zscored_session(tmp_path, array_info, normalize={"warmup": 4})
    z = np.asarray(nf.nf_data["sensor_power"][4:])
    assert len(z) > 2
    assert np.max(np.abs(z)) > 0.1  # would be ~1e-8 under the old floor
    assert np.max(np.abs(z)) < 100.0


def test_zscore_state_is_kept_after_the_warmup_buffer_is_dropped(tmp_path, array_info):
    """The combiner warm-gate reads a counter, not the (now freed) buffer."""
    from mne_rt import WeightedSumCombiner

    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info, duration=40.0)
    nf.connect_to_array(data, array_info, n_repeat=np.inf)
    try:
        nf.record_main(
            duration=12.0,
            winsize=1.0,
            modality=["sensor_power", "hjorth"],
            combiner=WeightedSumCombiner(weights={"sensor_power": 0.5, "hjorth": 0.5}),
            viewers=[],
            normalize={"warmup": 3},
        )
    finally:
        nf.save()
    combined = nf.nf_data["combined"]
    # Held at 0.0 until every feature is normalised, then live.
    assert combined[0] == 0.0
    assert any(v != 0.0 for v in combined[3:])


def test_adaptive_zscore_tracks_variance_not_absolute_deviation(tmp_path, array_info):
    """With normalize's alpha > 0 the running spread must stay a variance.

    Exponentially averaging ``abs(delta)`` instead gives the mean absolute
    deviation (~0.798 sigma for Gaussian input), inflating z by ~25%.
    """
    nf = _zscored_session(tmp_path, array_info, normalize={"warmup": 4, "alpha": 0.05})
    z = np.asarray(nf.nf_data["sensor_power"][4:])
    assert np.all(np.isfinite(z))
    assert np.max(np.abs(z)) > 0.1


def _first_z(warmup, alpha):
    """The z-score of a warm-up's last value, as the session's statistics give it."""
    from mne_rt._stats import discounted_welford_seed, discounted_welford_std, zscore

    weight, mean, m2, ssq = discounted_welford_seed(warmup, alpha)
    return zscore(warmup[-1], mean, discounted_welford_std(m2, weight, ssq))


def _given(name, values):
    """A modality named ``name`` whose windows' values are ``values``, in turn."""

    class Given(SensorPower):
        def prepare(self, ctx):  # these 32-sample windows hold no 8-13 Hz bin
            pass

        def __call__(self, window):
            return next(values)

    Given.name = name
    return Given()


@pytest.mark.parametrize(
    "options, check",
    [
        pytest.param(
            {"signal_smoothing": 0.5},
            # The EMA goes on from the last value it had, 1.5.
            lambda nf, _: np.testing.assert_allclose(nf.nf_data["a"][3:5], [2.75, 3.375]),
            id="smoothing",
        ),
        pytest.param(
            {"normalize": {"warmup": 3, "alpha": 0.5}, "signal_smoothing": 1.0},
            # The warm-up counts values: the NaN is not one of its three, so the
            # third value is the first z-scored, against the statistics of 1, 2, 4.
            lambda nf, _: np.testing.assert_allclose(
                nf.nf_data["a"][:4], [1.0, 2.0, np.nan, _first_z([1.0, 2.0, 4.0], 0.5)]
            ),
            id="z-score",
        ),
        pytest.param(
            {"protocol": "adaptive"},
            # Not judged, as a warm-up window is not: the protocol saw only values.
            lambda nf, protocol: (
                (
                    protocol._n_evaluated == int(np.isfinite(nf.nf_data["a"]).sum())
                    and nf.rewarded_data["a"][2] == 0
                )
                or pytest.fail("the protocol judged the window with no value")
            ),
            id="protocol",
        ),
        pytest.param(
            {"combiner": "zscored"},
            # No combined value, and the combiner's warm-up buffer left without it.
            lambda nf, _: (
                np.isnan(nf.nf_data["combined"][2])
                and np.isfinite(nf.nf_data["combined"][-1])
                or pytest.fail("the combined value stayed NaN")
            ),
            id="combiner",
        ),
    ],
)
def test_a_window_with_no_value_leaves_the_session_s_state(tmp_path, options, check):
    """A NaN value used to enter the EMA, the z-score, the protocol and the
    combiner, after which every value was NaN for the rest of the run."""
    from itertools import chain, cycle

    import mne

    from mne_rt.combiners import ZScoredNormCombiner
    from mne_rt.protocols import ThresholdProtocol

    options = dict(options)
    protocol = None
    if options.get("protocol") == "adaptive":
        protocol = ThresholdProtocol(threshold=0.0, adaptive=True)
        options["protocol"] = {"a": protocol}
    if options.get("combiner") == "zscored":
        options["combiner"] = ZScoredNormCombiner(["a", "b"], warmup=2)
    nf = _make_rt_stream(tmp_path, montage=None)
    nf.connect_to_array(
        np.zeros((1, 1024)), mne.create_info(["C3"], 256, "eeg"), n_repeat=np.inf, verbose=False
    )
    a = _given("a", chain([1.0, 2.0, float("nan"), 4.0, 4.0], cycle([3.0, 1.0])))
    b = _given("b", cycle([1.0, 2.0, 4.0]))
    try:
        nf.record_main(duration=4.0, winsize=0.125, modality=[a, b], viewers=[], **options)
    finally:
        nf._disconnect()
    values = np.asarray(nf.nf_data["a"])
    assert np.isnan(values[2])
    assert np.isfinite(values[3:]).all(), values
    check(nf, protocol)


def test_adaptive_zscore_variance_estimates_input_variance(tmp_path):
    """#181's four paths: warmup [1, 2, 3], then 1 or 3 twice, at alpha=0.5.

    Window 5 is scored with variance 8/9 on every path (W = 2.5, S = 1.75,
    M2 = 1.6), not 0.625 or 1.625 as an EMA of squared deviations gave.
    """
    import mne

    from mne_rt._stats import zscore

    class Given(SensorPower):
        name = "given"

        def prepare(self, ctx):  # these 32-sample windows hold no 8-13 Hz bin
            pass

        def __call__(self, window):
            return next(values, 0.0)

    for x, y in product([1.0, 3.0], repeat=2):
        nf = _make_rt_stream(tmp_path, montage=None)
        nf.connect_to_array(
            np.zeros((1, 1024)), mne.create_info(["C3"], 256, "eeg"), n_repeat=np.inf, verbose=False
        )
        values = iter([1.0, 2.0, 3.0, x, y])
        with patch("mne_rt.rt_stream.zscore", wraps=zscore) as spy:
            nf.record_main(
                duration=4.0,
                winsize=0.125,
                modality=Given(),
                normalize={"warmup": 3, "alpha": 0.5},
                viewers=[],
            )
        _, _, std = spy.call_args_list[2].args  # third score, window 5
        assert std**2 == pytest.approx(8 / 9)


class _Scaled(Modality):
    name = "scaled_variance"
    _nf_scale = 7.0

    def __call__(self, window):
        return float(np.var(window))


@pytest.mark.parametrize(
    "kwargs, expected",
    [
        # A z-score is O(1); dividing it by a 1e-12 band-power scale hides it.
        ({"modality": "sensor_power", "normalize": {"warmup": 2}}, {"sensor_power": 1.0}),
        ({"modality": "sensor_power"}, {"sensor_power": 1e-12}),
        # Each modality's own: mobility is in Hz, under the base name too.
        (
            {"modality": "hjorth", "modality_params": {"hjorth": {"measure": "mobility"}}},
            {"hjorth": 13.0},
        ),
        ({"modality": ["hjorth@a", "sensor_power"]}, {"hjorth@a": 2.0, "sensor_power": 1e-12}),
        ({"modality": _Scaled()}, {"scaled_variance": 7.0}),
    ],
)
def test_display_scales_are_each_modality_s_own(tmp_path, array_info, kwargs, expected):
    captured = {}
    real_init = viz.NFPlot.__init__

    def _spy(self, modalities, scales_dict, *a, **kw):
        captured["scales"] = dict(scales_dict)
        return real_init(self, modalities, scales_dict, *a, **kw)

    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    data = _make_array_data(array_info, duration=10.0)
    nf.connect_to_array(data, array_info, n_repeat=np.inf)
    monkey = pytest.MonkeyPatch()
    monkey.setattr(viz.NFPlot, "__init__", _spy)
    try:
        nf.record_main(duration=2.0, winsize=1.0, viewers=["nf"], **kwargs)
    finally:
        monkey.undo()
        nf.save()
    assert captured["scales"] == expected


# Sessions with their windows open. They once had to stay out of viz/tests,
# whose teardown left deletions for a later event loop; it no longer does (see
# viz/tests/_helpers.py's tear_down_widgets).


def _tiled_session(tmp_path, monkeypatch, **kwargs):
    import mne

    from mne_rt import rt_stream

    seen = []
    monkeypatch.setattr(rt_stream, "tile_windows", lambda windows: seen.append(list(windows)))
    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(info, duration=10.0), info, n_repeat=np.inf)
    try:
        nf.record_main(
            duration=1.0,
            winsize=0.5,
            modality="sensor_power",
            **kwargs,
            viewers=["nf", "raw"],
        )
    finally:
        nf.save()
    return seen


def test_record_main_tiles_its_windows_nf_first(tmp_path, monkeypatch):
    (windows,) = _tiled_session(tmp_path, monkeypatch)
    shown = [type(w).__name__ for w in windows if w is not None]  # None: not opened
    assert shown == ["NFPlot", "RawPlot"]


def test_record_main_can_leave_the_windows_where_they_open(tmp_path, monkeypatch):
    assert _tiled_session(tmp_path, monkeypatch, arrange_windows=False) == []


def _track_viewers(monkeypatch):
    """Weak references to every NFPlot and RawPlot a session makes."""
    import weakref

    made = []
    for cls in (viz.NFPlot, viz.RawPlot):

        def _init(self, *a, _real=cls.__init__, **k):
            made.append(weakref.ref(self))
            _real(self, *a, **k)

        monkeypatch.setattr(cls, "__init__", _init)
    return made


def test_a_session_s_windows_are_freed_when_it_returns(tmp_path, monkeypatch):
    # Left to the cyclic collector, they were freed whenever it ran: inside a
    # later session's event loop, or on another thread (segfaults on CI).
    made = _track_viewers(monkeypatch)
    assert _tiled_session(tmp_path, monkeypatch, arrange_windows=False) == []
    assert len(made) == 2 and [ref() for ref in made] == [None, None]


def test_a_session_s_windows_are_freed_when_saving_it_fails(tmp_path, monkeypatch):
    # The exception's traceback holds record_main's frame, and so its windows.
    from mne_rt import RTStream

    made = _track_viewers(monkeypatch)

    def _save(self, *a, **k):
        raise OSError("disk full")

    monkeypatch.setattr(RTStream, "save", _save)
    with pytest.raises(OSError, match="disk full"):
        _tiled_session(tmp_path, monkeypatch, arrange_windows=False)
    assert len(made) == 2 and [ref() for ref in made] == [None, None]


def test_without_qt_a_session_keeps_its_own_error(tmp_path, monkeypatch):
    from mne_rt import rt_stream

    def _no_qt(what):
        raise ImportError("install a Qt binding")

    freed = []
    monkeypatch.setattr(viz, "require_qt", _no_qt)
    monkeypatch.setattr(rt_stream, "_free_closed_windows", lambda: freed.append(True))
    with pytest.raises(ImportError, match="install a Qt binding"):
        _tiled_session(tmp_path, monkeypatch, arrange_windows=False)
    assert freed == []  # no window was opened: nothing to free, and no Qt to import


def _conn_session(tmp_path, monkeypatch, modality):
    import mne

    from mne_rt import rt_stream

    pushes, made = [], []
    real_init, real_push = viz.ConnectivityPlot.__init__, viz.ConnectivityPlot.push

    def _init(self, *a, **k):
        made.append(self)
        real_init(self, *a, **k)

    def _push(self, values):
        pushes.append(values)
        real_push(self, values)

    monkeypatch.setattr(viz.ConnectivityPlot, "__init__", _init)
    monkeypatch.setattr(viz.ConnectivityPlot, "push", _push)
    names = ["F3", "F4", "C3", "C4"]
    info = mne.create_info(names, 256.0, "eeg")
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(info, duration=20.0), info, n_repeat=np.inf)
    try:
        nf.record_main(
            duration=4.0,
            winsize=1.0,
            modality=modality,
            arrange_windows=False,
            viewers=["connectivity"],
        )
    finally:
        nf.save()
    return nf, made, pushes


def test_show_connectivity_feeds_the_viewer_each_window_s_pairs(tmp_path, monkeypatch):
    nf, made, pushes = _conn_session(tmp_path, monkeypatch, "sensor_connectivity")
    assert len(made) == 1 and pushes
    assert not made[0].isVisible()  # closed when the session ends
    snap = pushes[-1]["sensor_connectivity"]
    assert snap["labels"] == [("C3", "C4"), ("F3", "F4")]  # the default config's pairs
    assert snap["value"] == pytest.approx(np.mean(snap["edges"]))
    assert all(type(v) is float for v in nf.nf_data["sensor_connectivity"])


def test_show_connectivity_without_a_connectivity_modality_only_warns(tmp_path, monkeypatch):
    nf, made, pushes = _conn_session(tmp_path, monkeypatch, "sensor_power")
    assert made == [] and pushes == []
    assert len(nf.nf_data["sensor_power"]) > 0


def test_lms_correction_removes_blinks_in_a_session(tmp_path, array_info, monkeypatch):
    """Regression: ``artifact_correction="lms"`` restarted its weights at zero
    every window, with an unnormalised step on data in volts, and corrected
    nothing. Once LMS has seen a few blinks on Fp1, most of each is gone from
    the other channels of the windows the session analyses."""
    from mne_rt import rt_stream

    sfreq = array_info["sfreq"]
    rng = np.random.default_rng(0)
    t = np.arange(int(20 * sfreq)) / sfreq
    blink = np.zeros(t.size)
    for onset in np.arange(0.5, 20, 1.5):
        blink += 150e-6 * np.exp(-0.5 * ((t - onset) / 0.08) ** 2)
    data = 5e-6 * rng.standard_normal((len(array_info["ch_names"]), t.size)) + 0.5 * blink
    data[0] = blink + 2e-6 * rng.standard_normal(t.size)  # Fp1, the reference

    windows = []
    transform = rt_stream.AdaptiveLMSFilter.transform

    def spy(self, window, n_new=None):
        cleaned = transform(self, window, n_new)
        windows.append((window[1:].copy(), cleaned[1:].copy(), n_new))
        return cleaned

    monkeypatch.setattr(rt_stream.AdaptiveLMSFilter, "transform", spy)
    nf = _make_rt_stream(tmp_path, artifact_correction="lms")
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        nf.record_main(
            duration=30.0,
            modality="sensor_power",
            viewers=[],
            save=(),
        )
    finally:
        nf.disconnect()

    # Windows after the first few that hold a blink: its share left. A slow
    # runner, at 10x speed, reads fewer windows and skips samples between them.
    left = [
        np.abs(clean).max() / np.abs(raw).max()
        for raw, clean, _ in windows[4:]
        if np.abs(raw).max() > 40e-6
    ]
    detail = f"left {np.round(left, 2)}, n_new {[n for *_, n in windows]}"
    assert len(left) >= 3, detail
    assert np.median(left) < 0.5, detail


def test_orica_correction_refuses_what_it_cannot_do(tmp_path, array_info):
    """No blink template, a template without a value for an analysed channel,
    and a baseline too short to fit ORICA are refused before the session."""
    nf = _make_rt_stream(tmp_path, artifact_correction="orica")
    data = _make_array_data(array_info, duration=10.0)
    kwargs = dict(
        duration=2.0,
        modality="sensor_power",
        viewers=[],
        save=(),
    )
    names = array_info["ch_names"]
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        nf.record_baseline(baseline_duration=1.0, winsize=0.5)
        with pytest.raises(RuntimeError, match="get_blink_template"):
            nf.record_main(**kwargs)
        nf.blink_template = np.ones(len(names) - 1)
        nf.blink_template_ch_names = names[1:]
        with pytest.raises(RuntimeError, match=f"no value for the analysed channels .*{names[0]}"):
            nf.record_main(**kwargs)
        nf.blink_template = np.ones(len(names))
        nf.blink_template_ch_names = names
        with pytest.raises(RuntimeError, match="record a longer one"):
            nf.record_main(**kwargs)
    finally:
        nf.disconnect()


def test_gedai_correction_refuses_a_session_without_a_blink_template(tmp_path, array_info):
    """Regression: single-band GEDAI read ``blink_template`` on the first window,
    failing mid-session without one; it is refused before the session."""
    nf = _make_rt_stream(tmp_path, artifact_correction="gedai")
    data = _make_array_data(array_info, duration=10.0)
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        nf.record_baseline(baseline_duration=2.0, winsize=0.5)
        nf.fit_gedai(band=(8.0, 13.0), use_leadfield=False)
        with pytest.raises(RuntimeError, match="gedai.*get_blink_template"):
            nf.record_main(
                duration=2.0,
                modality="sensor_power",
                viewers=[],
                save=(),
            )
    finally:
        nf.disconnect()


def test_orica_correction_removes_blinks_in_a_session(tmp_path, array_info, monkeypatch):
    """Regression: ``artifact_correction="orica"`` made a new, never-fitted ORICA
    and only called ``denoise``, so the components it removed were picked by
    chance. Fitted on the baseline and adapting, it removes most of each blink."""
    from mne_rt.preprocessing.orica import ORICA

    sfreq = array_info["sfreq"]
    n_ch = len(array_info["ch_names"])
    rng = np.random.default_rng(0)
    t = np.arange(int(60 * sfreq)) / sfreq
    src = rng.laplace(size=(n_ch - 1, t.size))
    # Small brain sources, so a window's range is the blink's.
    brain = 3e-6 * rng.standard_normal((n_ch, n_ch - 1)) @ src / np.sqrt(n_ch - 1)
    blink = sum(np.exp(-0.5 * ((t - on) / 0.08) ** 2) for on in np.arange(0.5, 60, 1.7))
    topo = np.exp(-np.arange(n_ch) / 2.0)
    data = brain + 150e-6 * np.outer(topo, blink)

    windows = []
    denoise = ORICA.denoise

    def spy(self, window, artifact_idx):
        cleaned = denoise(self, window, artifact_idx)
        windows.append((window.copy(), cleaned.copy()))
        return cleaned

    monkeypatch.setattr(ORICA, "denoise", spy)
    nf = _make_rt_stream(tmp_path, artifact_correction="orica")
    try:
        nf.connect_to_array(data, array_info, n_repeat=np.inf)
        nf.record_baseline(baseline_duration=20.0, winsize=0.5)
        nf.blink_template = topo
        nf.record_main(
            duration=20.0,
            modality="sensor_power",
            viewers=[],
            save=(),
        )
    finally:
        nf.disconnect()

    left = [
        np.ptp(clean, axis=1).max() / np.ptp(raw, axis=1).max()
        for raw, clean in windows
        if np.ptp(raw, axis=1).max() > 100e-6
    ]
    detail = f"left {np.round(left, 2)}"
    assert len(left) >= 3, detail
    assert np.median(left) < 0.4, detail


def test_smoothing_restarts_on_the_first_z_scored_value(tmp_path, array_info, fast_clock):
    """Regression: the smoothing was seeded with the warm-up's native values, so
    the first z-scores carried native units, fading by 1 - signal_smoothing a window."""
    nf = _make_rt_stream(tmp_path)
    # Scaled so the native values are large (as laterality's are), not ~1e-12 V²/Hz.
    data = 1e8 * _make_array_data(array_info, duration=20.0)
    nf.connect_to_array(data, array_info, n_repeat=np.inf)
    try:
        nf.record_main(
            duration=8.0,
            winsize=1.0,
            modality="sensor_power",
            signal_smoothing=0.25,
            viewers=[],
            normalize={"warmup": 5},
            save=(),
        )
    finally:
        nf.disconnect()
    values = np.asarray(nf.nf_data["sensor_power"], dtype=float)
    assert values.size > 6
    assert values[0] > 100  # warm-up: native units
    # From the first z-score on, z units only: a leak would carry 0.75 of ~100s.
    assert np.all(np.abs(values[4:]) < 50)


def test_record_main_still_takes_the_names_of_1_3(tmp_path, array_info):
    """The old names run a session as before, with a FutureWarning, until 1.5."""
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info, duration=10.0), array_info, n_repeat=np.inf)
    try:
        with pytest.warns(FutureWarning, match="show_nf_signal -> viewers"):
            nf.record_main(
                duration=2.0,
                modality="sensor_power",
                show_nf_signal=False,
                show_raw_signal=False,
                save_tsv=False,
                track_snr=True,
            )
        assert len(nf.nf_data["sensor_power"]) > 0
        assert len(nf.snr_data) == len(nf.nf_data["sensor_power"])
    finally:
        nf.save()


def test_record_main_refuses_an_unknown_keyword(tmp_path, array_info):
    nf = _make_rt_stream(tmp_path)
    nf.connect_to_array(_make_array_data(array_info, duration=5.0), array_info, n_repeat=np.inf)
    try:
        with pytest.raises(TypeError, match="show_everything"):
            nf.record_main(duration=1.0, show_everything=True)
    finally:
        nf.save()


def test_each_failing_output_is_reported(tmp_path, array_info, monkeypatch):
    """Several senders of one kind: each one's first failure is logged."""
    from mne_rt import rt_stream

    class _Broken:
        def __init__(self, name):
            self.target = name

        def send_all(self, names, values):
            raise OSError("unreachable")

    logged = []
    monkeypatch.setattr(rt_stream.logger, "warning", lambda msg, *a, **k: logged.append(msg % a))
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info, duration=10.0), array_info, n_repeat=np.inf)
    try:
        nf.record_main(
            duration=3.0, modality="sensor_power", viewers=[], outputs=[_Broken("a"), _Broken("b")]
        )
    finally:
        nf.save()
    failures = [m for m in logged if "Sending feedback to" in m]
    assert sorted(failures) == ["Sending feedback to a failed; continuing without it."] + [
        "Sending feedback to b failed; continuing without it."
    ]


def test_a_sender_that_cannot_be_named_is_still_dropped_alone():
    """The failure warning names the sender in an except block: it must not raise."""
    from mne_rt._acquisition import _sender_label

    class _Unnamed:
        @property
        def target(self):
            raise AttributeError("no _host")

        def __repr__(self):
            raise AttributeError("no stream_name")

    assert _sender_label(_Unnamed()) == "_Unnamed"


def test_the_psd_viewer_gets_the_windows_the_band_and_the_baseline(tmp_path, monkeypatch):
    import mne

    pushed, made = [], []

    class _Spy(viz.PSDPlot):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

        def push(self, data):
            pushed.append(np.shape(data))
            super().push(data)

    monkeypatch.setattr(viz, "PSDPlot", _Spy)
    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(info, duration=20.0), info, n_repeat=np.inf)
    try:
        nf.record_baseline(baseline_duration=4)
        nf.record_main(
            duration=2.0,
            winsize=1.0,
            modality="sensor_power",
            modality_params={"sensor_power": {"frange": [9, 12]}},
            viewers=["psd"],
        )
    finally:
        nf.save()
    (plot,) = made
    assert plot._band == (9.0, 12.0)
    assert plot._base is not None
    assert pushed and all(s == (4, 256) for s in pushed)


def test_the_spectrogram_gets_every_window_with_its_time(tmp_path, monkeypatch):
    import mne

    pushed, made = [], []

    class _Spy(viz.SpectrogramPlot):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

        def push(self, data, t=None):
            pushed.append((np.shape(data), t))
            super().push(data, t)

    monkeypatch.setattr(viz, "SpectrogramPlot", _Spy)
    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(info, duration=20.0), info, n_repeat=np.inf)
    try:
        nf.record_baseline(baseline_duration=4)
        nf.record_main(
            duration=3.0,
            winsize=1.0,
            modality="sensor_power",
            modality_params={"sensor_power": {"frange": [9, 12]}},
            viewers=["spectrogram"],
            viewer_options={"spectrogram": {"relative": True, "span": 30}},
        )
    finally:
        nf.save()
    (plot,) = made
    assert plot._band == (9.0, 12.0) and plot._relative and plot._span == 30.0
    assert plot._step == 0.5 and plot._base is not None
    assert len(pushed) == len(nf.window_onsets)  # every window, not the latest only
    assert all(s == (4, 256) for s, _ in pushed)
    steps = np.diff([t for _, t in pushed])[:-1]  # the session's last window can be short
    # A hop apart on the stream's clock (the 10x test clock would give 0.05 s); a
    # loop that falls behind on a slow machine reads a window late, never early.
    assert np.all((steps > 0.3) & (steps < 1.5))


@pytest.mark.parametrize("viewer", ["psd", "spectrogram"])
@pytest.mark.parametrize(
    "ch_type, options, match",
    [("misc", {}, "needs EEG"), ("eeg", {"fmin": 140.0, "fmax": 150.0}, "Nyquist")],
)
def test_the_psd_viewer_is_refused_before_any_window(
    tmp_path, monkeypatch, ch_type, options, match, viewer
):
    import mne

    opened = []
    monkeypatch.setattr(viz.NFPlot, "show", lambda self: opened.append("nf"))
    info = mne.create_info(["C3", "C4"], 256.0, ch_type)
    nf = _make_rt_stream(tmp_path, montage=None)
    nf.connect_to_array(_make_array_data(info, duration=5.0), info, n_repeat=np.inf)
    try:
        with pytest.raises(ValueError, match=match):
            nf.record_main(
                duration=1.0,
                winsize=0.5,
                modality="sensor_power",
                viewers=["nf", viewer],
                viewer_options={viewer: options},
            )
    finally:
        nf._disconnect()
    assert opened == []


@pytest.mark.real_time
def test_latency_on_a_live_stream_is_measured_and_saved(tmp_path, short_mock_fif):
    """On a mock LSL stream the samples are stamped when pushed, so these are
    real ages: small next to the hop on an unloaded machine."""
    import json

    nf = _make_rt_stream(tmp_path, montage=None)
    try:
        nf.connect_to_lsl(mock_lsl=True, fname=str(short_mock_fif), timeout=15.0)
        nf.record_main(
            duration=5.0, modality="sensor_power", winsize=1.0, viewers=[], estimate_delays=True
        )
    finally:
        saved = nf.save()
    out = np.asarray(nf.latencies["sample_to_output"])
    assert out.size >= 5
    assert np.median(out) < 0.25  # chunks of 10 samples at 256 Hz, plus the loop
    # The player stamps a chunk ahead; without allowing for it, down to -38 ms.
    assert np.min(nf.latencies["sample_to_read"]) > -0.005
    latency = json.loads(saved["delays"].read_text())["latency"]
    assert latency["sample_to_output"]["n"] == out.size


def test_latency_is_not_measured_across_unsynchronised_clocks(tmp_path, short_mock_fif):
    """A live stream without clocksync may be stamped on another machine's clock."""
    import uuid

    from mne_lsl.player import PlayerLSL

    name = f"latency-{uuid.uuid4().hex[:8]}"
    player = PlayerLSL(short_mock_fif, chunk_size=10, name=name, source_id=name).start()
    nf = _make_rt_stream(tmp_path, montage=None)
    try:
        nf.connect_to_lsl(stream_name=name, timeout=15.0)
        nf.record_main(
            duration=2.0, modality="sensor_power", winsize=1.0, viewers=[], estimate_delays=True
        )
    finally:
        nf.save()
        player.stop()
    assert nf.latencies == {"sample_to_read": [], "sample_to_output": []}


def _operator_session(tmp_path, monkeypatch, act, *, viewers=("operator",), blocks=None):
    """A session whose operator panel calls ``act(panel, elapsed)`` on each
    update; returns the stream, what was sent, and what NFPlot was given."""
    import mne

    from mne_rt.protocols import ThresholdProtocol

    class _Spy(viz.OperatorPanel):
        n_windows = 0

        def update(self, *, elapsed, **kw):
            super().update(elapsed=elapsed, **kw)
            self.n_windows = kw["n_windows"]
            act(self, elapsed)

    class _NF(viz.NFPlot):
        pushed: list = []
        banner: list = []

        def push(self, new_vals, *a, **kw):
            _NF.pushed.append(list(new_vals))
            super().push(new_vals, *a, **kw)

        def set_feedback_paused(self, paused):
            _NF.banner.append(paused)
            super().set_feedback_paused(paused)

    class _Sender:
        def __init__(self):
            self.sends = 0

        def send_all(self, names, values):
            self.sends += 1

        push = send_all

    monkeypatch.setattr(viz, "OperatorPanel", _Spy)
    monkeypatch.setattr(viz, "NFPlot", _NF)
    sender = _Sender()
    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(info, duration=60.0), info, n_repeat=np.inf)
    kwargs = dict(
        winsize=1.0,
        modality="sensor_power",
        protocol=ThresholdProtocol(threshold=0.0),
        viewers=list(viewers),
        outputs=[sender],
        save=("tsv",),
    )
    if blocks is None:
        nf.record_main(duration=20.0, **kwargs)
    else:
        nf.run_blocks([dict(duration=8.0, **kwargs) for _ in range(blocks)], rest_duration=0)
    return nf, sender, _NF


def test_the_operator_panel_pauses_marks_notes_and_ends_the_session(tmp_path, monkeypatch):
    import json

    # By window count, not elapsed time: a slow runner analyses fewer windows
    # per second, and paused windows must exist before the end.
    paused_at = []

    def act(panel, elapsed):
        if panel.n_windows >= 2 and not panel._paused:
            panel.markRequested.emit("blink")
            panel.noteAdded.emit("participant moved")
            panel._toggle_pause()
            paused_at.append(panel.n_windows)
        elif paused_at and panel.n_windows >= paused_at[0] + 3 and not panel._ended:
            panel.endRequested.emit()
            panel.set_ended()

    nf, sender, nfplot = _operator_session(tmp_path, monkeypatch, act, viewers=("nf", "operator"))
    saved = nf.save()
    kinds = [k for _, k, _ in nf.operator_events]
    assert kinds == ["mark", "note", "pause", "end"]
    assert nf.operator_events[0][2] == "blink"
    onsets = np.asarray(nf.window_onsets)
    assert onsets[-1] - onsets[0] < 10.0  # ended well before the 20 s
    paused = np.asarray(nf.window_paused) > 0
    assert paused.any() and not paused[0]
    assert np.all(paused[np.argmax(paused) :])  # paused from then on, to the end
    rewards = np.asarray(nf.reward_data["sensor_power"])
    assert not rewards[paused].any()  # threshold 0: every window before was rewarded
    assert rewards[~paused].any()
    assert sender.sends < len(onsets)
    payload = json.loads(Path(saved["nf_data"]).read_text())
    assert payload["operator"]["kind"] == kinds
    assert np.array_equal(np.asarray(nf.window_paused, bool), np.asarray(nf.window_paused) > 0)
    assert nf.n_paused_windows == int(np.sum(nf.window_paused)) > 0
    assert nf.n_gated_windows == 0  # a pause is not the gate
    assert nfplot.banner == [True]
    # NFPlot showed a gap, not the signal, while paused.
    assert np.isnan(nfplot.pushed[-1]).all() and np.isfinite(nfplot.pushed[0]).all()


def test_closing_the_operator_panel_resumes_the_feedback(tmp_path, monkeypatch):
    def act(panel, elapsed):
        if elapsed > 1.5 and not panel._paused:
            panel._toggle_pause()
        elif elapsed > 2.5 and panel.isVisible():
            panel.close()

    nf, _, _ = _operator_session(tmp_path, monkeypatch, act, viewers=("nf", "operator"))
    assert [k for _, k, _ in nf.operator_events] == ["pause", "resume"]
    t_resume = nf.operator_events[1][0]
    onsets = np.asarray(nf.window_onsets)
    rewards = np.asarray(nf.reward_data["sensor_power"])
    assert rewards[onsets > t_resume + 0.6].all()  # threshold 0: rewarded again


def test_ending_from_the_panel_returns_with_nfplot_closed(tmp_path, monkeypatch):
    import time

    from qtpy.QtCore import QTimer

    panels, guards = [], []

    def act(panel, elapsed):
        if elapsed > 1.0:
            for w in QApplication.topLevelWidgets():
                if isinstance(w, viz.NFPlot) and w.isVisible():
                    w.close()
        if elapsed > 2.0 and not panel._ended:
            panel.endRequested.emit()
            panel.set_ended()
            panels.append(panel)
            # Bounds the test if the fix breaks: the call would wait for this window.
            guard = QTimer(panel)
            guard.setSingleShot(True)
            guard.timeout.connect(panel.close)
            guard.start(8000)
            guards.append(guard)

    from qtpy.QtWidgets import QApplication

    t0 = time.monotonic()
    nf, _, _ = _operator_session(tmp_path, monkeypatch, act, viewers=("nf", "operator"))
    for guard in guards:
        guard.stop()
    assert time.monotonic() - t0 < 7.0
    assert [k for _, k, _ in nf.operator_events] == ["end"]
    panels[0].close()  # after the session: nothing left to stop, no error


def test_ending_from_the_panel_ends_every_block(tmp_path, monkeypatch):
    def act(panel, elapsed):
        if elapsed > 1.5 and not panel._ended:
            panel.endRequested.emit()
            panel.set_ended()

    nf, _, _ = _operator_session(tmp_path, monkeypatch, act, blocks=3)
    assert len(nf.block_results) == 1
    assert [k for _, k, _ in nf.block_results[0]["operator_events"]] == ["end"]


def test_a_pause_hides_the_combined_trace_too(tmp_path, monkeypatch, array_info):
    from mne_rt.combiners import WeightedSumCombiner

    pushed = []

    class _NF(viz.NFPlot):
        def push(self, new_vals, *a, **kw):
            pushed.append(list(new_vals))
            super().push(new_vals, *a, **kw)

    class _Spy(viz.OperatorPanel):
        def update(self, *, elapsed, **kw):
            super().update(elapsed=elapsed, **kw)
            # Its refresh is 2.5 s of session time on the 10x test clock: a pause
            # well before the end leaves windows after it on a slow machine too.
            if elapsed > 1.0 and not self._paused:
                self._toggle_pause()

    monkeypatch.setattr(viz, "NFPlot", _NF)
    monkeypatch.setattr(viz, "OperatorPanel", _Spy)
    _run_with_combiner(
        tmp_path,
        array_info,
        WeightedSumCombiner(weights={"sensor_power": 1.0, "hjorth": 1.0}),
        duration=10.0,
        viewers=["nf", "operator"],
    )
    assert np.isfinite(pushed[0]).any()
    assert np.isnan(pushed[-1]).all()


def test_nf_history_gets_every_window_and_runs_are_kept(tmp_path, monkeypatch):
    import mne

    from mne_rt.protocols import ThresholdProtocol

    made, added = [], []

    class _NF(viz.NFPlot):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

        def add_window(self, rewards, thresholds=None, t=None):
            added.append((list(rewards), t))
            super().add_window(rewards, thresholds, t)

    monkeypatch.setattr(viz, "NFPlot", _NF)
    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(info, duration=30.0), info, n_repeat=np.inf)
    try:
        for run in (1, 2):
            added.clear()
            nf.record_main(
                duration=3.0,
                winsize=1.0,
                modality="sensor_power",
                protocol=ThresholdProtocol(threshold=0.0),  # power is always above
                viewers=["nf"],
                run=run,
                save=(),
                disconnect=False,
            )
            assert len(added) == len(nf.window_onsets)
            assert all(r == [True] for r, _ in added)
            assert np.all(np.diff([t for _, t in added]) > 0)
    finally:
        nf._disconnect()
    assert nf.run_history == [
        {"label": "run 1", "reward_rate": {"sensor_power": 1.0}},
        {"label": "run 2", "reward_rate": {"sensor_power": 1.0}},
    ]
    assert made[1]._past_runs == nf.run_history[:1]


def test_nf_shows_z_scored_values_in_z(tmp_path, monkeypatch):
    import mne

    made = []

    class _NF(viz.NFPlot):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            made.append(self)

    monkeypatch.setattr(viz, "NFPlot", _NF)
    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(info, duration=20.0), info, n_repeat=np.inf)
    try:
        nf.record_baseline(baseline_duration=4)
        nf.record_main(
            duration=1.0, winsize=1.0, modality="sensor_power", normalize=True, viewers=["nf"]
        )
    finally:
        nf._disconnect()
    assert made[0]._units == ["z"]


def test_an_interrupted_run_is_not_kept_for_comparison(tmp_path, monkeypatch):
    import mne

    from mne_rt.protocols import ThresholdProtocol

    class _Proto(ThresholdProtocol):
        calls = 0

        def evaluate(self, value, t=None):
            _Proto.calls += 1
            if _Proto.calls == 3:
                raise KeyboardInterrupt
            return super().evaluate(value, t) if t is not None else super().evaluate(value)

    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(info, duration=20.0), info, n_repeat=np.inf)
    try:
        with pytest.raises(KeyboardInterrupt):
            nf.record_main(
                duration=3.0,
                winsize=1.0,
                modality="sensor_power",
                protocol=_Proto(threshold=0.0),
                viewers=[],
            )
    finally:
        nf._disconnect()
    assert nf.run_history == []


@pytest.mark.parametrize(
    "viewer, cls", [("topo", "TopomapPlot"), ("psd", "PSDPlot"), ("spectrogram", "SpectrogramPlot")]
)
def test_a_viewer_that_fails_to_update_warns_once_and_the_session_goes_on(
    tmp_path, monkeypatch, caplog, viewer, cls
):
    """An exception in a Qt timer slot aborts the process under PyQt6."""
    import logging

    import mne

    def _fail(self, *a, **k):
        raise RuntimeError("drawing failed")

    monkeypatch.setattr(getattr(viz, cls), "push", _fail)
    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(info, duration=20.0), info, n_repeat=np.inf)
    logging.getLogger("mne_rt").addHandler(caplog.handler)  # it does not propagate
    try:
        # Up to five windows: three show it went on, on a slow machine too.
        nf.record_main(duration=3.0, winsize=1.0, modality="sensor_power", viewers=[viewer])
    finally:
        logging.getLogger("mne_rt").removeHandler(caplog.handler)
        nf._disconnect()
    assert len(nf.window_onsets) >= 3
    assert sum("update failed" in r.getMessage() for r in caplog.records) == 1


def test_nfplot_history_gets_the_judged_threshold_and_the_live_line_the_next(tmp_path, monkeypatch):
    """A staircase moves after comparing: the two differ by a step, every window."""
    import mne

    from mne_rt.protocols import UpDownStaircaseProtocol

    seen = {"history": [], "live": []}

    class _NF(viz.NFPlot):
        def add_window(self, rewards, thresholds, *a, **kw):
            seen["history"].append(thresholds[0])
            super().add_window(rewards, thresholds, *a, **kw)

        def push(self, new_vals, thresholds=None, *a, **kw):
            seen["live"].append(thresholds[0])
            super().push(new_vals, thresholds, *a, **kw)

    monkeypatch.setattr(viz, "NFPlot", _NF)
    info = mne.create_info(["Fp1", "Fp2", "C3", "C4"], 256.0, "eeg")
    data = _make_array_data(info, duration=60.0)
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(data, info, n_repeat=np.inf)
    proto = UpDownStaircaseProtocol(1e-10, n_up=1, n_down=1, step_size=1e-11)
    block = dict(duration=6.0, winsize=1.0, modality="sensor_power", protocol=proto, viewers=["nf"])
    nf.run_blocks([block, block], rest_duration=0)
    results = nf.block_results
    nf.save()
    judged = nf.threshold_data["sensor_power"]
    assert seen["history"][-len(judged) :] == pytest.approx(judged)
    assert proto.current_threshold != judged[-1]  # moved on after the last window
    # The live line shows levels the history never had: the ones not yet judged.
    every = [v for r in results for v in r["threshold_data"]["sensor_power"]]
    live = {round(v / 1e-11) for v in seen["live"] if v is not None}
    assert live and live <= {round(v / 1e-11) for v in [*every, proto.current_threshold]}
    assert None not in seen["live"][len(seen["live"]) // 2 :]
    assert [len(r["threshold_data"]["sensor_power"]) for r in results] == [
        len(r["reward_data"]["sensor_power"]) for r in results
    ]
    assert results[0]["threshold_data"] != results[1]["threshold_data"]
