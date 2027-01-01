"""The modality contract: registration, needs, preparation, and the built-ins' adapter."""

from __future__ import annotations

import numpy as np
import pytest

from mne_rt._modality import (
    _REGISTRY,
    Modality,
    _MixinModality,
    register_modality,
)
from mne_rt.tests._helpers import _make_array_data, _make_rt_stream

pytestmark = pytest.mark.usefixtures("fast_clock")


class _Variance(Modality):
    """The window's variance, times ``gain``: what prepare saw is kept."""

    name = "test_variance"

    def __init__(self, gain=1.0):
        self.gain = gain

    def prepare(self, ctx):
        self.seen = (ctx.name, ctx.base, ctx.sfreq, ctx.n_times, dict(ctx.params))

    def __call__(self, window):
        return self.gain * float(np.var(window))


@pytest.fixture
def registered(monkeypatch):
    """Register ``_Variance`` for one test, and catch the instance the session made."""
    made = []

    class Caught(_Variance):
        def __init__(self, gain=1.0):
            super().__init__(gain)
            made.append(self)

    monkeypatch.setitem(_REGISTRY, _Variance.name, Caught)
    return made


def _session(tmp_path, array_info, **kwargs):
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info, duration=20.0), array_info, n_repeat=np.inf)
    try:
        nf.record_main(duration=3.0, winsize=1.0, viewers=[], **kwargs)
    finally:
        nf._disconnect()
    return nf


def test_a_registered_modality_runs_with_its_parameters(tmp_path, array_info, registered):
    nf = _session(
        tmp_path,
        array_info,
        modality=["test_variance", "test_variance@double"],
        modality_params={"test_variance@double": {"gain": 2.0}},
    )
    one, two = registered
    sfreq = array_info["sfreq"]
    assert one.seen == ("test_variance", "test_variance", sfreq, int(sfreq), {"gain": 1.0})
    assert two.seen[0] == "test_variance@double" and two.seen[-1] == {"gain": 2.0}
    plain, double = nf.nf_data["test_variance"], nf.nf_data["test_variance@double"]
    assert len(plain) > 2 and np.allclose(double, 2 * np.asarray(plain))
    assert all(np.isfinite(plain))


def test_the_context_s_channels_are_the_window_s_rows(tmp_path, array_info, monkeypatch):
    """Bads are not in the windows and picks cut them: the info says so."""
    rows = {}

    class Rows(_Variance):
        def prepare(self, ctx):
            rows["info"] = list(ctx.info["ch_names"])

        def __call__(self, window):
            rows.setdefault("window", window.shape[0])
            return 0.0

    monkeypatch.setitem(_REGISTRY, _Variance.name, Rows)
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info, duration=20.0), array_info, n_repeat=np.inf)
    first, *rest = nf.rec_info["ch_names"]
    nf.rec_info["bads"] = [first]
    try:
        nf.record_main(
            duration=2.0,
            winsize=1.0,
            viewers=[],
            modality="test_variance",
            picks=rest[:2] + [first],
        )
    finally:
        nf._disconnect()
    assert rows["info"] == rest[:2] and rows["window"] == 2


def test_a_modality_s_unknown_parameter_is_refused(tmp_path, array_info, registered):
    with pytest.raises(ValueError, match="Unknown parameter"):
        _session(
            tmp_path,
            array_info,
            modality="test_variance",
            modality_params={"test_variance": {"gian": 2.0}},
        )


def test_what_a_modality_needs_is_checked_before_the_session(tmp_path, array_info, monkeypatch):
    class NeedsBaseline(_Variance):
        needs = ("baseline",)

        def prepare(self, ctx):  # never reached: refused before it
            raise AssertionError("prepared without its baseline")

    monkeypatch.setitem(_REGISTRY, _Variance.name, NeedsBaseline)
    with pytest.raises(RuntimeError, match="'test_variance' needs a baseline recording"):
        _session(tmp_path, array_info, modality="test_variance")


def test_an_instance_runs_beside_the_built_ins(tmp_path, array_info):
    """Judged, saved and listed under its own name, as a built-in is."""
    import json

    from mne_rt import ThresholdProtocol

    mine = _Variance(gain=1e12)
    mine.name = "my_variance@left"
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info, duration=20.0), array_info, n_repeat=np.inf)
    try:
        nf.record_main(
            duration=3.0,
            winsize=1.0,
            viewers=[],
            modality=["sensor_power", mine],
            protocol={"my_variance@left": ThresholdProtocol(threshold=0.0)},
        )
    finally:
        nf._disconnect()
    assert not hasattr(mine, "seen")  # the session ran its own copy
    values = nf.nf_data["my_variance@left"]
    assert len(values) == len(nf.nf_data["sensor_power"]) > 2 and min(values) > 0
    saved = json.loads(nf.save()["nf_data"].read_text())
    assert saved["meta"]["modalities"] == ["sensor_power", "my_variance@left"]
    assert saved["data"]["my_variance@left"] == pytest.approx(values)
    assert len(saved["data"]["rewarded_my_variance@left"]) == len(values)


class _Named(_Variance):
    def __init__(self, name, needs=()):
        self.name, self.needs = name, needs


@pytest.mark.parametrize(
    ("given", "kwargs", "error", "match"),
    [
        (object(), {}, TypeError, "names and Modality instances"),
        (_Named(""), {}, ValueError, "has no name"),
        (_Named("two words"), {}, ValueError, "plain name"),
        (_Named("sensor_power@mine"), {}, ValueError, "a modality's name already"),
        (_Named("rewarded_sensor_power"), {}, ValueError, "the saved files use"),
        (_Named("snr_db"), {}, ValueError, "the saved files use"),
        (_Named("mine", needs=("forward",)), {}, ValueError, "needs has"),
        (
            _Named("mine@a"),
            {"modality_params": {"mine@a": {"gain": 2.0}}},
            ValueError,
            "pass its parameters to its constructor",
        ),
    ],
)
def test_an_instance_that_cannot_run_is_refused_before_the_session(
    tmp_path, array_info, given, kwargs, error, match
):
    with pytest.raises(error, match=match):
        _session(tmp_path, array_info, modality=["sensor_power", given], **kwargs)


class _Odd(Modality):
    """Falsy, raises on every other window, and tries to write to its window."""

    name = "test_odd"

    def __len__(self):
        return 0

    def prepare(self, ctx):
        self.calls = 0

    def __call__(self, window):
        self.calls += 1
        if self.calls % 2 == 0:
            raise np.linalg.LinAlgError("SVD did not converge")
        try:
            window[0, 0] = 1.0
        except ValueError:
            return 1.0
        return 0.0


def test_a_failing_window_is_nan_and_the_session_goes_on(tmp_path, array_info, caplog, monkeypatch):
    import logging

    # The package logger does not propagate; pytest < 9 does not listen on it.
    package = logging.getLogger("mne_rt")
    if caplog.handler not in package.handlers:
        monkeypatch.setattr(package, "handlers", [*package.handlers, caplog.handler])
    mine = _Odd()
    nf = _session(tmp_path, array_info, modality=["sensor_power", mine])
    values = np.asarray(nf.nf_data["test_odd"])
    assert len(values) == len(nf.nf_data["sensor_power"]) > 3
    assert values[0] == 1.0 and np.isnan(values[1])  # the window is read-only
    assert sum("failed on a window" in r.getMessage() for r in caplog.records) == 1
    assert not hasattr(mine, "calls")  # its own state stays its own, run after run
    again = _session(tmp_path, array_info, modality=mine)
    assert again.nf_data["test_odd"][0] == 1.0  # started afresh


def test_only_the_built_in_source_modalities_refuse_picks(tmp_path, array_info, registered):
    """A name that merely contains "source" is not a source-space modality."""
    _REGISTRY["resource_index"] = _REGISTRY.pop(_Variance.name)
    nf = _session(tmp_path, array_info, modality="resource_index", picks=["C3", "C4"])
    assert len(nf.nf_data["resource_index"]) > 2


def test_register_modality_is_a_class_decorator(monkeypatch):
    from mne_rt import register_modality as public
    from mne_rt._modality import registered_defaults

    monkeypatch.setattr("mne_rt._modality._REGISTRY", {})

    @public
    class Gained(_Variance):
        name = "test_gained"

    assert registered_defaults() == {"test_gained": {"gain": 1.0}}
    with pytest.raises(ValueError, match="exists already"):

        @public
        class Other(_Variance):
            name = "test_gained"

    with pytest.raises(ValueError, match="plain name"):

        @public
        class Labelled(_Variance):
            name = "test_gained@x"


def test_a_built_in_instance_runs_as_its_name_does(tmp_path, array_info):
    from mne_rt.modalities import SensorPower

    nf = _session(
        tmp_path,
        array_info,
        modality=["sensor_power@theta", SensorPower(frange=(4, 8))],
        modality_params={"sensor_power@theta": {"frange": [4, 8]}},
    )
    assert nf.nf_data["sensor_power"] == pytest.approx(nf.nf_data["sensor_power@theta"])


def test_a_built_in_instance_s_band_is_the_session_s(tmp_path, array_info):
    """Its SNR and viewers read the band from the instance, as from modality_params."""
    from mne_rt.modalities import SensorPower

    nf = _session(tmp_path, array_info, modality=SensorPower(frange=(4, 8)))
    assert nf.mod_params_dict["sensor_power"] == {
        "frange": (4, 8),
        "method": "welch",
        "relative": False,
        "method_kw": None,
    }


def test_what_a_modality_worked_out_is_in_the_session_s_params(tmp_path, array_info):
    """The source connectivity modalities derive their pairs; the report reads them here."""

    class Paired(_Variance):
        name = "paired_variance"

        def _resolved_params(self):
            return {"pairs": [["a", "b"]]}

    nf = _session(tmp_path, array_info, modality=Paired())
    assert nf.mod_params_dict["paired_variance"] == {"gain": 1.0, "pairs": [["a", "b"]]}


def test_a_subclass_replacing_a_moved_modality_is_refused(tmp_path, array_info, monkeypatch):
    """Its method would be called without the kwargs it was written for."""
    from mne_rt import RTStream

    class Mine(RTStream):
        def _sensor_power_prep(self):
            return {}

    monkeypatch.setattr("mne_rt.RTStream", Mine)
    with pytest.raises(TypeError, match="Mine._sensor_power_prep replaces the 'sensor_power'"):
        _session(tmp_path, array_info, modality="sensor_power")


def test_a_renamed_scp_still_measures_its_trials(tmp_path, array_info):
    """Its trial baseline needs a marker stream, as scp's does, not the level fed back."""
    from mne_rt.modalities import Scp

    class MyScp(Scp):
        name = "my_scp"

    with pytest.raises(RuntimeError, match="needs a marker stream"):
        _session(tmp_path, array_info, modality=MyScp(baseline="trial"))


def test_a_band_too_narrow_stops_the_session_before_it_starts(tmp_path, array_info):
    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info, duration=20.0), array_info, n_repeat=np.inf)
    try:
        with pytest.raises(ValueError, match=r"frange=\[10.2, 10.6\] cannot be computed on 1 s"):
            nf.record_main(
                duration=3.0,
                winsize=1.0,
                viewers=[],
                modality="sensor_power",
                modality_params={"sensor_power": {"frange": [10.2, 10.6]}},
            )
    finally:
        nf._disconnect()
    assert not getattr(nf, "nf_data", {}).get("sensor_power")


class _NoDefault(Modality):
    name = "test_no_default"

    def __init__(self, frange):
        self.frange = frange


class _Clash(Modality):
    name = "sensor_power"


class _BadName(Modality):
    name = "two words"


class _UnknownNeed(Modality):
    name = "test_unknown_need"
    needs = ("forward",)


@pytest.mark.parametrize(
    ("cls", "error", "match"),
    [
        (dict, TypeError, "must subclass Modality"),
        (_NoDefault, TypeError, "has no default"),
        (_Clash, ValueError, "exists already"),
        (_BadName, ValueError, "plain name"),
        (_UnknownNeed, ValueError, "needs has"),
    ],
)
def test_a_modality_that_cannot_run_is_refused_when_registered(cls, error, match):
    with pytest.raises(error, match=match):
        register_modality(cls)
    assert _REGISTRY.get(getattr(cls, "name", None)) is not cls


def test_a_fork_is_a_copy():
    modality = _Variance(gain=3.0)
    twin = modality.fork()
    assert twin is not modality and twin.gain == 3.0
    value, seconds = modality.timed(np.ones((2, 4)))
    assert value == 0.0 and seconds >= 0.0


def test_the_built_ins_run_through_their_methods(tmp_path):
    nf = _make_rt_stream(tmp_path)
    calls = []

    def feature(data, *, scale):
        calls.append(scale)
        return float(data.sum()) * scale, 0.5

    nf._feature = feature
    nf._feature_prep = lambda: {"scale": nf.params["scale"]}
    modality = _MixinModality(nf, "feature")
    modality.prepare(_context(nf, {"scale": 2.0}))
    assert nf.params is None  # not left behind for window time
    assert modality(np.ones((2, 3))) == 12.0
    assert modality.timed(np.ones((2, 3))) == (12.0, 0.5)  # the method's own measure
    with pytest.raises(NotImplementedError, match="'missing' is not implemented"):
        _MixinModality(nf, "missing")


def _context(nf, params):
    from mne_rt._modality import SessionContext

    return SessionContext(
        name="feature", base="feature", params=params, sfreq=256.0, info=None,
        n_times=256, picks=None, stream=nf,
    )  # fmt: skip


@pytest.mark.parametrize(
    "name, params, data_type, picks, expected",
    [
        ("sensor_power", {}, "meg", None, {"_nf_scale": 1e-24}),
        ("individual_peak_power", {}, "meg", None, {"_nf_scale": 1e-24}),
        ("hjorth", {"measure": "mobility"}, "eeg", None, {"_nf_scale": 13.0}),
        ("scp", {"baseline": "trial"}, "eeg", None, {"_nf_per_trial": True}),
        ("sensor_graph", {}, "eeg", None, {"_nf_edge_values": True}),
        ("source_power", {}, "eeg", ["C3"], "'picks' must be None"),
    ],
)
def test_a_stand_in_is_shown_and_refused_as_its_built_in(name, params, data_type, picks, expected):
    """A method set on the stream in a built-in's place (deprecated) runs none of the
    class's prepare, but is shown and refused as the class would be."""
    import types

    import mne

    from mne_rt._modality import SessionContext, make_modality
    from mne_rt._params import get_params

    stream = types.SimpleNamespace(data_type=data_type)
    setattr(stream, f"_{name}", lambda data, **kw: (0.0, 0.0))
    params = get_params(None, name, params)
    with pytest.warns(FutureWarning, match=f"`_{name}` method.*removed in 1.6"):
        modality = make_modality(stream, name, params)
    info = mne.create_info(["C3", "C4"], 250.0, "eeg")
    ctx = SessionContext(name, name, params, 250.0, info, 250, picks, stream)
    if isinstance(expected, str):
        with pytest.raises(ValueError, match=expected):
            modality._nf_for_session(ctx)  # as prepared() calls it, before prepare
        return
    modality._nf_for_session(ctx)
    modality.prepare(ctx)
    for trait, value in expected.items():
        assert getattr(modality, trait) == value


def test_a_subclass_s_own_prepare_keeps_its_built_in_s_scale():
    """The session sets it before prepare, which a subclass may write without super()."""
    import types

    import mne

    from mne_rt._modality import prepared
    from mne_rt._naming import parse_modality
    from mne_rt.modalities import Hjorth

    class MyHjorth(Hjorth):
        name = "my_hjorth"

        def prepare(self, ctx):
            pass

    stream = types.SimpleNamespace(
        rec_info=mne.create_info(["C3", "C4"], 250.0, "eeg"), window_size_s=250
    )
    (modality,) = prepared(
        stream,
        [parse_modality("my_hjorth")],
        {"my_hjorth": {}},
        instances={"my_hjorth": MyHjorth(measure="mobility")},
    )
    assert modality._nf_scale == 13.0
