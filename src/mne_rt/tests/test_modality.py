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
    assert getattr(cls, "name", None) not in _REGISTRY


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
