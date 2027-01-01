"""record_main's grouped options, and 1.3's parameters mapped onto them."""

import warnings

import pytest

from mne_rt._record_options import resolve
from mne_rt._sender import FeedbackSender


def _resolve(deprecated=None, **kwargs):
    args = dict(
        viewers=None, viewer_options=None, normalize=False, track=None, outputs=None, save=None
    )
    args.update(kwargs)
    return resolve(**args, deprecated=deprecated or {})


class _OSC:
    def send_all(self, names, values):
        pass


class _LSL(FeedbackSender):
    """LSLSender's kind: sent the names as they are."""

    def send_all(self, names, values):
        pass


def _unwrap(sender):
    """The output given, under record_main's adapter for 1.3's shapes."""
    return vars(sender).get("_sender", sender)


class _PushOnly:
    """An output of 1.3's LSLSender shape."""

    def __init__(self):
        self.sent = []

    def push(self, names, values):
        self.sent.append((list(names), list(values)))


def test_defaults_are_those_of_1_3():
    o = _resolve()
    assert o.viewers == ["nf", "raw"]
    assert o.viewer_options["nf"] == {"time_window": 30.0, "smoothing": 0.3}
    assert o.viewer_options["topo"] == {"bands": None, "smoothing": 1.0}
    assert o.viewer_options["brain"] == {
        "surf": "inflated",
        "mode": "power",
        "freq_range": (8.0, 13.0),
        "smoothing": 0.3,
    }
    assert o.normalize is None
    assert o.track == {"artifact_rate": 100.0}
    assert o.senders == [] and o.outputs == []
    assert o.save == ["tsv"]


def test_groups_are_filled_in():
    osc, lsl = _OSC(), _LSL()
    o = _resolve(
        viewers="brain",
        viewer_options={"brain": {"surf": "flat"}},
        normalize={"warmup": 4},
        track={"snr": True, "artifact_rate": 80.0},
        outputs=[osc, lsl],
        save=("raw",),
    )
    assert o.viewers == ["brain"]
    assert o.viewer_options["brain"]["surf"] == "flat"
    assert o.viewer_options["brain"]["smoothing"] == 0.3
    assert o.normalize == {"warmup": 4, "alpha": 0.0}
    assert o.track == {"snr": (8.0, 13.0), "artifact_rate": 80.0}
    assert [(_unwrap(s), n) for s, n in o.senders] == [(osc, True), (lsl, False)]
    assert o.outputs == ["osc", "custom"]
    assert o.save == ["raw"]
    assert _resolve(normalize=True).normalize == {"warmup": 10, "alpha": 0.0}
    assert _resolve(track={}).track == {}
    assert _resolve(viewers=[], save=()).viewers == []


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (dict(viewers=["nf", "plot"]), "viewers must be among"),
        (dict(viewer_options={"brian": {}}), "unknown viewer"),
        (dict(viewer_options={"brain": {"surface": "flat"}}), "unknown option"),
        (dict(viewer_options={"raw": {"time_window": 5}}), "takes none"),
        (dict(normalize={"warmpu": 3}), "unknown option"),
        (dict(track={"snr_db": True}), "unknown measure"),
        (dict(save=("tsv", "fif")), "save must be among"),
        (dict(viewer_options={"psd": {"fmin": 40, "fmax": 30}}), "fmin"),
        (dict(viewer_options={"psd": {"band": (13, 8)}}), "band"),
        (dict(viewer_options={"psd": {"smoothing": 0}}), "smoothing"),
        (dict(viewer_options={"spectrogram": {"fmin": 40, "fmax": 30}}), "fmin"),
        (dict(viewer_options={"spectrogram": {"band": (13, 8)}}), "band"),
        (dict(viewer_options={"spectrogram": {"span": 45}}), "span"),
        (dict(viewer_options={"spectrogram": {"span": None}}), "span"),
        (dict(viewer_options={"operator": {"marks": "blink"}}), "marks"),
        (dict(viewer_options={"operator": {"marks": ["blink", ""]}}), "marks"),
        (dict(viewer_options={"operator": {"marks": [str(k) for k in range(10)]}}), "at most 9"),
    ],
)
def test_unknown_names_are_refused(kwargs, match):
    with pytest.raises(ValueError, match=match):
        _resolve(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [dict(outputs=[object()]), dict(normalize="zscore"), dict(viewer_options=["brain"])],
)
def test_wrong_types_are_refused(kwargs):
    with pytest.raises(TypeError):
        _resolve(**kwargs)


def test_an_unknown_keyword_is_a_type_error():
    with pytest.raises(TypeError, match="unexpected keyword"):
        _resolve(deprecated={"show_everything": True})


@pytest.mark.parametrize(
    "old, check",
    [
        ({"show_raw_signal": False}, lambda o: o.viewers == ["nf"]),
        ({"show_nf_signal": False, "show_raw_signal": False}, lambda o: o.viewers == []),
        ({"show_topo": True}, lambda o: o.viewers == ["nf", "raw", "topo"]),
        ({"show_brain_activation": True}, lambda o: "brain" in o.viewers),
        ({"show_connectivity": True}, lambda o: "connectivity" in o.viewers),
        ({"time_window": 10.0}, lambda o: o.viewer_options["nf"]["time_window"] == 10.0),
        ({"display_smoothing": 1.0}, lambda o: o.viewer_options["nf"]["smoothing"] == 1.0),
        (
            {"topo_bands": {"a": (8, 13)}},
            lambda o: o.viewer_options["topo"]["bands"] == {"a": (8, 13)},
        ),
        ({"topo_display_smoothing": 0.5}, lambda o: o.viewer_options["topo"]["smoothing"] == 0.5),
        ({"brain_surf": "pial"}, lambda o: o.viewer_options["brain"]["surf"] == "pial"),
        ({"brain_mode": "activation"}, lambda o: o.viewer_options["brain"]["mode"] == "activation"),
        ({"brain_freq_range": (4, 8)}, lambda o: o.viewer_options["brain"]["freq_range"] == (4, 8)),
        ({"brain_display_smoothing": 1.0}, lambda o: o.viewer_options["brain"]["smoothing"] == 1.0),
        ({"zscore_normalize": True}, lambda o: o.normalize == {"warmup": 10, "alpha": 0.0}),
        (
            {"zscore_normalize": True, "zscore_warmup": 3, "zscore_alpha": 0.1},
            lambda o: o.normalize == {"warmup": 3, "alpha": 0.1},
        ),
        ({"zscore_warmup": 3}, lambda o: o.normalize is None),
        ({"osc_sender": _OSC()}, lambda o: o.outputs == ["osc"]),
        ({"lsl_sender": _LSL(), "osc_sender": None}, lambda o: o.outputs == ["custom"]),
        ({"save_raw": True}, lambda o: o.save == ["tsv", "raw"]),
        ({"save_tsv": False}, lambda o: o.save == []),
        ({"track_artifact_rate": False}, lambda o: o.track == {}),
        ({"artifact_threshold_uv": 50.0}, lambda o: o.track == {"artifact_rate": 50.0}),
        ({"track_snr": True}, lambda o: o.track["snr"] == (8.0, 13.0)),
        ({"track_snr": True, "snr_frange": (4, 8)}, lambda o: o.track["snr"] == (4, 8)),
        ({"snr_frange": (4, 8)}, lambda o: "snr" not in o.track),  # ignored in 1.3 too
    ],
)
def test_old_names_map_onto_the_groups_with_a_warning(old, check):
    with pytest.warns(FutureWarning, match="removed in 1.5") as record:
        o = _resolve(deprecated=old)
    assert all(name in str(record[0].message) for name in old)
    assert check(o)


def test_old_names_apply_on_top_of_the_groups():
    with pytest.warns(FutureWarning):
        o = _resolve(
            viewers=["nf"],
            normalize={"warmup": 5},
            deprecated={"show_topo": True, "zscore_alpha": 0.2},
        )
    assert o.viewers == ["nf", "topo"]
    assert o.normalize == {"warmup": 5, "alpha": 0.2}


def test_a_threshold_given_the_old_way_is_not_lost():
    with pytest.warns(FutureWarning):
        o = _resolve(track={}, deprecated={"artifact_threshold_uv": 50.0})
    assert o.track == {"artifact_rate": 50.0}


def test_a_sender_given_twice_gets_each_window_once():
    lsl = _LSL()
    with pytest.warns(FutureWarning):
        o = _resolve(outputs=[lsl], deprecated={"lsl_sender": lsl})
    assert [s for s, _ in o.senders] == [lsl]


@pytest.mark.parametrize(
    "kwargs", [dict(viewer_options={"brain": "flat"}), dict(track=["snr"]), dict(track=True)]
)
def test_misshapen_groups_say_what_they_take(kwargs):
    with pytest.raises(TypeError, match="must be a dict"):
        _resolve(**kwargs)


def test_the_warning_names_the_caller_s_line():
    with pytest.warns(FutureWarning) as record:
        _resolve(deprecated={"show_topo": True})
    assert record[0].filename == __file__


@pytest.mark.parametrize(
    "track, expected",
    [
        ({"bad_channels": True}, {"bad_channels": {}}),
        ({"bad_windows": {"threshold": 2.5}}, {"bad_windows": {"threshold": 2.5}}),
        ({"bad_windows": False}, {}),
    ],
)
def test_the_detectors_take_true_or_their_parameters(track, expected):
    assert _resolve(track=track).track == expected


def test_the_detectors_refuse_anything_else():
    with pytest.raises(TypeError, match="True or a dict"):
        _resolve(track={"bad_windows": 3.0})


def test_an_output_with_only_push_is_sent_through_it_with_a_warning():
    """1.3 took any object with LSLSender's push()."""
    old = _PushOnly()
    with pytest.warns(FutureWarning, match="subclass mne_rt.FeedbackSender"):
        o = _resolve(outputs=[old])
    ((sender, osc_names),) = o.senders
    assert not osc_names and o.outputs == ["lsl"]
    sender.send_all(["a@x"], [1.0])
    assert old.sent == [(["a@x"], [1.0])]


def test_the_senders_are_sorted_by_the_names_they_send():
    from mne_rt.lsl_output import LSLSender
    from mne_rt.osc import OSCSender

    osc, lsl = OSCSender.__new__(OSCSender), LSLSender.__new__(LSLSender)  # nothing opened
    o = _resolve(outputs=[lsl, osc])
    assert o.senders == [(lsl, False), (osc, True)] and o.outputs == ["osc", "lsl"]


def test_an_output_that_sends_nothing_is_refused():
    with pytest.raises(TypeError, match="FeedbackSender .OSCSender, LSLSender or your own."):
        _resolve(outputs=[object()])


def test_a_feedback_sender_asks_for_address_safe_names():
    class _OwnOSC(FeedbackSender):
        address_safe_names = True

        def send_all(self, names, values):
            pass

    own = _OwnOSC()
    o = _resolve(outputs=[own])
    assert o.senders == [(own, True)] and o.outputs == ["osc"]


def test_an_lsl_sender_overriding_push_is_still_sent_through_it(monkeypatch):
    """1.3's record_main called push(); a subclass's override still runs, warned."""
    from mne_rt.lsl_output import LSLSender

    class _Logged(LSLSender):
        def __init__(self):
            self.sent = []

        def push(self, names, values):
            self.sent.append(list(values))
            super().push(names, values)

    monkeypatch.setattr(LSLSender, "send_all", lambda self, names, values: None)  # no outlet
    old = _Logged()
    with pytest.warns(FutureWarning, match="override send_all"):
        o = _resolve(outputs=[old])
    ((sender, osc_names),) = o.senders
    assert not osc_names and o.outputs == ["lsl"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # warned once above, never per window
        sender.send_all(["a"], [1.0])
    assert old.sent == [[1.0]]


def test_a_feedback_sender_without_send_all_is_refused():
    class _OnlySend(FeedbackSender):
        def send(self, modality, value):
            pass

    with pytest.raises(TypeError, match="does not implement send_all"):
        _resolve(outputs=[_OnlySend()])


def test_a_mock_of_a_sender_is_sent_as_the_class_was_in_1_3():
    """Mock(spec=...) objects pass isinstance, but their type has no method:
    OSC's gets address-safe names, LSL's is driven through push(), warned."""
    from unittest.mock import MagicMock

    from mne_rt.lsl_output import LSLSender
    from mne_rt.osc import OSCSender

    osc = MagicMock(spec=OSCSender)
    o = _resolve(outputs=[osc])
    assert o.senders == [(osc, True)] and o.outputs == ["osc"]

    lsl = MagicMock(spec=LSLSender)
    with pytest.warns(FutureWarning, match="stand-in for LSLSender"):
        o = _resolve(outputs=[lsl])
    ((sender, osc_names),) = o.senders
    assert not osc_names and o.outputs == ["lsl"]
    sender.send_all(["a@x"], [1.0])
    lsl.push.assert_called_once_with(["a@x"], [1.0])


def test_the_warnings_point_at_the_caller():
    with pytest.warns(FutureWarning, match="push") as record:
        _resolve(outputs=[_PushOnly()])
    assert record[0].filename == __file__


@pytest.mark.parametrize("how", ["class", "instance"])
def test_a_patched_push_is_still_what_record_main_calls(how, monkeypatch):
    """1.3 sent each window through push(), so a test's patch of it saw them."""
    from unittest.mock import MagicMock

    from mne_rt.lsl_output import LSLSender

    sender = LSLSender.__new__(LSLSender)  # nothing opened
    patched = MagicMock()
    if how == "class":
        monkeypatch.setattr(LSLSender, "push", patched)
    else:
        sender.push = patched
    with pytest.warns(FutureWarning, match="override send_all"):
        o = _resolve(outputs=[sender])
    ((wrapped, _),) = o.senders
    wrapped.send_all(["a"], [1.0])
    assert patched.call_count == 1


def test_a_1_3_send_all_built_on_push_does_not_recurse(monkeypatch):
    """LSLSender.push sends through LSLSender's own send_all, not a subclass's."""
    from mne_rt.lsl_output import LSLSender

    sent = []
    monkeypatch.setattr(LSLSender, "send_all", lambda self, n, v: sent.append(list(v)))

    class _PerValue(LSLSender):
        def __init__(self):
            pass

        def send_all(self, names, values):  # 1.3: a helper on push()
            for n, v in zip(names, values):
                self.push([n], [v])

    with pytest.warns(FutureWarning):
        _PerValue().send_all(["a", "b"], [1.0, 2.0])
    assert sent == [[1.0], [2.0]]

    class _PerValueToo(_PerValue):
        def send_all(self, names, values):  # ... or on push_value()
            for n, v in zip(names, values):
                self.push_value(n, v)

    with pytest.warns(FutureWarning):
        _PerValueToo().send_all(["c"], [3.0])
    assert sent[-1] == [3.0]


def test_a_send_all_set_on_the_instance_is_accepted():
    from mne_rt import FeedbackSender

    sender = FeedbackSender()
    sender.send_all = lambda names, values: None
    o = _resolve(outputs=[sender])
    assert o.senders == [(sender, False)]
