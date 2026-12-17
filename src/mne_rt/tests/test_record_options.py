"""record_main's grouped options, and 1.3's parameters mapped onto them."""

import pytest

from mne_rt._record_options import resolve


def _resolve(deprecated=None, **kwargs):
    args = dict(
        viewers=None, viewer_options=None, normalize=False, track=None, outputs=None, save=None
    )
    args.update(kwargs)
    return resolve(**args, deprecated=deprecated or {})


class _OSC:
    def send_all(self, names, values):
        pass


class _LSL:
    def push(self, names, values):
        pass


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
    assert o.osc == [] and o.lsl == []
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
    assert o.osc == [osc] and o.lsl == [lsl]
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
        ({"osc_sender": _OSC()}, lambda o: len(o.osc) == 1),
        ({"lsl_sender": _LSL(), "osc_sender": None}, lambda o: len(o.lsl) == 1 and o.osc == []),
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
    assert o.lsl == [lsl]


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
