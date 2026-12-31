"""Tests for mne_rt._params, the deprecated config_file= reader."""

import pytest

from mne_rt._params import get_params

# get_params


@pytest.fixture()
def config_file():
    return None  # MNE-RT's defaults


_SP = "sensor_power"


@pytest.mark.parametrize(
    "name, overrides, frange, method",
    [
        pytest.param(_SP, {}, [8, 13], "welch", id="defaults"),
        pytest.param(_SP, None, [8, 13], "welch", id="none"),
        pytest.param(_SP, {"frange": [10, 12]}, [10, 12], "welch", id="flat"),
        pytest.param(_SP, {_SP: {"frange": [10, 12]}}, [10, 12], "welch", id="nested"),
        pytest.param(_SP, {"method": "multitaper"}, [8, 13], "multitaper", id="scalar_replaced"),
        pytest.param(
            _SP,
            {"erd_ers": {"frange": [1, 2]}, _SP: {"frange": [10, 12]}},
            [10, 12],
            "welch",
            id="other_modality_ignored",
        ),
        pytest.param(_SP, {"erd_ers": {"frange": [1, 2]}}, [8, 13], "welch", id="absent"),
        # An '@' key alone must not make the dict look like the flat form.
        pytest.param(_SP, {"hjorth@x": {"frange": [1, 2]}}, [8, 13], "welch", id="instance_key"),
        pytest.param(f"{_SP}@alpha", {}, [8, 13], "welch", id="instance_defaults"),
        pytest.param(
            f"{_SP}@theta",
            {_SP: {"method": "multitaper"}},
            [8, 13],
            "multitaper",
            id="base_entry_applies_to_instances",
        ),
        pytest.param(
            f"{_SP}@alpha",
            {_SP: {"frange": [1, 2], "method": "multitaper"}, f"{_SP}@alpha": {"frange": [8, 13]}},
            [8, 13],
            "multitaper",
            id="instance_beats_base",
        ),
        pytest.param(
            f"{_SP}@theta",
            {f"{_SP}@alpha": {"frange": [8, 13]}, f"{_SP}@theta": {"frange": [4, 8]}},
            [4, 8],
            "welch",
            id="instances_are_independent",
        ),
    ],
)
def test_get_params_merges_overrides(config_file, name, overrides, frange, method):
    params = get_params(config_file, name, overrides)
    assert (params["frange"], params["method"]) == (frange, method)


@pytest.mark.parametrize(
    "name, overrides, instance, match",
    [
        pytest.param("not_a_modality", {}, None, "Unknown modality", id="modality"),
        pytest.param("not_a_modality@alpha", {}, None, "Unknown modality", id="base"),
        pytest.param(_SP, {"not_a_param": {}}, None, "Unknown parameter", id="parameter"),
        pytest.param(
            f"{_SP}@alpha", {f"{_SP}@alpha": {"nope": 1}}, None, f"{_SP}@alpha", id="in_instance"
        ),
        pytest.param(_SP, {}, "hjorth@alpha", "not an instance of", id="instance_of_another"),
    ],
)
def test_get_params_refuses(config_file, name, overrides, instance, match):
    with pytest.raises(ValueError, match=match):
        get_params(config_file, name, overrides, instance=instance)


def test_get_params_does_not_mutate_config_between_calls(config_file):
    params1 = get_params(config_file, _SP, {})
    params1["frange"][0] = 999
    assert get_params(config_file, _SP, {})["frange"] == [8, 13]


def test_get_params_instance_kwarg_matches_inline_form(config_file):
    """Passing the base plus instance= is how record_main avoids re-splitting."""
    overrides = {f"{_SP}@alpha": {"frange": [10, 12]}}
    inline = get_params(config_file, f"{_SP}@alpha", overrides)
    split = get_params(config_file, _SP, overrides, instance=f"{_SP}@alpha")
    assert inline == split == {**inline, "frange": [10, 12]}


def test_get_params_reads_a_deprecated_config_file(tmp_path):
    """A YAML file's entries replace the defaults of the modalities it lists."""
    path = tmp_path / "config.yml"
    path.write_text("NF_modality:\n  sensor_power:\n    frange: [4, 8]\n", encoding="utf-8")
    with pytest.warns(FutureWarning, match="config_file"):
        assert get_params(str(path), _SP, None) == {"frange": [4, 8]}
    with pytest.warns(FutureWarning, match="config_file"):
        assert get_params(str(path), "band_ratio", None)["frange_2"] == [4, 8]


@pytest.mark.parametrize("text", ["", "sensor_power:\n  frange: [4, 8]\n", "NF_modality: 3\n"])
def test_get_params_refuses_a_config_file_without_nf_modality(tmp_path, text):
    """Entries outside `NF_modality` would otherwise be ignored without a word."""
    path = tmp_path / "config.yml"
    path.write_text(text, encoding="utf-8")
    with pytest.warns(FutureWarning), pytest.raises(ValueError, match="NF_modality"):
        get_params(str(path), _SP, None)
