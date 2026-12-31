"""What mne_rt.tools still answers for the names that went elsewhere, until 1.6."""

import importlib

import pytest

from mne_rt import io, preprocessing
from mne_rt.tools._moved import IO, PREPROCESSING, TOOLS, TOOLS_MODULES


@pytest.mark.parametrize("name, module", sorted(PREPROCESSING.items()))
def test_old_names_warn_and_give_the_same_class(name, module):
    """From the package and from the old module: the class itself, so
    isinstance and saved objects still work, with a warning at the caller."""
    import mne_rt.tools

    new = getattr(preprocessing, name)
    with pytest.warns(FutureWarning, match=f"mne_rt.preprocessing.{name}") as rec:
        assert getattr(mne_rt.tools, name) is new
    assert rec[0].filename == __file__
    old_module = importlib.import_module(f"mne_rt.tools.{module}")
    with pytest.warns(FutureWarning, match=f"mne_rt.preprocessing.{module}.{name}"):
        assert getattr(old_module, name) is new


def test_other_names_are_still_missing():
    import mne_rt.tools

    with pytest.raises(AttributeError, match="no attribute 'NotAClass'"):
        mne_rt.tools.NotAClass  # noqa: B018


@pytest.mark.parametrize("module", ["mne_rt.tools", "mne_rt.tools.asr"])
def test_a_star_import_still_brings_the_classes_with_a_warning(module):
    """A module __getattr__ is not asked by a star import without __all__:
    the classes would be gone, silently."""
    ns = {}
    with pytest.warns(FutureWarning, match="mne_rt.preprocessing"):
        exec(f"from {module} import *", ns)
    assert ns["ASRDenoiser"] is preprocessing.ASRDenoiser


def test_asking_for_a_missing_name_does_not_warn():
    """hasattr only catches AttributeError: a warning first, raised as an error
    under -W error, broke it for names that were never there."""
    import warnings

    old = importlib.import_module("mne_rt.tools.asr")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not hasattr(old, "_not_there")
    assert "ASRDenoiser" in dir(old)


def test_old_modules_are_attributes_of_tools_without_importing_them():
    """They were imported by the package: ``mne_rt.tools.asr.X`` worked
    after ``import mne_rt``, and must until 1.6."""
    import subprocess
    import sys

    code = (
        "import warnings, mne_rt\n"
        "warnings.simplefilter('ignore')\n"
        "assert mne_rt.tools.asr.ASRDenoiser is mne_rt.preprocessing.ASRDenoiser\n"
        "ns = {}\n"
        "exec('from mne_rt.tools import *', ns)\n"
        "assert ns['orica'].ORICA is mne_rt.preprocessing.ORICA\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("name, module", sorted(IO.items()))
def test_old_io_names_warn_and_give_the_same_function(name, module):
    import mne_rt.tools

    new = getattr(io, name)
    with pytest.warns(FutureWarning, match=f"mne_rt.io.{name}, as MNE keeps file I/O"):
        assert getattr(mne_rt.tools, name) is new
    with pytest.warns(FutureWarning, match=f"mne_rt.io.{module}.{name}"):
        assert importlib.import_module("mne_rt.tools.bids_io").save_as_bids is new


@pytest.mark.parametrize(
    "name, says",
    [
        (
            "compute_bandpower",
            "internal to MNE-RT now. For band power offline, use mne.time_frequency",
        ),
        ("timed", "internal to MNE-RT now"),
        ("welch", "import it from scipy.signal instead"),
        ("make_forward_solution", "import it from mne instead"),
        ("np", "import numpy instead"),
        ("create_blink_template", "internal to MNE-RT now"),  # not a private path
    ],
)
def test_the_old_helpers_and_re_exports_say_where_they_are(name, says):
    """The helpers went private; the names tools.py imported from other
    packages were re-exported by accident and are theirs."""
    import mne_rt.tools

    with pytest.warns(FutureWarning, match=says):
        value = getattr(mne_rt.tools, name)
    expected = (
        importlib.import_module(TOOLS_MODULES[name])
        if name in TOOLS_MODULES
        else getattr(importlib.import_module(TOOLS[name]), name)
    )
    assert value is expected


@pytest.mark.parametrize(
    "module, name, says",
    [
        ("mne_rt.tools.tools", "compute_bandpower", "internal to MNE-RT now"),
        ("mne_rt.tools.tools", "np", "import numpy instead"),
        ("mne_rt.tools.microstates", "backfit", "internal to MNE-RT now"),
    ],
)
def test_the_old_helper_modules_still_answer(module, name, says):
    old = importlib.import_module(module)
    with pytest.warns(FutureWarning, match=says):
        assert getattr(old, name) is not None
    assert name in dir(old)
    with pytest.raises(AttributeError):
        old.not_there  # noqa: B018


@pytest.mark.parametrize("module", ["mne_rt.tools", "mne_rt.tools.tools"])
def test_star_import_leaves_out_a_pyunlocbox_that_cannot_be_imported(module, monkeypatch):
    """A broken pyunlocbox only turns sensor_graph's fallback off, as before."""
    import mne_rt._graph

    old = importlib.import_module(module)
    assert "functions" in old.__all__ or not mne_rt._graph._pyunlocbox_available
    monkeypatch.setattr(mne_rt._graph, "_pyunlocbox_available", False)
    assert "functions" not in old.__all__
    ns = {}
    with pytest.warns(FutureWarning):
        exec(f"from {module} import *", ns)
    assert "np" in ns and "compute_bandpower" in ns
    assert not hasattr(old, "functions")  # unbound, as when it was imported here
