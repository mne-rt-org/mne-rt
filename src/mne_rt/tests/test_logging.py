"""Tests for mne_rt._logging (verbosity utilities)."""

from __future__ import annotations

import logging

import pytest

from mne_rt._logging import logger, set_log_level, verbose

# set_log_level


@pytest.fixture(autouse=True)
def _restore_log_level():
    """Prevent tests from leaking their log-level change to other tests."""
    old_level = logger.level
    yield
    logger.setLevel(old_level)


def test_set_log_level_none_is_noop():
    logger.setLevel(logging.WARNING)
    set_log_level(None)
    assert logger.level == logging.WARNING


@pytest.mark.parametrize(
    "value, expected",
    [
        ("DEBUG", logging.DEBUG),
        ("INFO", logging.INFO),
        ("WARNING", logging.WARNING),
        ("ERROR", logging.ERROR),
        ("CRITICAL", logging.CRITICAL),
        ("debug", logging.DEBUG),  # any case
        (True, logging.INFO),
        (False, logging.WARNING),
        (logging.ERROR, logging.ERROR),  # an int level
    ],
)
def test_set_log_level_levels(value, expected):
    # From another level: the logger starts at WARNING, so a no-op would pass.
    logger.setLevel(logging.ERROR if expected != logging.ERROR else logging.DEBUG)
    set_log_level(value)
    assert logger.level == expected


def test_set_log_level_invalid_raises():
    with pytest.raises(ValueError, match="verbose must be"):
        set_log_level("not_a_level")


# verbose decorator


@pytest.mark.parametrize(
    "call, inside",
    [
        pytest.param(lambda f: f(1, verbose="DEBUG"), logging.DEBUG, id="keyword"),
        pytest.param(lambda f: f(1, "INFO"), logging.INFO, id="positional"),
        pytest.param(lambda f: f(1, verbose=None), logging.ERROR, id="none_leaves_it"),
    ],
)
def test_verbose_sets_the_level_for_the_call_only(call, inside):
    logger.setLevel(logging.ERROR)

    @verbose
    def func(a, verbose=None):
        return a, logger.level

    assert call(func) == (1, inside)
    assert logger.level == logging.ERROR


def test_verbose_restores_level_after_exception():
    logger.setLevel(logging.WARNING)

    @verbose
    def func(verbose=None):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError):
        func(verbose="DEBUG")
    assert logger.level == logging.WARNING


def test_verbose_preserves_wrapped_metadata():
    @verbose
    def my_func(verbose=None):
        """Docstring."""

    assert my_func.__name__ == "my_func"
    assert my_func.__doc__ == "Docstring."


@pytest.mark.parametrize("v", ["DEBUG", "ERROR", False])
def test_verbose_restores_mne_s_level_too(v):
    """set_log_level sets MNE's level as well, and the decorator restored only
    MNE-RT's: one call with verbose= changed MNE's level for the whole process."""

    @verbose
    def f(verbose=None):
        return logging.getLogger("mne").level

    mne_logger = logging.getLogger("mne")
    before = mne_logger.level
    try:
        mne_logger.setLevel(logging.INFO)
        during = f(verbose=v)
        assert mne_logger.level == logging.INFO
        assert during != logging.INFO  # set for the call
    finally:
        mne_logger.setLevel(before)
