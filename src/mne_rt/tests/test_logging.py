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


def test_verbose_sets_level_for_call_duration():
    logger.setLevel(logging.WARNING)
    levels_seen = []

    @verbose
    def func(verbose=None):
        levels_seen.append(logger.level)

    func(verbose="DEBUG")
    assert levels_seen == [logging.DEBUG]
    # Restored after the call
    assert logger.level == logging.WARNING


def test_verbose_none_leaves_level_unchanged():
    logger.setLevel(logging.ERROR)

    @verbose
    def func(verbose=None):
        return logger.level

    level_inside = func(verbose=None)
    assert level_inside == logging.ERROR
    assert logger.level == logging.ERROR


def test_verbose_positional_argument():
    levels_seen = []

    @verbose
    def func(a, verbose=None):
        levels_seen.append(logger.level)
        return a

    result = func(42, "INFO")
    assert result == 42
    assert levels_seen == [logging.INFO]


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
