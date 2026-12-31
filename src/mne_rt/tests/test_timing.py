"""Tests for mne_rt._timing."""

import pytest

from mne_rt._timing import timed

# timed


def test_timed_returns_value_and_elapsed():
    @timed
    def add(a, b):
        return a + b

    value, elapsed = add(2, 3)
    assert value == 5
    assert elapsed >= 0.0


def test_timed_preserves_exceptions():
    @timed
    def boom():
        raise ValueError("nope")

    with pytest.raises(ValueError, match="nope"):
        boom()
