"""Tests for TransferProtocol."""

from __future__ import annotations

import json

import numpy as np
import pytest

from mne_rt.protocols import TransferProtocol

# TransferProtocol


@pytest.fixture()
def beh_json(tmp_path):
    """Write a minimal MNE-RT beh JSON and return its path."""
    data = {
        "meta": {"modalities": ["sensor_power"]},
        "data": {"sensor_power": [0.1, 0.2, 0.3, 0.4, 0.5]},
    }
    path = tmp_path / "beh.json"
    path.write_text(json.dumps(data))
    return path


def _prior_json(tmp_path, values, modality="x"):
    """Write a prior-session JSON file with one modality and return its path."""
    path = tmp_path / "prior_beh.json"
    path.write_text(json.dumps({"data": {modality: list(values)}}))
    return path


class TestTransferProtocol:
    def test_loads_prior(self, beh_json):
        p = TransferProtocol(fname=beh_json, modality="sensor_power")
        assert p.n_prior == 5
        assert p.prior_mean == pytest.approx(np.mean([0.1, 0.2, 0.3, 0.4, 0.5]))
        assert p.prior_std > 0

    def test_missing_file_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            TransferProtocol(fname=tmp_path / "nonexistent.json", modality="x")

    def test_missing_modality_raises(self, beh_json):
        with pytest.raises(KeyError):
            TransferProtocol(fname=beh_json, modality="no_such_modality")

    def test_evaluate_uses_prior(self, beh_json):
        p = TransferProtocol(fname=beh_json, modality="sensor_power", zscore_threshold=0.5)
        # Prior mean ~0.3; a very high value should produce a reward
        crossed, mag = p.evaluate(100.0)
        assert crossed
        assert mag > 0

    def test_low_value_not_crossed(self, beh_json):
        p = TransferProtocol(
            fname=beh_json, modality="sensor_power", direction="up", zscore_threshold=0.5
        )
        crossed, mag = p.evaluate(-100.0)
        assert not crossed
        assert mag == 0.0

    def test_direction_down(self, beh_json):
        p = TransferProtocol(
            fname=beh_json, modality="sensor_power", direction="down", zscore_threshold=0.5
        )
        crossed, mag = p.evaluate(-100.0)
        assert crossed

    def test_reset_restores_prior(self, beh_json):
        p = TransferProtocol(fname=beh_json, modality="sensor_power")
        for _ in range(10):
            p.evaluate(1.0)
        p.reset()
        assert p.mean_ == pytest.approx(p.prior_mean, rel=1e-6)

    def test_invalid_direction(self, beh_json):
        with pytest.raises(ValueError, match="direction"):
            TransferProtocol(fname=beh_json, modality="sensor_power", direction="sideways")

    def test_current_threshold_defined_before_any_evaluation(self, beh_json):
        # Unlike ZScoreProtocol, no warmup is needed — prior stats seed it.
        p = TransferProtocol(fname=beh_json, modality="sensor_power", zscore_threshold=0.5)
        expected = p.mean_ + 0.5 * p.std_
        assert p.current_threshold == pytest.approx(expected)

    def test_current_threshold_direction_down(self, beh_json):
        p = TransferProtocol(
            fname=beh_json, modality="sensor_power", direction="down", zscore_threshold=0.5
        )
        expected = p.mean_ - 0.5 * p.std_
        assert p.current_threshold == pytest.approx(expected)

    def test_repr(self, beh_json):
        p = TransferProtocol(fname=beh_json, modality="sensor_power")
        assert "TransferProtocol" in repr(p)

    def test_n_evaluated_increments(self, beh_json):
        p = TransferProtocol(fname=beh_json, modality="sensor_power")
        for _ in range(5):
            p.evaluate(0.3)
        assert p.n_evaluated == 5

    @pytest.mark.parametrize("adapt_rate", [0.0, 1e-12, 1e-10, 1e-6])
    def test_small_adapt_rate_stays_continuous_with_frozen_prior(self, tmp_path, adapt_rate):
        """Issue #179: tiny adapt_rate must not collapse the variance."""
        path = _prior_json(tmp_path, [-1.0, 1.0])
        p = TransferProtocol(path, "x", adapt_rate=adapt_rate)
        crossed, magnitude = p.evaluate(0.6)
        assert p.std_**2 == pytest.approx(2.0, rel=1e-5)
        assert p.zscore == pytest.approx(0.6 / np.sqrt(2.0), rel=1e-5)
        assert not crossed
        assert magnitude == 0.0

    def test_weighted_welford_matches_direct_weighted_statistics(self, tmp_path):
        """Mean and variance match explicit weights: 1 per prior, 0.25 per new value."""
        prior = [-1.0, 1.0]
        path = _prior_json(tmp_path, prior)
        p = TransferProtocol(path, "x", adapt_rate=0.25)
        values = []
        for value in (0.5, -0.2, 1.4):
            p.evaluate(value)
            values.append(value)
            samples = prior + values
            weights = [1.0, 1.0] + [0.25] * len(values)
            total = sum(weights)
            expected_mean = sum(w * x for w, x in zip(weights, samples)) / total
            expected_var = sum(w * (x - expected_mean) ** 2 for w, x in zip(weights, samples)) / (
                total - 1.0
            )
            assert p.mean_ == pytest.approx(expected_mean, rel=1e-10)
            assert p.std_**2 == pytest.approx(expected_var, rel=1e-10)

    def test_long_stream_converges_to_session_distribution(self, tmp_path):
        path = _prior_json(tmp_path, [-1.0, 1.0])
        p = TransferProtocol(path, "x", adapt_rate=0.1)
        for i in range(2500):
            p.evaluate(5.0 + 2.0 * (-1) ** i)
        assert p.mean_ == pytest.approx(5.0, abs=0.1)
        assert p.std_ == pytest.approx(2.0, abs=0.1)

    def test_zero_adapt_rate_stays_frozen(self, tmp_path):
        path = _prior_json(tmp_path, [-1.0, 1.0])
        p = TransferProtocol(path, "x", adapt_rate=0.0)
        for value in (0.6, -0.3, 10.0):
            p.evaluate(value)
            assert p.mean_ == pytest.approx(p.prior_mean, rel=1e-12)
            assert p.std_ == pytest.approx(p.prior_std, rel=1e-12)

    def test_reset_restores_weighted_state(self, tmp_path):
        path = _prior_json(tmp_path, [-1.0, 1.0])
        p = TransferProtocol(path, "x", adapt_rate=0.25)
        for value in (0.5, -0.2, 1.4):
            p.evaluate(value)
        p.reset()
        assert p.mean_ == pytest.approx(p.prior_mean, rel=1e-12)
        assert p.std_ == pytest.approx(p.prior_std, rel=1e-12)
        assert p.n_evaluated == 0
        fresh = TransferProtocol(path, "x", adapt_rate=0.25)
        assert p.evaluate(0.7) == fresh.evaluate(0.7)
        assert p.mean_ == pytest.approx(fresh.mean_, rel=1e-12)
        assert p.std_ == pytest.approx(fresh.std_, rel=1e-12)
        assert p.zscore == pytest.approx(fresh.zscore, rel=1e-12)
