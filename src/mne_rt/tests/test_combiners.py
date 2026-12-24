"""Tests for mne_rt.combiners — all four concrete FeatureCombiner subclasses."""

from __future__ import annotations

import math

import pytest

from mne_rt.combiners import (
    FeatureCombiner,
    GeometricMeanCombiner,
    LearnedCombiner,
    WeightedSumCombiner,
    ZScoredNormCombiner,
)

VALS = {"sensor_power": 2.0, "laterality": 0.5, "connectivity_ratio": 1.0}


# FeatureCombiner base class


class TestFeatureCombiner:
    def test_abstract_combine_raises(self):
        c = FeatureCombiner(features=["sensor_power"])
        with pytest.raises(NotImplementedError):
            c.combine(VALS)

    def test_repr_with_features(self):
        c = FeatureCombiner(features=["a", "b"])
        assert "a" in repr(c)

    def test_repr_without_features(self):
        c = FeatureCombiner()
        assert "any" in repr(c)


# WeightedSumCombiner


class TestWeightedSumCombiner:
    @pytest.mark.parametrize(
        "weights, values, expected",
        [
            pytest.param({"a": 1.0, "b": 1.0}, {"a": 3.0, "b": 1.0}, 2.0, id="equal_is_mean"),
            pytest.param({"a": 0.6, "b": 0.4}, {"a": 1.0, "b": 1.0}, 1.0, id="normalised"),
            pytest.param({"a": 3.0, "b": 1.0}, {"a": 2.0, "b": 0.0}, 1.5, id="asymmetric"),
            pytest.param({"a": 1.0, "b": 1.0}, {"a": 4.0}, 4.0, id="missing_skipped"),
        ],
    )
    def test_weighted_mean(self, weights, values, expected):
        """Σ wᵢ xᵢ / Σ wᵢ over the features present."""
        assert math.isclose(WeightedSumCombiner(weights=weights).combine(values), expected)

    def test_all_missing_returns_zero_with_warning(self):
        c = WeightedSumCombiner(weights={"x": 1.0, "y": 1.0})
        with pytest.warns(RuntimeWarning):
            result = c.combine({"a": 1.0})
        assert result == 0.0

    def test_negative_weight(self):
        c = WeightedSumCombiner(weights={"a": 1.0, "b": -1.0})
        # Σwᵢ = 0 when weights cancel — check that we don't crash
        # (a=1, b=-1 → total_weight = 0 → warn + return 0)
        with pytest.warns(RuntimeWarning):
            result = c.combine({"a": 3.0, "b": 3.0})
        assert result == 0.0

    def test_features_attribute_matches_weights_keys(self):
        w = {"p": 0.5, "q": 0.5}
        c = WeightedSumCombiner(weights=w)
        assert set(c.features) == set(w.keys())


# GeometricMeanCombiner


class TestGeometricMeanCombiner:
    def test_equal_features_geomean(self):
        c = GeometricMeanCombiner(features=["a", "b", "c"])
        result = c.combine({"a": 2.0, "b": 8.0, "c": 1.0})
        expected = (2.0 * 8.0 * 1.0) ** (1 / 3)
        assert math.isclose(result, expected, rel_tol=1e-9)

    def test_single_feature_returns_value(self):
        c = GeometricMeanCombiner(features=["a"])
        result = c.combine({"a": 5.0})
        assert math.isclose(result, 5.0)

    def test_weighted_exponents(self):
        c = GeometricMeanCombiner(
            features=["a", "b"],
            weights={"a": 2.0, "b": 1.0},
        )
        result = c.combine({"a": 4.0, "b": 1.0})
        # exp((2*log4 + 1*log1) / 3) = exp(2*log4/3) = 4^(2/3)
        expected = 4.0 ** (2 / 3)
        assert math.isclose(result, expected, rel_tol=1e-9)

    def test_negative_input_clipped_to_floor(self):
        c = GeometricMeanCombiner(features=["a"], floor=1e-9)
        result = c.combine({"a": -5.0})
        assert math.isfinite(result) and result > 0

    def test_zero_input_clipped_to_floor(self):
        c = GeometricMeanCombiner(features=["a"], floor=1e-9)
        result = c.combine({"a": 0.0})
        assert math.isfinite(result)

    def test_missing_feature_skipped(self):
        c = GeometricMeanCombiner(features=["a", "b"])
        result = c.combine({"a": 4.0})  # b missing → only a used
        assert math.isclose(result, 4.0)


# ZScoredNormCombiner


class TestZScoredNormCombiner:
    def _warmed_up_combiner(self, features, warmup=5, baseline=1.0):
        """Return a combiner that has already completed warmup.

        The warmup samples must have real spread: a constant baseline has no
        standard deviation, so every later value standardises to 0.0.
        """
        c = ZScoredNormCombiner(features=features, warmup=warmup)
        for i in range(warmup):
            offset = 0.1 * (1 if i % 2 else -1)
            c.combine({f: baseline + offset for f in features})
        return c

    def test_returns_zero_during_warmup(self):
        c = ZScoredNormCombiner(features=["a", "b"], warmup=10)
        for _ in range(9):
            assert c.combine({"a": 1.0, "b": 2.0}) == 0.0

    def test_ready_tracks_warmup_and_reset(self):
        """record_main needs readiness, not a guess from a computed 0.0."""
        c = ZScoredNormCombiner(features=["a"], warmup=3)
        assert not c.ready
        c.combine({"a": 1.0})
        c.combine({"a": 2.0})
        assert not c.ready
        c.combine({"a": 3.0})
        assert c.ready
        c.reset()
        assert not c.ready

    def test_baseline_value_near_zero(self):
        """At-baseline input → all z-scores ≈ 0 → norm ≈ 0."""
        c = self._warmed_up_combiner(["a", "b"], warmup=20, baseline=5.0)
        result = c.combine({"a": 5.0, "b": 5.0})
        assert abs(result) < 0.1

    def test_normalised_by_sqrt_n(self):
        """Equal unit z-scores across n features → mixed == 1.0."""
        c = ZScoredNormCombiner(features=["a", "b", "c"], warmup=4)
        # Warmup data with *sample* std (ddof=1) of exactly 1.0 about mean 0:
        # for [-a, a, -a, a] the sample variance is 4a^2/3, so a = sqrt(3)/2.
        samples = [-0.8660254, 0.8660254, -0.8660254, 0.8660254]
        for s in samples:
            c.combine({"a": s, "b": s, "c": s})
        # Now feed exactly mean + 1 std for each feature
        result = c.combine({"a": 1.0, "b": 1.0, "c": 1.0})
        # z_i = 1 for all three → ‖z‖/√3 = √3/√3 = 1
        assert math.isclose(result, 1.0, rel_tol=0.05)

    def test_reset_restarts_warmup(self):
        c = self._warmed_up_combiner(["a"], warmup=5)
        result_before = c.combine({"a": 999.0})
        assert result_before > 0.0
        c.reset()
        result_after = c.combine({"a": 999.0})
        assert result_after == 0.0  # warmup restarted

    def test_missing_feature_skipped_post_warmup(self):
        c = self._warmed_up_combiner(["a", "b"], warmup=5)
        result = c.combine({"a": 999.0})  # b missing
        assert math.isfinite(result)


# LearnedCombiner


class _ConstantEstimator:
    """Stub estimator that always predicts a fixed constant."""

    def __init__(self, value: float):
        self._value = value

    def predict(self, X):
        import numpy as np

        return np.full(X.shape[0], self._value)


class _SumEstimator:
    """Stub estimator that returns the sum of its input features."""

    def predict(self, X):
        import numpy as np

        return X.sum(axis=1)


class TestLearnedCombiner:
    def test_constant_estimator(self):
        c = LearnedCombiner(features=["a", "b"], estimator=_ConstantEstimator(42.0))
        result = c.combine({"a": 1.0, "b": 2.0})
        assert math.isclose(result, 42.0)

    def test_sum_estimator(self):
        c = LearnedCombiner(features=["a", "b"], estimator=_SumEstimator())
        result = c.combine({"a": 3.0, "b": 4.0})
        assert math.isclose(result, 7.0)

    def test_missing_feature_filled_with_zero(self):
        c = LearnedCombiner(features=["a", "b"], estimator=_SumEstimator())
        result = c.combine({"a": 5.0})  # b missing → filled with 0.0
        assert math.isclose(result, 5.0)

    def test_feature_order_respected(self):
        """Ensure feature vector is built in the declared order."""

        class _FirstFeatureEstimator:
            def predict(self, X):
                import numpy as np

                return X[:, 0]  # always returns first feature only

        c = LearnedCombiner(features=["target", "noise"], estimator=_FirstFeatureEstimator())
        result = c.combine({"target": 7.0, "noise": 99.0})
        assert math.isclose(result, 7.0)

    def test_returns_scalar_float(self):
        c = LearnedCombiner(features=["a"], estimator=_ConstantEstimator(3.14))
        result = c.combine({"a": 0.0})
        assert isinstance(result, float)


# Scale-free standardisation


@pytest.mark.parametrize("k", [1e-24, 1e-14, 1.0, 1e6])
def test_zscored_norm_combiner_is_scale_invariant(k):
    """Scaling every feature by k must leave the combined value unchanged.

    It normalises each feature internally, and is the combiner record_main
    recommends for mixing features of different scale — so an absolute std
    floor inside it defeated the one job it has.
    """
    samples = [1.0, 2.0, 3.0, 4.0, 5.0]

    def run(scale):
        c = ZScoredNormCombiner(features=["a", "b"], warmup=len(samples))
        for s in samples:
            c.combine({"a": s * scale, "b": (s + 1) * scale})
        return c.combine({"a": 6.0 * scale, "b": 7.0 * scale})

    assert run(k) == pytest.approx(run(1.0), rel=1e-9)


def test_zscored_norm_combiner_keeps_native_scale_features():
    """A band-power-scale feature must produce an O(1) normalised value."""
    c = ZScoredNormCombiner(features=["a"], warmup=5)
    for s in [1.0, 2.0, 3.0, 4.0, 5.0]:
        c.combine({"a": s * 1e-13})
    result = c.combine({"a": 8.0e-13})
    assert 1.0 < result < 10.0  # ~1e-4 under the old 1e-9 floor


def test_geometric_mean_keeps_small_positive_values():
    """Every band-power input used to clip to the floor, giving a constant."""
    c = GeometricMeanCombiner(features=["a", "b"])
    low = c.combine({"a": 1e-14, "b": 4e-14})
    high = c.combine({"a": 4e-14, "b": 16e-14})
    assert low == pytest.approx(2e-14, rel=1e-9)  # sqrt(1e-14 * 4e-14)
    assert high == pytest.approx(4 * low, rel=1e-9)  # responds to the data


def test_geometric_mean_skips_non_positive_by_default():
    """log() is undefined there, and clamping would make the result the clamp."""
    c = GeometricMeanCombiner(features=["a", "b"])
    # 'b' is dropped; the result is the geometric mean of 'a' alone.
    assert c.combine({"a": 4.0, "b": -1.0}) == pytest.approx(4.0)
    with pytest.warns(RuntimeWarning, match="was non-positive"):
        assert c.combine({"a": 0.0, "b": -1.0}) == 0.0
    # A genuine naming mistake still reports itself as one.
    with pytest.warns(RuntimeWarning, match="none of the specified features"):
        assert c.combine({"other": 1.0}) == 0.0


def test_geometric_mean_explicit_floor_keeps_old_clamping():
    c = GeometricMeanCombiner(features=["a"], floor=1e-9)
    assert c.combine({"a": 1e-14}) == pytest.approx(1e-9)


# contributions(): the parts NFPlot draws under the combined trace


def _warm_zscored():
    c = ZScoredNormCombiner(features=["sensor_power", "laterality"], warmup=3)
    for v in (1.0, 2.0, 3.0):
        c.combine({"sensor_power": v, "laterality": -v})
    return c


def _ridge():
    np = pytest.importorskip("numpy")
    linear_model = pytest.importorskip("sklearn.linear_model")
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 3))
    y = X @ [1.0, -2.0, 0.5] + 3.0
    return LearnedCombiner(list(VALS), linear_model.Ridge(alpha=0.1).fit(X, y))


@pytest.mark.parametrize(
    "make",
    [
        lambda: WeightedSumCombiner(weights={"sensor_power": 0.6, "laterality": -0.4}),
        _warm_zscored,
        _ridge,
    ],
    ids=["weighted_sum", "zscored_norm", "learned_linear"],
)
def test_the_parts_add_up_to_the_output(make):
    combiner = make()
    values = {"sensor_power": 4.0, "laterality": 1.5, "connectivity_ratio": -0.7}
    out = combiner.combine(values)
    parts = combiner.contributions(values)
    assert sum(parts.values()) == pytest.approx(out)
    assert combiner.combine(values) == pytest.approx(out)  # no state changed


def test_a_linear_model_s_intercept_is_its_own_part():
    parts = _ridge().contributions(VALS)
    assert set(parts) == {*VALS, "intercept"}
    assert parts["intercept"] == pytest.approx(3.0, abs=0.5)


def test_z_scored_parts_grow_with_the_distance_from_baseline():
    parts = _warm_zscored().contributions({"sensor_power": 10.0, "laterality": -2.0})
    assert all(p >= 0 for p in parts.values())
    assert parts["sensor_power"] > parts["laterality"]


@pytest.mark.parametrize(
    "make",
    [
        lambda: FeatureCombiner(),
        lambda: GeometricMeanCombiner(features=list(VALS)),
        lambda: ZScoredNormCombiner(features=list(VALS), warmup=5),  # still warming up
        lambda: WeightedSumCombiner(weights={"absent": 1.0}),
    ],
    ids=["base", "geometric_mean", "warmup", "no_feature_present"],
)
def test_no_parts_where_the_output_is_not_their_sum(make):
    assert make().contributions(VALS) is None


def test_no_parts_for_a_model_that_does_not_predict_their_sum():
    np = pytest.importorskip("numpy")
    linear_model = pytest.importorskip("sklearn.linear_model")
    neighbors = pytest.importorskip("sklearn.neighbors")
    rng = np.random.default_rng(0)
    X = rng.standard_normal((40, 3))
    knn = neighbors.KNeighborsRegressor(3).fit(X, X.sum(1))  # no coef_
    clf = linear_model.LogisticRegression().fit(X, X[:, 0] > 0)  # coef_, predicts classes
    for est in (knn, clf):
        assert LearnedCombiner(list(VALS), est).contributions(VALS) is None


def test_a_linear_model_is_asked_to_predict_once_for_its_parts():
    """Its linearity is decided once: a second predict() per window doubled
    the model's cost, and advanced a stateful one twice."""
    np = pytest.importorskip("numpy")
    combiner = _ridge()
    calls = []
    real_predict = combiner.estimator.predict
    combiner.estimator.predict = lambda x: calls.append(1) or real_predict(x)
    for _ in range(5):
        combiner.combine(VALS)
        parts = combiner.contributions(VALS)
    assert len(calls) == 5 + 1  # one per combine(), and one to decide
    assert sum(parts.values()) == pytest.approx(
        float(np.ravel(real_predict(np.array([[VALS[f] for f in combiner.features]])))[0])
    )
