"""Tests for the scale-free standardisation helpers."""

import math

import pytest

from mne_rt._stats import (
    DEGENERATE_REL_TOL,
    discounted_welford,
    discounted_welford_seed,
    discounted_welford_std,
    usable_std,
    welford_std,
    zscore,
)

# Realistic (mean, std) pairs per the display-scale table in rt_stream.py.
NATIVE_SCALES = [
    pytest.param(3.2e-13, 7.9e-15, id="sensor_power-eeg"),
    pytest.param(4.1e-25, 9.0e-27, id="sensor_power-meg"),
    pytest.param(2.0e-17, 5.0e-19, id="tiny-1e-17"),  # a source-space magnitude
    pytest.param(1.0, 0.25, id="o1-control"),
]


# usable_std


@pytest.mark.parametrize("mean, std", NATIVE_SCALES)
def test_realistic_spreads_are_kept_untouched(mean, std):
    """The whole point: a real spread must survive, whatever its magnitude."""
    assert usable_std(std, mean) == std


@pytest.mark.parametrize("mean, std", NATIVE_SCALES)
def test_zscore_is_one_standard_deviation_out(mean, std):
    assert zscore(mean + std, mean, std) == pytest.approx(1.0)
    assert zscore(mean, mean, std) == 0.0


def test_constant_signal_is_degenerate():
    """A signal with no spread has no z-score; 0.0 is the honest answer."""
    assert usable_std(0.0, 3.2e-13) == 0.0
    assert zscore(5.0, 3.2e-13, 0.0) == 0.0


def test_cancellation_is_caught():
    """std so far below the mean that (value - mean) is rounding noise."""
    mean = 3.2e-13
    assert usable_std(mean * 1e-13, mean) == 0.0  # below rel tol
    assert usable_std(mean * 1e-10, mean) != 0.0  # comfortably above it


def test_centred_feature_is_never_spuriously_degenerate():
    """With mean ~0 the scale reference is the std itself (e.g. laterality)."""
    assert usable_std(1e-30, 0.0) == 1e-30


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0])
def test_non_finite_or_negative_std_is_degenerate(bad):
    assert usable_std(bad, 1.0) == 0.0


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_explicit_min_std_still_rejects_non_finite(bad):
    """A NaN must not reach a reward magnitude via the back-compat branch."""
    assert usable_std(bad, 1.0, min_std=1e-6) == 0.0


def test_rel_tol_is_above_float64_eps():
    """Leaves ~4 significant digits in (value - mean) when the test just passes."""
    assert DEGENERATE_REL_TOL > 2.220446049250313e-16 * 1e3


# min_std: the backward-compatibility branch


def test_explicit_min_std_reproduces_the_old_floor():
    """A caller who chose a floor deliberately must get exactly it back."""
    assert usable_std(7.9e-15, 3.2e-13, min_std=1e-6) == 1e-6
    assert usable_std(2.0, 1.0, min_std=1e-6) == 2.0


def test_explicit_min_std_overrides_the_degeneracy_rule():
    """Even a constant signal returns the floor when one was requested."""
    assert usable_std(0.0, 1.0, min_std=1e-6) == 1e-6
    assert zscore(2.0, 1.0, 0.0, min_std=1e-6) == pytest.approx(1e6)


# welford_std / discounted_welford


def test_welford_std_needs_more_samples_than_ddof():
    assert welford_std(0.0, 1) == 0.0
    assert welford_std(-1e-30, 5) == 0.0  # rounding drove m2 negative
    assert welford_std(12.0, 4) == pytest.approx(2.0)


def test_welford_std_uses_sample_variance():
    # values [1, 2, 3]: m2 = 2, sample var = 1.0, population var = 2/3
    assert welford_std(2.0, 3) == pytest.approx(1.0)
    assert welford_std(2.0, 3, ddof=0) == pytest.approx(math.sqrt(2 / 3))


def test_welford_std_accepts_fractional_weight():
    assert welford_std(2.0, 3.0) == pytest.approx(1.0)


def _discounted_state(values):
    """A state seeded at unit weights, whatever alpha the updates use."""
    return discounted_welford_seed(values, 0.0)


@pytest.mark.parametrize(
    "warmup, alpha, weight", [(4, 0.05, 20.0), (4, 0.25, 4.0), (10, 0.5, 10.0), (10, 0.0, 10.0)]
)
def test_discounted_welford_seed_keeps_the_warmup_statistics(warmup, alpha, weight):
    """The seed holds the warmup's mean and sample variance, and weighs at
    least the steady state 1/alpha, so the first update moves the mean by
    at most alpha, not by 1/warmup."""
    import numpy as np

    values = np.random.default_rng(0).normal(5.0, 2.0, warmup)
    state = discounted_welford_seed(values, alpha)
    w, mean, m2, ssq = state
    assert w == pytest.approx(weight)
    assert mean == pytest.approx(values.mean())
    assert discounted_welford_std(m2, w, ssq) == pytest.approx(values.std(ddof=1))
    if alpha > 0:
        new_mean = discounted_welford(*state, mean + 1.0, alpha)[1]
        assert new_mean - mean <= alpha + 1e-12


def test_discounted_welford_without_forgetting_matches_plain_welford():
    """alpha=0 is ordinary Welford: the sample variance of everything seen."""
    import numpy as np

    rng = np.random.default_rng(0)
    values = rng.normal(3.0, 2.0, 200)
    state = _discounted_state(values[:5])
    for x in values[5:]:
        state = discounted_welford(*state, float(x), 0.0)
    weight, mean, m2, ssq = state
    assert mean == pytest.approx(values.mean())
    assert discounted_welford_std(m2, weight, ssq) == pytest.approx(values.std(ddof=1), rel=1e-12)


def test_discounted_welford_variance_is_unbiased_with_moving_mean():
    """With the mean tracking the data, the variance used for scoring still
    averages the input variance, not ``2/(2-alpha)`` times it (#181)."""
    import numpy as np

    rng = np.random.default_rng(0)
    sigma = 2.0
    values = rng.normal(0.0, sigma, 60_000)
    for alpha in (0.1, 0.5):
        state = _discounted_state(values[:3])
        estimates = []
        for i, x in enumerate(values[3:], start=3):
            if i >= 10_000:
                weight, mean, m2, ssq = state
                estimates.append(discounted_welford_std(m2, weight, ssq) ** 2)
            state = discounted_welford(*state, float(x), alpha)
        assert float(np.mean(estimates)) == pytest.approx(sigma**2, rel=0.03)


@pytest.mark.parametrize("k", [1e-24, 1e-14, 1.0, 1e6])
def test_discounted_welford_is_scale_equivariant(k):
    """Scaling the data by k scales the standard deviation by k."""
    values = [1.0, 2.0, 3.0, 1.0, 3.0, 2.0]
    results = []
    for scale in (1.0, k):
        state = _discounted_state([v * scale for v in values[:3]])
        for x in values[3:]:
            state = discounted_welford(*state, x * scale, 0.1)
        results.append(discounted_welford_std(state[2], state[0], state[3]))
    assert results[1] == pytest.approx(results[0] * k, rel=1e-9)
