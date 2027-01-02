"""Feature combiners for multi-modality real-time M/EEG processing.

When MNE-RT extracts several feature values in parallel (e.g. ``sensor_power``,
``laterality``, ``connectivity_ratio``), each produces its own numeric value
per window.  A :class:`FeatureCombiner` reduces those N values to a single
*mixed* output score that can be passed to a protocol or displayed as one trace.

Pipeline position::

    feature extraction  →  FeatureCombiner.combine()  →  Protocol  →  display

Quick examples::

    from mne_rt.combiners import WeightedSumCombiner, ZScoredNormCombiner

    # Weighted blend: 60 % alpha power, 40 % laterality
    combiner = WeightedSumCombiner(
        weights={"sensor_power": 0.6, "laterality": 0.4}
    )
    mixed = combiner.combine({"sensor_power": 1.5, "laterality": 0.3})

    # Unit-free deviation score: how far are we from baseline across all features?
    combiner = ZScoredNormCombiner(
        features=["sensor_power", "laterality", "connectivity_ratio"],
        warmup=30,
    )
    mixed = combiner.combine({"sensor_power": 1.5, "laterality": 0.3,
                               "connectivity_ratio": 0.7})

Classes
-------
FeatureCombiner
    Abstract base class.  All combiners implement :meth:`combine`.
WeightedSumCombiner
    Weighted linear combination of feature values.
GeometricMeanCombiner
    Geometric mean (suitable when features are positive ratios or powers).
ZScoredNormCombiner
    Per-feature z-score normalisation followed by Euclidean norm.
LearnedCombiner
    Data-driven combination via a fitted sklearn-compatible estimator.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Optional

from mne_rt._stats import usable_std, zscore

# Base class


class FeatureCombiner:
    """Abstract base class for multi-feature NF combiners.

    Subclass this and implement :meth:`combine` to define a custom mixing
    strategy.  All combiners share the same one-method interface so they can
    be swapped in without changing the surrounding pipeline code.

    Parameters
    ----------
    features : list of str | None, default None
        Ordered list of modality names this combiner expects.  If ``None``
        the combiner accepts any keys present in the dict passed to
        :meth:`combine`.  Subclasses may require this to be set at
        construction time (e.g. :class:`WeightedSumCombiner`).

    Notes
    -----
    Pass an instance to :meth:`~mne_rt.RTStream.record_main` as ``combiner=``.
    It then receives a snapshot dict ``{modality_name: float}`` once per analysis
    window, after z-scoring and EMA smoothing.  The returned scalar is appended
    as an additional trace (``combined_name``, ``"combined"`` by default) — the
    per-modality values are kept, not replaced — and that trace is plotted,
    saved, broadcast over OSC/LSL, and can drive its own protocol.

    Only :class:`ZScoredNormCombiner` normalises internally.  For the others,
    use ``record_main(normalize=True)`` when mixing features whose units
    differ in scale, or one will dominate the result.

    Examples
    --------
    A combiner of one's own, rewarding the larger of two features:

    >>> class MaxCombiner(FeatureCombiner):
    ...     def combine(self, values):
    ...         return max(values.values())
    >>> nf.record_main(
    ...     duration=300, modality=["sensor_power", "band_ratio"],
    ...     combiner=MaxCombiner(), normalize=True,
    ... )
    """

    def __init__(self, features: Optional[list[str]] = None) -> None:
        self.features = features

    def combine(self, values: dict[str, float]) -> float:
        """Reduce a dict of per-modality NF values to one scalar.

        Parameters
        ----------
        values : dict[str, float]
            Mapping of ``{modality_name: current_value}`` for all active
            modalities in the current window.

        Returns
        -------
        mixed : float
            Single combined NF value passed downstream to the protocol and
            display.
        """
        raise NotImplementedError(f"{type(self).__name__} must implement combine().")

    def contributions(self, values: dict[str, float]) -> Optional[dict[str, float]]:
        """How much each feature adds to :meth:`combine`'s output, or ``None``.

        The parts add up to ``combine(values)``, and :class:`~mne_rt.viz.NFPlot`
        draws them under the combined trace, so that what drives the feedback
        can be seen. ``None`` where the output is not a sum of per-feature
        parts (the default, and :class:`GeometricMeanCombiner`'s case).

        Called after :meth:`combine` with the same values, it changes no state.

        .. versionadded:: 1.4.0

        Parameters
        ----------
        values : dict[str, float]
            The values just passed to :meth:`combine`.

        Returns
        -------
        parts : dict[str, float] | None
            ``{feature: part}``. A part not attributable to one feature (a
            linear model's intercept) is ``"intercept"``.
        """
        return None

    def __repr__(self) -> str:
        feat = self.features or "any"
        return f"{type(self).__name__}(features={feat})"


# Concrete combiners


class WeightedSumCombiner(FeatureCombiner):
    r"""Weighted linear combination of feature values.

    Computes the weight-normalised linear blend:

    .. math::

        m = \frac{\sum_i w_i \, x_i}{\sum_i \lvert w_i \rvert}

    where the sums run only over the features present in *values*.  Normalising by
    the sum of the active weights' sizes means the result is unaffected by how
    many features are missing in a given window, and a negative weight
    subtracts its feature without changing the sign of the others.

    Parameters
    ----------
    weights : dict[str, float]
        Mapping of ``{modality_name: weight}``.  Weights do not need to sum
        to 1 — they are normalised internally.  Negative weights are allowed
        (e.g. to subtract one feature from another).  Features absent from
        *values* at call time are silently skipped.

    Notes
    -----
    Returns ``0.0`` if none of the specified features are present in *values*,
    or all of theirs are zero, with a :mod:`warnings` message.

    .. versionchanged:: 1.4.0
        Divided by the sum of the weights' absolute values, no longer by their
        sum: weights summing to zero gave ``0.0``, and weights summing below
        zero flipped the combined value's sign.

    Examples
    --------
    Alpha-power minus frontal asymmetry::

        from mne_rt.combiners import WeightedSumCombiner

        combiner = WeightedSumCombiner(
            weights={"sensor_power": 0.6, "laterality": 0.4}
        )
        mixed = combiner.combine({"sensor_power": 1.5, "laterality": 0.3})
        # mixed ≈ 0.6*1.5/1.0 + 0.4*0.3/1.0 = 1.02

    Suppressing one feature (negative weight)::

        combiner = WeightedSumCombiner(
            weights={"sensor_power": 1.0, "entropy": -0.5}
        )
        mixed = combiner.combine({"sensor_power": 2.0, "entropy": 1.0})
        # mixed = (1.0*2.0 - 0.5*1.0) / 1.5 = 1.0
    """

    def __init__(self, weights: dict[str, float]) -> None:
        super().__init__(features=list(weights.keys()))
        self.weights = weights

    def combine(self, values: dict[str, float]) -> float:
        """Return the normalised weighted sum of available feature values.

        Parameters
        ----------
        values : dict[str, float]
            ``{modality: value}`` for the current window, as
            :meth:`FeatureCombiner.combine` takes it.

        Returns
        -------
        mixed : float
        """
        present = {f: w for f, w in self.weights.items() if f in values}
        # The weights' sizes: a signed sum cancels, or turns negative and flips
        # the value, when a weight subtracts its feature.
        total_weight = sum(abs(w) for w in present.values())
        if total_weight == 0.0:
            why = (
                f"none of the specified features ({list(self.weights)}) were present in values"
                if not present
                else f"the weights of the present features ({list(present)}) are all zero"
            )
            warnings.warn(
                f"{type(self).__name__}: {why} — returning 0.0.", RuntimeWarning, stacklevel=2
            )
            return 0.0
        return sum(w * values[f] for f, w in present.items()) / total_weight

    def contributions(self, values: dict[str, float]) -> Optional[dict[str, float]]:
        """Each feature's ``weight * value / sum(abs(weights))``.

        Parameters
        ----------
        values : dict[str, float]
            ``{modality: value}`` for the current window, as
            :meth:`FeatureCombiner.combine` takes it.

        Returns
        -------
        parts : dict[str, float] | None
            ``None`` when no weighted feature is present.
        """
        present = {f: w for f, w in self.weights.items() if f in values}
        total = sum(abs(w) for w in present.values())
        if total == 0.0:
            return None
        return {f: w * values[f] / total for f, w in present.items()}


class GeometricMeanCombiner(FeatureCombiner):
    r"""Geometric mean of (positive) feature values.

    Computes the weighted geometric mean:

    .. math::

        m = \exp\left(\frac{\sum_i w_i \log \max(x_i, f)}{\sum_i w_i}\right)

    with :math:`f` the *floor*, and uniform weights :math:`w_i = 1` when
    *weights* is ``None``.  Input values
    are clipped to *floor* before the log transform so that zero or negative
    inputs do not cause ``NaN`` or ``−inf``.

    Best suited for features that are inherently positive and multiplicative,
    such as band-power ratios, coherence values, or connectivity measures.

    Parameters
    ----------
    features : list of str
        Ordered modality names to include.
    weights : dict[str, float] | None, default None
        Optional per-feature exponents in the weighted geometric mean.
        ``None`` applies equal weighting (all exponents = 1).
    floor : float | None, default None
        Absolute value each input is clipped to before taking its logarithm.
        ``None`` clips nothing: a non-positive feature (for which the geometric
        mean is undefined) is dropped from the product instead, and if none
        survive the result is ``0.0``.

        Pass a float only if you want the clipping behaviour and know your
        features' magnitude. A floor above their real values replaces them —
        with the pre-1.2.0 default of ``1e-9`` against band power of ~1e-14,
        every input clipped to the floor and the result was the constant
        ``1e-9`` regardless of the data.

        .. versionchanged:: 1.2.0
            Default changed from ``1e-9`` to ``None``. An explicit float keeps
            its previous meaning exactly.

    Examples
    --------
    Equal-weight geometric mean of three power features::

        from mne_rt.combiners import GeometricMeanCombiner

        combiner = GeometricMeanCombiner(
            features=["sensor_power", "band_ratio", "individual_peak_power"]
        )
        mixed = combiner.combine({
            "sensor_power": 2.0,
            "band_ratio": 0.5,
            "individual_peak_power": 1.0,
        })
        # mixed = (2.0 * 0.5 * 1.0) ** (1/3) ≈ 1.0

    Weighted exponents (emphasise sensor_power)::

        combiner = GeometricMeanCombiner(
            features=["sensor_power", "band_ratio"],
            weights={"sensor_power": 2.0, "band_ratio": 1.0},
        )
    """

    def __init__(
        self,
        features: list[str],
        weights: Optional[dict[str, float]] = None,
        floor: Optional[float] = None,
    ) -> None:
        super().__init__(features=features)
        self.weights = weights
        self.floor: Optional[float] = floor

    def combine(self, values: dict[str, float]) -> float:
        """Return the weighted geometric mean of available feature values.

        Parameters
        ----------
        values : dict[str, float]
            ``{modality: value}`` for the current window, as
            :meth:`FeatureCombiner.combine` takes it.

        Returns
        -------
        mixed : float
        """
        log_sum = 0.0
        weight_sum = 0.0

        for feat in self.features:
            if feat not in values:
                continue
            w = self.weights.get(feat, 1.0) if self.weights else 1.0
            x = values[feat]
            if self.floor is not None:
                x = max(x, self.floor)
            elif x <= 0.0:
                # log() is undefined here, and clamping to a constant would make
                # the result that constant. A positive value of any magnitude is
                # fine, so only non-positive ones are dropped.
                continue
            log_sum += w * math.log(x)
            weight_sum += w

        if weight_sum == 0.0:
            # Distinguish the two ways this happens: a naming mistake, or data
            # the geometric mean cannot describe. They need different fixes.
            present = [f for f in self.features if f in values]
            if present:
                detail = (
                    f"every present feature ({present}) was non-positive, and the "
                    "geometric mean is undefined there"
                )
            else:
                detail = f"none of the specified features ({self.features}) were present"
            warnings.warn(
                f"{type(self).__name__}: {detail} — returning 0.0.",
                RuntimeWarning,
                stacklevel=2,
            )
            return 0.0

        return math.exp(log_sum / weight_sum)


class ZScoredNormCombiner(FeatureCombiner):
    r"""Euclidean norm after online z-score normalisation of each feature.

    Each feature stream is independently normalised using the mean and standard
    deviation estimated from the first *warmup* windows:

    .. math::

        z_i = \frac{x_i - \mu_i}{\sigma_i}, \qquad
        m = \frac{\lVert z \rVert}{\sqrt{n}} = \sqrt{\frac{1}{n} \sum_{i=1}^{n} z_i^2}

    Dividing by :math:`\sqrt{n}` keeps the output near **1** when all features hover at
    their baseline mean, and it grows when *any* feature deviates — making it
    a natural "how different from baseline are we?" score.

    Statistics are **frozen** after warmup (no drift tracking).  To re-fit
    (e.g. between blocks), call :meth:`reset`.

    Parameters
    ----------
    features : list of str
        Modality names to include.
    warmup : int, default 30
        Number of windows collected before statistics are fixed and the
        combiner starts producing non-zero output.  Returns ``0.0`` during
        the warmup phase.

    Notes
    -----
    A feature with no usable spread (a constant signal) contributes ``0.0``
    rather than being divided by a floor: it has no z-score to give.  Feature
    magnitude is irrelevant — a band-power feature at ~1e-14 normalises to the
    same range as a connectivity index at ~1.

    .. versionchanged:: 1.2.0
        Standard deviations were previously floored at ``1e-9``, which for
        power-like features replaced the real spread and left the normalised
        output orders of magnitude too small.

    Examples
    --------
    ::

        from mne_rt.combiners import ZScoredNormCombiner

        combiner = ZScoredNormCombiner(
            features=["sensor_power", "laterality", "connectivity_ratio"],
            warmup=30,
        )
        for window_vals in session_data:         # first 30 calls return 0.0
            mixed = combiner.combine(window_vals)
    """

    def __init__(self, features: list[str], warmup: int = 30) -> None:
        super().__init__(features=features)
        if warmup < 2:
            # The baseline variance is computed with ddof=1.
            raise ValueError(f"warmup must be >= 2, got {warmup}")
        self.warmup = warmup
        self._buf: dict[str, list[float]] = {f: [] for f in features}
        self._mean: dict[str, float] = {}
        self._std: dict[str, float] = {}
        self._warmed_up: bool = False

    def reset(self) -> None:
        """Clear collected statistics and restart the warmup phase.

        Useful when called between NF blocks so the combiner re-fits its
        baseline to the new block's distribution.
        """
        self._buf = {f: [] for f in self.features}
        self._mean.clear()
        self._std.clear()
        self._warmed_up = False

    def combine(self, values: dict[str, float]) -> float:
        """Return the z-scored Euclidean norm, or ``0.0`` during warmup.

        Parameters
        ----------
        values : dict[str, float]
            ``{modality: value}`` for the current window, as
            :meth:`FeatureCombiner.combine` takes it.

        Returns
        -------
        mixed : float
        """
        if not self._warmed_up:
            # Accumulate warmup buffer
            for feat in self.features:
                if feat in values:
                    self._buf[feat].append(values[feat])

            # Check whether all features have enough samples
            ready = all(len(self._buf[f]) >= self.warmup for f in self.features)
            if ready:
                for feat in self.features:
                    buf = self._buf[feat]
                    mu = sum(buf) / len(buf)
                    # ddof=1: a finite baseline sample used to standardise
                    # future, unseen values.
                    variance = sum((x - mu) ** 2 for x in buf) / (len(buf) - 1)
                    self._mean[feat] = mu
                    self._std[feat] = usable_std(math.sqrt(variance), mu)
                self._buf.clear()
                self._warmed_up = True
            else:
                return 0.0

        # Post-warmup: z-score each present feature then return normalised norm
        z_scores = [
            zscore(values[f], self._mean[f], self._std[f])
            for f in self.features
            if f in values and f in self._mean
        ]
        if not z_scores:
            return 0.0

        norm = math.sqrt(sum(z**2 for z in z_scores))
        return norm / math.sqrt(len(z_scores))

    def contributions(self, values: dict[str, float]) -> Optional[dict[str, float]]:
        """Each feature's share of the norm, by its squared z-score.

        The output ``r`` is ``sqrt(sum(z**2) / n)``, so ``z**2 / (n * r)``
        per feature adds up to it: each part is positive, larger the further
        that feature is from its baseline. ``None`` during the warmup.

        Parameters
        ----------
        values : dict[str, float]
            ``{modality: value}`` for the current window, as
            :meth:`FeatureCombiner.combine` takes it.

        Returns
        -------
        parts : dict[str, float] | None
        """
        if not self._warmed_up:
            return None
        z = {
            f: zscore(values[f], self._mean[f], self._std[f])
            for f in self.features
            if f in values and f in self._mean
        }
        if not z:
            return None
        out = math.sqrt(sum(v**2 for v in z.values()) / len(z))
        if out == 0.0:
            return dict.fromkeys(z, 0.0)
        return {f: v**2 / (len(z) * out) for f, v in z.items()}


class LearnedCombiner(FeatureCombiner):
    r"""Data-driven combination via a fitted sklearn-compatible estimator.

    Assembles the feature vector :math:`x = (x_1, \ldots, x_n)` (in *features*
    order) and returns the fitted model's prediction, :math:`m = f(x)`: for a
    linear model, :math:`m = \beta_0 + \sum_i \beta_i x_i`, whose terms
    :meth:`contributions` returns.
    Any ``sklearn``-style regressor works out of the box.  For classifiers,
    wrap ``predict_proba`` in a small adapter so the interface matches.

    The model must be fitted **offline** — on resting-state recordings, prior
    session data, or a dedicated calibration block — before passing it here.

    Typical estimator choices:

    * ``sklearn.linear_model.Ridge`` — regularised linear projection; low
      variance, directly interpretable weights.
    * ``sklearn.cross_decomposition.PLSRegression`` — finds the latent
      direction in feature space most correlated with a target (e.g. tinnitus
      severity).
    * ``sklearn.svm.SVR`` — non-linear kernel regression; higher capacity but
      needs more calibration data and may overfit.

    Parameters
    ----------
    features : list of str
        Ordered modality names.  The feature vector fed to *estimator* is
        built in this exact order; missing features are filled with ``0.0``.
    estimator : fitted sklearn-compatible estimator
        Must expose a ``predict(X)`` method where ``X`` has shape ``(1, n)``.

    Examples
    --------
    Offline fit, then real-time use::

        from sklearn.linear_model import Ridge
        from mne_rt.combiners import LearnedCombiner

        # --- offline (calibration session) ---
        X_cal = ...  # shape (n_windows, n_features)
        y_cal = ...  # target scores, shape (n_windows,)
        model = Ridge(alpha=1.0).fit(X_cal, y_cal)

        # --- real-time session ---
        combiner = LearnedCombiner(
            features=["sensor_power", "laterality", "connectivity_ratio"],
            estimator=model,
        )
        mixed = combiner.combine({
            "sensor_power": 1.2,
            "laterality": 0.4,
            "connectivity_ratio": 0.7,
        })
    """

    def __init__(self, features: list[str], estimator: Any) -> None:
        super().__init__(features=features)
        self.estimator = estimator
        # Whether the estimator predicts the sum of coef_ * x and intercept_,
        # found on the first contributions() and kept: predict() is not called
        # again for the parts, so they cost and change nothing more.
        self._linear: Optional[tuple[int, bool]] = None

    def combine(self, values: dict[str, float]) -> float:
        """Return the estimator's prediction for the current feature vector.

        Parameters
        ----------
        values : dict[str, float]
            ``{modality: value}`` for the current window, as
            :meth:`FeatureCombiner.combine` takes it.

        Returns
        -------
        mixed : float
        """
        import numpy as np

        x = np.array(
            [[values.get(f, 0.0) for f in self.features]],
            dtype=float,
        )
        result = self.estimator.predict(x)
        return float(np.ravel(result)[0])

    def contributions(self, values: dict[str, float]) -> Optional[dict[str, float]]:
        """Each feature's ``coef * value``, and the intercept, for a linear model.

        ``None`` for a model that is not one (no ``coef_``, or whose
        prediction is not the sum, e.g. a classifier or a pipeline).

        Parameters
        ----------
        values : dict[str, float]
            ``{modality: value}`` for the current window, as
            :meth:`FeatureCombiner.combine` takes it.

        Returns
        -------
        parts : dict[str, float] | None
            With ``"intercept"`` for the model's intercept.
        """
        import numpy as np

        coef = getattr(self.estimator, "coef_", None)
        if coef is None:
            return None
        coef = np.ravel(np.asarray(coef, dtype=float))
        if coef.size != len(self.features):
            return None
        x = [values.get(f, 0.0) for f in self.features]
        parts = {f: float(c * v) for f, c, v in zip(self.features, coef, x)}
        intercept = float(np.ravel(getattr(self.estimator, "intercept_", 0.0))[0])
        if intercept:
            parts["intercept"] = intercept
        if self._linear is None or self._linear[0] != id(self.estimator):
            try:
                predicted = self.combine(values)
            except Exception:
                return None
            # A model with coef_ that does not predict their sum (a classifier,
            # one fitted on transformed features): not its parts.
            linear = math.isclose(sum(parts.values()), predicted, rel_tol=1e-6, abs_tol=1e-9)
            self._linear = (id(self.estimator), linear)
        return parts if self._linear[1] else None
