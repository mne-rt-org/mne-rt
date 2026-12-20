"""Cross-session transfer protocol for MNE-RT.

This module provides :class:`TransferProtocol`, which loads baseline
statistics from a previous session's BIDS behavioural JSON file and uses them
to seed a Welford online-mean/variance tracker.  This eliminates the warmup
period of :class:`~mne_rt.protocols.ZScoreProtocol` and provides consistent
cross-day normalisation for longitudinal NF studies.

Classes
-------
TransferProtocol
    Z-score protocol seeded with baseline statistics from a prior session.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Union

import numpy as np

from mne_rt._stats import usable_std, welford_std, zscore


class TransferProtocol:
    """Cross-session transfer NF protocol seeded from a prior-session file.

    Loads a previous session's NF feature time-series from a BIDS
    behavioural JSON file (``beh/*.json``), computes the prior mean and
    standard deviation, and initialises Welford's online algorithm as if
    those samples had already been observed.  Subsequent calls to
    :meth:`evaluate` continue updating the running statistics, but because
    the prior already contributes, no warmup period is needed.

    The JSON file must follow MNE-RT's BIDS behavioural format::

        {
            "meta": {"modalities": ["sensor_power"], ...},
            "data": {"sensor_power": [0.1, 0.2, ...]}
        }

    Parameters
    ----------
    fname : str | Path
        Path to a prior-session BIDS behavioural JSON file.
    modality : str
        Key inside ``data`` from which to read the prior time-series
        (e.g., ``"sensor_power"``).
    direction : {"up", "down"}, default "up"
        "up"  -> reward when z-score >  ``zscore_threshold``.
        "down" -> reward when z-score < -``zscore_threshold``.
    zscore_threshold : float, default 0.5
        Minimum absolute z-score required to issue a reward.  Must be >= 0.
    adapt_rate : float, default 0.0
        Controls how quickly the running statistics adapt to the new session.
        Set to ``0.0`` to freeze the prior statistics (pure transfer).
        Each prior sample counts as one observation and each new value adds
        ``adapt_rate`` of an observation (must be in ``[0, 1)``), so this is
        an observation weight rather than an EMA retention factor: after
        ``k`` evaluations the prior carries weight ``n_prior`` against
        ``k * adapt_rate`` for the new session, and its share of the total
        halves after ``n_prior / adapt_rate`` evaluations.  Higher values
        let the statistics drift toward the current session faster.
    smoothing : float, default 0.0
        EMA smoothing coefficient applied to the raw input before z-scoring.
        Must be in ``[0, 1)``.  ``0.0`` disables smoothing.

    Raises
    ------
    FileNotFoundError
        If ``fname`` does not point to an existing file.
    KeyError
        If the ``"data"`` key is absent from the JSON or ``modality`` is not
        found inside ``data``.
    ValueError
        If any numerical parameter is outside its valid range, or if the
        prior data array has fewer than 2 elements (insufficient for std).

    Notes
    -----
    The Welford accumulator is initialised with the prior samples at weight 1
    each::

        weight = len(prior_data)
        mean   = mean(prior_data)
        M2     = var(prior_data, ddof=1) * (weight - 1)

    so the running ``std_`` before any adaptation equals the prior standard
    deviation.  When ``adapt_rate > 0`` each new value is folded in with
    weight ``adapt_rate`` using the weighted Welford update: the total weight
    becomes ``weight + adapt_rate``, the mean moves by
    ``adapt_rate / weight_new * (value - mean)``, and ``M2`` gains
    ``adapt_rate * weight_old / weight_new * (value - mean)**2``.  The
    variance is ``M2 / (weight - 1)``, the sample-variance denominator for
    observations counted in these units (``adapt_rate`` as a fraction of a
    prior-sized observation), so as ``adapt_rate`` tends to 0 the statistics
    approach the frozen prior continuously.  The prior is never discarded;
    its share of the total weight shrinks as new values arrive.

    Examples
    --------
    Seed today's session from yesterday's baseline::

        from mne_rt.protocols.transfer import TransferProtocol

        proto = TransferProtocol(
            fname="sub-01/ses-01/beh/sub-01_ses-01_task-nf_beh.json",
            modality="sensor_power",
            direction="up",
            zscore_threshold=0.5,
        )
        for value in nf_stream:
            crossed, magnitude = proto.evaluate(value)
            if crossed:
                send_reward(magnitude)

    .. versionadded:: 1.0.0
    """

    def __init__(
        self,
        fname: Union[str, Path],
        modality: str,
        direction: str = "up",
        zscore_threshold: float = 0.5,
        adapt_rate: float = 0.0,
        smoothing: float = 0.0,
    ) -> None:
        # Parameter validation
        if direction not in ("up", "down"):
            raise ValueError(f"direction must be 'up' or 'down', got {direction!r}")
        if zscore_threshold < 0.0:
            raise ValueError(f"zscore_threshold must be >= 0, got {zscore_threshold}")
        if not (0.0 <= adapt_rate < 1.0):
            raise ValueError(f"adapt_rate must be in [0, 1), got {adapt_rate}")
        if not (0.0 <= smoothing < 1.0):
            raise ValueError(f"smoothing must be in [0, 1), got {smoothing}")

        # Load prior data from file
        fname = Path(fname)
        if not fname.exists():
            raise FileNotFoundError(f"Prior-session file not found: {fname}")
        with fname.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)

        if "data" not in payload:
            raise KeyError(
                f"The file {fname} does not contain a top-level 'data' key. "
                "Expected MNE-RT BIDS JSON format: "
                '{"meta": {...}, "data": {"<modality>": [...]}}'
            )
        data_section = payload["data"]
        if modality not in data_section:
            available = list(data_section.keys())
            raise KeyError(
                f"Modality {modality!r} not found in {fname}. Available modalities: {available}"
            )

        prior_data = np.asarray(data_section[modality], dtype=float)
        if prior_data.ndim != 1 or len(prior_data) < 2:
            raise ValueError(
                f"Prior data for modality {modality!r} must be a 1-D array "
                f"with at least 2 elements; got shape {prior_data.shape}."
            )

        # Store constructor parameters
        self.fname: Path = fname
        self.modality: str = modality
        self.direction: str = direction
        self.zscore_threshold: float = zscore_threshold
        self.adapt_rate: float = adapt_rate
        self.smoothing: float = smoothing

        # Compute and cache prior statistics
        self._prior_data: np.ndarray = prior_data
        self._prior_mean: float = float(np.mean(prior_data))
        self._prior_std: float = float(np.std(prior_data, ddof=1))
        self._n_prior: int = len(prior_data)
        if usable_std(self._prior_std, self._prior_mean) <= 0.0:
            # Every window would standardise to 0.0, so the subject could never
            # be rewarded -- and nothing downstream would say why. Better to
            # refuse here, where there is a filename to name.
            raise ValueError(
                f"Prior data for modality {modality!r} in {fname} has no usable "
                f"spread (std={self._prior_std!r} about a mean of {self._prior_mean!r}, "
                f"over {self._n_prior} values), so it cannot seed a z-score. Check that "
                "the prior session recorded this modality correctly."
            )

        # Initialise Welford accumulators from prior
        self._n_evaluated: int = 0
        self._smoothed: Optional[float] = None
        self._judged: Optional[float] = None
        self._zscore: float = 0.0

        # Prior values each contribute weight 1, so the initial weight is
        # n_prior and M2 = sample_var * (weight - 1).
        self._welford_weight: float = float(self._n_prior)
        self._welford_mean: float = self._prior_mean
        self._welford_m2: float = self._prior_std**2 * (self._n_prior - 1)

    def evaluate(self, value: float) -> tuple[bool, float]:
        """Evaluate one NF value and return (crossed, magnitude).

        Updates the running baseline statistics (seeded from the prior) with
        the (optionally smoothed) input, computes the z-score against the
        running mean and standard deviation, and determines whether the
        reward criterion is met.

        Parameters
        ----------
        value : float
            Current NF feature value.

        Returns
        -------
        crossed : bool
            True if the z-score criterion is met in the target direction.
        magnitude : float
            Absolute value of the z-score when ``crossed`` is True;
            ``0.0`` otherwise.

        Notes
        -----
        When ``adapt_rate = 0.0`` the running statistics are frozen at the
        prior values: every evaluation is z-scored against the prior
        mean/std.  When ``adapt_rate > 0`` new samples gradually shift the
        running statistics toward the current session distribution.
        """
        # EMA smoothing
        if self.smoothing > 0.0:
            if self._smoothed is None:
                self._smoothed = float(value)
            else:
                self._smoothed = (1.0 - self.smoothing) * value + self.smoothing * self._smoothed
        else:
            self._smoothed = float(value)

        smoothed = self._smoothed
        self._n_evaluated += 1

        # Weighted Welford update with observation weight w = adapt_rate.
        # Prior samples each have weight 1, so the new value adds w to the
        # total weight (treating w as that fraction of an observation) and
        # shifts the mean by (w / weight_new) * delta.  M2 gains
        # w * weight_old / weight_new * delta**2, written below as
        # w * delta * (smoothed - new_mean) to avoid keeping the old weight.
        # Using the same weight in the mean, M2 and the variance divisor
        # (weight - 1) keeps small w continuous with the frozen prior, instead
        # of shrinking the variance as the unweighted count would.  This is
        # the frequency-weight (pseudo-observation) convention, not the
        # reliability-weight denominator weight - sum(w**2) / weight.
        if self.adapt_rate > 0.0:
            w = self.adapt_rate
            new_weight = self._welford_weight + w
            delta = smoothed - self._welford_mean
            new_mean = self._welford_mean + (w / new_weight) * delta
            new_m2 = self._welford_m2 + w * delta * (smoothed - new_mean)
            self._welford_weight = new_weight
            self._welford_mean = new_mean
            self._welford_m2 = max(new_m2, 0.0)
        else:
            # Frozen prior: no state update; z-score is purely against prior
            pass

        # Compute std and z-score
        self._zscore = zscore(smoothed, self._welford_mean, self._current_std())
        self._judged = self.current_threshold  # the statistics this z-score used

        # Reward criterion
        if self.direction == "up":
            crossed = self._zscore > self.zscore_threshold
        else:
            crossed = self._zscore < -self.zscore_threshold

        magnitude = abs(self._zscore) if crossed else 0.0
        return crossed, magnitude

    def reset(self) -> None:
        """Reset to the prior statistics without re-reading the file.

        Restores the Welford accumulators to the values computed from the
        prior data during ``__init__``, clears the smoothed state, and
        resets the evaluation counter.  All constructor parameters are
        preserved.
        """
        self._n_evaluated = 0
        self._smoothed = None
        self._judged = None
        self._zscore = 0.0

        self._welford_weight = float(self._n_prior)
        self._welford_mean = self._prior_mean
        self._welford_m2 = self._prior_std**2 * (self._n_prior - 1)

    # Properties

    @property
    def prior_mean(self) -> float:
        """Mean of the prior session data (read-only)."""
        return self._prior_mean

    @property
    def prior_std(self) -> float:
        """Standard deviation of the prior session data (read-only)."""
        return self._prior_std

    @property
    def n_prior(self) -> int:
        """Number of samples in the prior session data (read-only)."""
        return self._n_prior

    @property
    def n_evaluated(self) -> int:
        """Number of values evaluated since init or last :meth:`reset`."""
        return self._n_evaluated

    @property
    def zscore(self) -> float:
        """Z-score computed during the most recent :meth:`evaluate` call.

        Returns ``0.0`` before any evaluation.
        """
        return self._zscore

    @property
    def mean_(self) -> float:
        """Current running mean (prior-seeded).

        Before any adaptations this equals :attr:`prior_mean`.
        """
        return self._welford_mean

    def _current_std(self) -> float:
        """Running standard deviation, prior-seeded.

        Single source of truth for :meth:`evaluate` and :attr:`std_`, which
        previously each carried their own copy of this expression — which is
        why the same floor had to be fixed twice in this file.
        """
        if self._welford_weight >= 2:
            std = welford_std(self._welford_m2, self._welford_weight)
        else:
            std = self._prior_std
        return usable_std(std, self._welford_mean)

    @property
    def std_(self) -> float:
        """Current running standard deviation (prior-seeded).

        Before any adaptations this equals :attr:`prior_std`.
        """
        return self._current_std()

    @property
    def judged_threshold(self) -> Optional[float]:
        """The level the last :meth:`evaluate` compared the value against.

        ``None`` before the first comparison and for a window it did not
        compare (warmup). Unlike :attr:`current_threshold`, which an adaptive
        protocol has already moved on for the next window.

        .. versionadded:: 1.4.0
        """
        return self._judged

    @property
    def current_threshold(self) -> float:
        """Current reward boundary in raw NF-signal units.

        Converts the relative z-score criterion back to the signal's native
        units as ``mean_ ± zscore_threshold * std_`` (``+`` for
        ``direction="up"``, ``-`` for ``"down"``), for display by
        :class:`~mne_rt.viz.NFPlot`.  Unlike :class:`~mne_rt.protocols.ZScoreProtocol`
        this is always defined (never ``None``) since the prior-seeded
        statistics are meaningful from the first evaluation.
        """
        sign = 1.0 if self.direction == "up" else -1.0
        return self.mean_ + sign * self.zscore_threshold * self.std_

    def __repr__(self) -> str:
        return (
            f"TransferProtocol("
            f"fname={str(self.fname)!r}, "
            f"modality={self.modality!r}, "
            f"direction={self.direction!r}, "
            f"prior_mean={self._prior_mean:.4g}, "
            f"prior_std={self._prior_std:.4g}, "
            f"n_prior={self._n_prior}, "
            f"zscore={self._zscore:.4g}, "
            f"mean_={self.mean_:.4g}, "
            f"std_={self.std_:.4g}, "
            f"n_evaluated={self._n_evaluated})"
        )
