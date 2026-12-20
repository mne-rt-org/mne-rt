"""Display smoothing shared by the live viewers."""

from __future__ import annotations

import numpy as np


def check_smoothing(value: float, name: str = "display_smoothing") -> float:
    """``value`` as a float, if it is a usable :func:`ema_step` weight.

    0 weighs every new frame by nothing, so the display would never move from
    its first frame.
    """
    if not 0.0 < value <= 1.0:
        raise ValueError(f"{name} must be in (0, 1], got {value!r}.")
    return float(value)


def ema_step(state: np.ndarray, x: np.ndarray, alpha: float) -> np.ndarray:
    """One exponential-moving-average step that a non-finite value cannot poison.

    Where ``x`` is not finite the average is left as it was, and where the
    average is not finite it restarts from ``x``. A plain blend would turn a
    value NaN once and keep it NaN for good, blanking that part of the display
    until it was reset.

    Parameters
    ----------
    state : ndarray
        The current average.
    x : ndarray
        The new values, same shape.
    alpha : float
        Weight of the new values, in ``(0, 1]``.

    Returns
    -------
    ndarray
        The new average.
    """
    x_ok = np.isfinite(x)
    if type(x) is np.ndarray and x.dtype.kind in "fc" and x.ndim > 0:
        x_finite = x_ok.all()
        if alpha == 1.0 and x_finite:
            return x.copy()
        if (
            x_finite
            and type(state) is np.ndarray
            and state.dtype.kind in "fc"
            and state.dtype == x.dtype
            and state.ndim > 0
            and state.shape == x.shape
        ):
            state_ok = np.isfinite(state)
            if state_ok.all():
                # The usual case, finite throughout: the blend itself, in
                # place, where np.where would allocate four arrays of x's size.
                # Written as two terms, not state + alpha * (x - state): a
                # difference of two finite extremes can overflow, and the
                # two-term form keeps its rounding near alpha = 1.
                with np.errstate(invalid="ignore", over="ignore"):
                    out = state * (1.0 - alpha)
                    out += x * alpha
                return out
    with np.errstate(invalid="ignore", over="ignore"):
        out = np.where(np.isfinite(state), alpha * x + (1.0 - alpha) * state, x)
    return np.where(x_ok, out, state)
