"""
.. _tut-rewarding-a-level:

Rewarding a level
=================

A protocol decides, window by window, whether the feature earned a reward.
This tutorial runs the four protocols that compare the value with a level:
fixed, relative to the participant's own values, or a trend.
"""

# %%
# What a protocol does
# --------------------
# Every protocol has the same small interface. ``evaluate(value)`` takes one
# window's value and returns ``(rewarded, magnitude)``: whether the window
# earned a reward, and how far past the criterion it was, for feedback that
# grows with success. ``current_threshold`` is the level it compares with,
# drawn live on :class:`~mne_rt.viz.NFPlot`, and ``reset()`` starts it again.
#
# In a session, pass it to :meth:`~mne_rt.RTStream.record_main` and it runs
# on every window::
#
#     nf.record_main(
#         duration=300, modality="sensor_power", protocol=ZScoreProtocol(direction="up")
#     )
#
# Here, to compare protocols on exactly the same values, we call
# ``evaluate`` ourselves on a feature trace: 5 minutes of alpha power, one
# value a second, that drifts, fluctuates, and rises as the participant
# learns.

import matplotlib.pyplot as plt
import numpy as np

from mne_rt.protocols import (
    LinearTrendProtocol,
    PercentileProtocol,
    ThresholdProtocol,
    ZScoreProtocol,
)

rng = np.random.default_rng(0)
n = 300
t = np.arange(n)
learning = 0.6 * t / n  # the participant improves
drift = 0.3 * np.sin(2 * np.pi * t / 120)  # slow changes in state
power = np.exp(learning + drift + 0.25 * rng.standard_normal(n))


def run(protocol, values=power):
    """Feed each value to the protocol; keep the rewards and its threshold."""
    rewarded, threshold = [], []
    for value in values:
        hit, _magnitude = protocol.evaluate(value)
        rewarded.append(hit)
        threshold.append(protocol.current_threshold)
    return np.array(rewarded), np.array(threshold, dtype=float)


def show(ax, title, rewarded, threshold=None):
    ax.plot(t, power, color="0.75", lw=1)
    ax.plot(t[rewarded], power[rewarded], ".", color="#5DA5A4", ms=4)
    if threshold is not None:
        ax.plot(t, threshold, color="#E07A5F", lw=1.6)
    ax.set_title(f"{title}: {rewarded.mean():.0%} rewarded", loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)


# %%
# A fixed threshold
# -----------------
# :class:`~mne_rt.protocols.ThresholdProtocol` rewards every value above
# ``threshold``. It is the easiest to explain to a participant and to report,
# but the share rewarded follows the signal: here it climbs as the
# participant improves, so the task grows easier. With ``adaptive=True`` the
# threshold moves to hold ``target_hit_rate`` instead, by ``adapt_rate``
# times the spread of recent values per window; at the default 0.05 it is
# too slow for this trace, so here it is 0.2.

fixed = run(ThresholdProtocol(threshold=1.5, direction="up"))
adaptive = run(ThresholdProtocol(threshold=1.5, adaptive=True, target_hit_rate=0.4, adapt_rate=0.2))

fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 4.5), layout="constrained")
show(axes[0], "fixed threshold", *fixed)
show(axes[1], "adaptive threshold, target 40 %", *adaptive)
axes[1].set_xlabel("Window")

# %%
# Relative to the participant
# ---------------------------
# Two protocols set the level from the participant's own recent values, so
# the same settings suit anyone, whatever the units or the amplifier.
#
# * :class:`~mne_rt.protocols.ZScoreProtocol` rewards values more than
#   ``zscore_threshold`` standard deviations above the running mean of all
#   values so far. It needs ``warmup_windows`` values first, and rewards none
#   until then.
# * :class:`~mne_rt.protocols.PercentileProtocol` rewards values above a
#   percentile of the last ``history_len`` values: with ``percentile=75``,
#   about a quarter of windows while the signal is steady, more while it
#   rises above its recent past.
#
# The z-score's mean includes the whole session, so it lags behind learning
# and the reward rate rises as the participant improves. The percentile
# forgets values older than its history, so its level climbs with the
# participant: one who improves is asked to improve further.

zscore = run(ZScoreProtocol(direction="up", warmup_windows=20, zscore_threshold=0.5))
percentile = run(PercentileProtocol(percentile=75, direction="up", history_len=60))

fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 4.5), layout="constrained")
show(axes[0], "z-score above 0.5", *zscore)
show(axes[1], "above the 75th percentile of the last 60", *percentile)
axes[1].set_xlabel("Window")

# %%
# A trend
# -------
# :class:`~mne_rt.protocols.LinearTrendProtocol` rewards a rising slope over
# the last ``window`` values rather than a level, for training that should
# reward sustained change. It has no threshold to draw, so its
# ``current_threshold`` is ``None``. Here it rewards the rising halves of the
# slow drift.

trend, _ = run(LinearTrendProtocol(direction="up", window=20))
fig, ax = plt.subplots(figsize=(8, 2.4), layout="constrained")
show(ax, "rising over the last 20 windows", trend)
ax.set_xlabel("Window")

# %%
# Choosing among them
# -------------------
# .. list-table::
#    :header-rows: 1
#    :widths: 26 74
#
#    * - Protocol
#      - Use it when
#    * - Threshold, fixed
#      - The level has a meaning of its own, or the study must report one
#    * - Threshold, adaptive
#      - A steady reward rate matters more than a fixed criterion
#    * - Z-score
#      - The participant should see their improvement over the session
#    * - Percentile
#      - Difficulty should keep pace with the participant
#    * - Linear trend
#      - Sustained change, rather than any level, is the goal
#
# All but the fixed threshold learn from the session, so their first windows
# reward differently from the rest; a baseline or a warm-up absorbs that.
# Every protocol also takes ``direction="down"``, to reward lower values,
# and ``smoothing``, which averages values before comparing them. Note that
# here ``smoothing`` is the weight of the previous values, 0 for none, while
# ``signal_smoothing`` in :meth:`~mne_rt.RTStream.record_main` is the weight
# of the new value.

# sphinx_gallery_thumbnail_path = '_static/thumbs/10_rewarding_a_level.png'
