"""
.. _tut-adaptive-difficulty:

Adaptive difficulty
===================

Feedback works best when the participant succeeds often enough to stay
motivated, but not so often that the reward means nothing. Two protocols move
their threshold to hold the success rate where you set it, as the signal
changes.
"""

# %%
# A signal that changes
# ---------------------
# Here the feature is steady for 150 windows, then the participant finds a
# strategy and it steps up, then it slowly falls back as they tire.

import matplotlib.pyplot as plt
import numpy as np

from mne_rt.protocols import RLProtocol, UpDownStaircaseProtocol

rng = np.random.default_rng(1)
n = 450
t = np.arange(n)
level = np.where(t < 150, 0.0, 1.0 - 0.6 * np.clip((t - 150) / 300, 0, 1))
value = level + 0.5 * rng.standard_normal(n)


def run(protocol):
    rewarded, threshold = [], []
    for v in value:
        hit, _ = protocol.evaluate(v)
        rewarded.append(hit)
        threshold.append(protocol.current_threshold)
    return np.array(rewarded, dtype=float), np.array(threshold, dtype=float)


# %%
# A staircase
# -----------
# :class:`~mne_rt.protocols.UpDownStaircaseProtocol` is the psychophysics
# staircase: after ``n_up`` successes in a row the threshold moves a step to
# make the task harder, after ``n_down`` failures in a row a step to make it
# easier. With two successes to harden and one failure to ease, it settles
# where two successes in a row are as likely as not, a success rate of about
# 71 % (Levitt, 1971). By default the step shrinks by ``step_factor`` after
# every change of direction past the first few, to home in on a threshold;
# ``step_factor=1`` keeps it the same size, so the staircase goes on
# following the signal.
#
# An RL protocol
# --------------
# :class:`~mne_rt.protocols.RLProtocol` aims at ``target_hit_rate``
# directly: after every window it moves the threshold by its learning rate
# ``lr`` times how far the recent success rate is from the target, scaled by
# the spread of recent values. With ``epsilon`` it also rewards a small share
# of windows at random, so a participant who has stopped succeeding still
# gets some feedback. It rewards nothing for its first ``warmup_windows``.

shrinking = run(UpDownStaircaseProtocol(initial_threshold=0.0, n_up=2, n_down=1, step_size=0.2))
fixed_step = run(
    UpDownStaircaseProtocol(initial_threshold=0.0, n_up=2, n_down=1, step_size=0.1, step_factor=1)
)
rl = run(RLProtocol(initial_threshold=0.0, target_hit_rate=0.7, epsilon=0.05, rng_seed=0))

fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 7), layout="constrained")
axes[0].plot(t, value, color="0.8", lw=1, label="feature")
axes[0].plot(t, level, color="0.5", lw=1.5, label="underlying level")
for (rewarded, threshold), name, color in [
    (shrinking, "staircase, shrinking steps", "#B9B3DC"),
    (fixed_step, "staircase, fixed steps", "#7E6BC4"),
    (rl, "RL", "#E07A5F"),
]:
    axes[0].plot(t, threshold, color=color, lw=1.6, label=name)
    rate = np.convolve(rewarded, np.ones(30) / 30, mode="valid")
    axes[1].plot(t[29:], rate, color=color, lw=1.6, label=name)
axes[0].legend(frameon=False, ncols=3, fontsize=8, loc="upper left")
axes[0].set(ylabel="Feature, thresholds", ylim=(-1.6, 3.2))
axes[1].axhline(0.7, color="0.5", ls="--", lw=1)
axes[1].set(ylabel="Success, last 30", ylim=(0, 1))
axes[1].legend(frameon=False, fontsize=8, loc="lower right", ncols=3)

# %%
# The staircase with shrinking steps was still converging, at about 60 %,
# when the signal changed, and by then its step was too small to follow:
# from window 150 the participant succeeds almost every time. It suits finding a
# threshold once, at the start, after which ``max_reversals`` can freeze it.
# With fixed steps it follows the change and holds about 70 % throughout.
# The RL protocol follows too, more smoothly but more slowly: at its default
# learning rate the success rate takes about 100 windows to come back.
#
# How fast to adapt
# -----------------
# Adapting faster holds the rate more tightly, but the threshold then
# absorbs the participant's improvement: a protocol that adapts too fast
# rewards the same share of windows whatever they do, and they cannot learn
# from it. The bottom panel shows the RL protocol at three learning rates:
# 0.01 barely moves, and 0.2 follows the step within a few dozen windows but
# overshoots and swings around the level.

for lr, color in [(0.01, "#B9B3DC"), (0.05, "#E07A5F"), (0.2, "#5DA5A4")]:
    _, threshold = run(RLProtocol(initial_threshold=0.0, target_hit_rate=0.7, lr=lr, rng_seed=0))
    axes[2].plot(t, threshold, color=color, lw=1.6, label=f"lr={lr}")
axes[2].plot(t, level, color="0.5", lw=1.5)
axes[2].set(xlabel="Window", ylabel="RL threshold")
axes[2].legend(frameon=False, fontsize=8, loc="upper left")
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)

# %%
# A fixed threshold, or one adapting slowly, lets the participant see their
# progress; one adapting quickly keeps them motivated. Many protocols use a
# slow rate within a session and set the next session's start from the end
# of this one, as :class:`~mne_rt.protocols.TransferProtocol` does for
# z-scores (:ref:`tut-after-session`).
#
# :class:`~mne_rt.protocols.ThresholdProtocol` with ``adaptive=True``
# (:ref:`tut-rewarding-a-level`) follows the same rule as the RL protocol,
# over the same kind of recent history, but starts adapting from its tenth
# window, without a warm-up, and gives no random rewards.

# sphinx_gallery_thumbnail_path = '_static/thumbs/20_adaptive_difficulty.png'
