"""
.. _tut-schedules-controls:

Two bands, schedules and sham
=============================

Three protocols wrap others: one rewards two bands together, one releases
only some of the rewards earned, and one replaces some with rewards earned
earlier, as a sham control.
"""

# %%
# Two bands at once
# -----------------
# Many protocols train two bands in opposite directions: alpha up and theta
# down, or SMR up and theta down.
# :class:`~mne_rt.protocols.MultiBandProtocol` holds one protocol for each
# and rewards a window when both succeed (``require_both=True``) or either
# does.
#
# Its ``evaluate`` takes the two values, so it is not passed to
# :meth:`~mne_rt.RTStream.record_main`, which gives a protocol one value per
# window: run it after the session on two traces of ``nf.nf_data``, or in a
# loop of your own. Here the two traces are made up: alpha and theta power,
# each with its own slow changes.

import matplotlib.pyplot as plt
import numpy as np

from mne_rt.protocols import (
    MultiBandProtocol,
    OperantProtocol,
    ShamProtocol,
    ThresholdProtocol,
    ZScoreProtocol,
)

rng = np.random.default_rng(2)
n = 300
t = np.arange(n)
alpha = np.exp(0.4 * np.sin(2 * np.pi * t / 90) + 0.25 * rng.standard_normal(n))
theta = np.exp(0.4 * np.sin(2 * np.pi * t / 70 + 1) + 0.25 * rng.standard_normal(n))

both = MultiBandProtocol(
    protocol_up=ZScoreProtocol(direction="up", warmup_windows=20),
    protocol_down=ZScoreProtocol(direction="down", warmup_windows=20),
    up_label="alpha",
    down_label="theta",
)
rewarded = np.array([both.evaluate(a, th)[0] for a, th in zip(alpha, theta)])

fig, ax = plt.subplots(figsize=(8, 2.8), layout="constrained")
ax.plot(t, alpha, color="#7E6BC4", lw=1.2, label="alpha (reward up)")
ax.plot(t, theta, color="#E07A5F", lw=1.2, label="theta (reward down)")
ax.plot(t[rewarded], np.full(rewarded.sum(), 0.15), "|", color="#5DA5A4", ms=10, label="rewarded")
ax.set(xlabel="Window", ylabel="Power", title=f"Both bands: {rewarded.mean():.0%} rewarded")
ax.legend(frameon=False, fontsize=8, ncols=3, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)

# %%
# Rewarded windows gather where alpha is high and theta low at once. With
# two criteria together, fewer windows succeed than with either alone, so
# set each one's threshold lower than for a single band.
#
# Reinforcement schedules
# -----------------------
# :class:`~mne_rt.protocols.OperantProtocol` wraps any protocol and releases
# only some of the rewards it earns, following a schedule of operant
# conditioning. Partial reinforcement makes a learned response last longer
# once the rewards stop.
#
# .. list-table::
#    :header-rows: 1
#    :widths: 18 82
#
#    * - ``schedule``
#      - Releases a reward
#    * - ``"FR"``
#      - on every ``ratio``-th success (fixed ratio)
#    * - ``"VR"``
#      - after a varying number of successes, ``ratio`` on average
#    * - ``"FI"``
#      - on the first success once ``interval`` seconds have passed
#    * - ``"VI"``
#      - as FI, with intervals of ``interval`` seconds on average
#
# The interval schedules count seconds on the computer's clock, so they work
# in a session but not on values fed in all at once, as below.

base = dict(threshold=1.0, direction="up")
earned = np.array([ThresholdProtocol(**base).evaluate(a)[0] for a in alpha])
schedules = {
    "FR 3": OperantProtocol(ThresholdProtocol(**base), schedule="FR", ratio=3),
    "VR 3": OperantProtocol(ThresholdProtocol(**base), schedule="VR", ratio=3, rng_seed=0),
}

fig, ax = plt.subplots(figsize=(8, 2.2), layout="constrained")
ax.plot(t[earned], np.full(earned.sum(), 2), "|", color="0.6", ms=9)
for row, (name, protocol) in enumerate(schedules.items()):
    released = np.array([protocol.evaluate(a)[0] for a in alpha])
    ax.plot(t[released], np.full(released.sum(), 1 - row), "|", color="#5DA5A4", ms=9)
    print(f"{name}: {released.sum()} of {earned.sum()} successes rewarded")
ax.set(yticks=[2, 1, 0], yticklabels=["earned", *schedules], xlabel="Window", ylim=(-0.6, 2.6))
ax.spines[["top", "right", "left"]].set_visible(False)

# %%
# Sham feedback
# -------------
# A sham condition gives the same kind of feedback, unrelated to the
# participant's brain, to separate the effect of the neurofeedback from that
# of the setting. :class:`~mne_rt.protocols.ShamProtocol` wraps any protocol
# and, on a share ``sham_rate`` of windows, replaces its result with one
# drawn at random from its recent results. The rewards keep about the same
# rate and sizes, so the participant cannot easily tell, but on sham windows
# they no longer follow the signal. It draws only from past windows, the
# last ``buffer_len`` (60 by default), so a sham never returns the window's
# own result; a sham on the very first window gives no reward.
#
# Here, the real rewards go with high alpha; on the sham windows, rewarded
# and unrewarded windows have about the same alpha.

sham = ShamProtocol(ZScoreProtocol(direction="up", warmup_windows=20), sham_rate=0.5, rng_seed=0)
rewarded = np.array([sham.evaluate(a)[0] for a in alpha])
is_sham = np.array(sham.sham_log)

fig, ax = plt.subplots(figsize=(5, 3), layout="constrained")
for k, (mask, name) in enumerate([(~is_sham, "real"), (is_sham, "sham")]):
    mask = mask & (t >= 20)  # after the z-score's warm-up
    for hit, color in [(True, "#5DA5A4"), (False, "0.7")]:
        sel = mask & (rewarded == hit)
        x = k + (0.15 if hit else -0.15) + 0.04 * rng.standard_normal(sel.sum())
        ax.plot(
            x,
            alpha[sel],
            ".",
            color=color,
            ms=4,
            label=("rewarded" if hit else "not") if k == 0 else None,
        )
ax.set(xticks=[0, 1], xticklabels=["real windows", "sham windows"], ylabel="Alpha power")
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)

# %%
# ``sham_log`` records which windows were sham, for the analysis; save it
# with the session, and keep it from whoever runs the session if the study
# is double blind.
#
# A stricter control replays another participant's whole feedback, a yoked
# sham. MNE-RT does not do this yet; it is on the roadmap.
#
# The tenth protocol, :class:`~mne_rt.protocols.TransferProtocol`, starts a
# z-score from a previous session's statistics; :ref:`tut-after-session`
# runs it.

# sphinx_gallery_thumbnail_path = '_static/thumbs/30_schedules_and_controls.png'
