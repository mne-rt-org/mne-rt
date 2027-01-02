"""
Combining features into one feedback value
==========================================

A protocol judges one value per window, but a training goal can involve more
than one feature: more alpha *and* more beta against theta, say. A
:class:`~mne_rt.combiners.FeatureCombiner` reduces the features to one value,
each window, which is then judged, sent and saved as one more trace. This
example runs a session with two features and compares three combiners on the
same windows: a weighted sum, a distance from the baseline, and weights
learned from labelled windows.
"""

# %%
# A stream with rest and focus blocks
# -----------------------------------
# One minute of simulated EEG: 20 s of rest, in which both warm-ups below
# fall, then focus and rest in turn in 10 s blocks. In focus blocks alpha
# (10 Hz) grows by a third and theta (6 Hz) shrinks by a quarter, so the two
# features the session computes both rise: alpha power, and the ratio of beta
# (20 Hz) to theta power.

import tempfile
import time

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne_lsl.lsl import local_clock
from sklearn.linear_model import Ridge

from mne_rt import RTStream
from mne_rt.combiners import LearnedCombiner, WeightedSumCombiner, ZScoredNormCombiner

sfreq, duration = 256.0, 60.0
ch_names = ["Fz", "C3", "Cz", "C4", "P3", "Pz", "P4", "Oz"]
info = mne.create_info(ch_names, sfreq, ch_types="eeg")
info.set_montage("easycap-M1")

rng = np.random.default_rng(7)
t = np.arange(int(duration * sfreq)) / sfreq
focus = (t >= 20) & ((t // 10) % 2 == 0)
ramp = np.hanning(int(sfreq))  # one-second transitions between blocks
alpha = np.convolve(np.where(focus, 6.0, 4.5), ramp / ramp.sum(), "same")
theta = np.convolve(np.where(focus, 4.5, 6.0), ramp / ramp.sum(), "same")
data = np.empty((len(ch_names), t.size))
for row in range(len(ch_names)):
    phase = rng.uniform(0, 2 * np.pi, 3)
    data[row] = (
        alpha * np.sin(2 * np.pi * 10 * t + phase[0])
        + theta * np.sin(2 * np.pi * 6 * t + phase[1])
        + 3.0 * np.sin(2 * np.pi * 20 * t + phase[2])
        + 8.0 * rng.standard_normal(t.size)
    )
data *= 1e-6

# %%
# The session, with a weighted sum
# --------------------------------
# :class:`~mne_rt.combiners.WeightedSumCombiner` adds the features with the
# weights given, divided by the sum of the weights' sizes; a negative weight
# would subtract its feature. Alpha power is in V², around
# 1e-11, and the ratio is around 1: added as they are, the ratio would be
# all of the sum. ``normalize`` z-scores each feature first, against its
# first 10 windows, so both count in standard deviations. Until then the
# combined value is held at 0.

nf = RTStream(
    subject_id="01",
    session="01",
    subjects_dir=tempfile.mkdtemp(prefix="mne_rt_example_"),
    montage="easycap-M1",
    data_type="eeg",
    verbose=False,
)
t_start = local_clock()
nf.connect_to_array(data, info, n_repeat=np.inf, verbose=False)
# Until the stream's buffer holds a whole window, a window starts with zeros,
# which would enter the z-score's warm-up: wait for one.
time.sleep(1.5)
nf.record_main(
    duration=duration,
    modality=["sensor_power", "band_ratio"],
    modality_params={"band_ratio": {"frange_1": (13, 30), "frange_2": (4, 8)}},
    winsize=1.0,
    normalize={"warmup": 10},
    signal_smoothing=1.0,
    combiner=WeightedSumCombiner({"sensor_power": 0.5, "band_ratio": 0.5}),
    viewers=[],
    save=(),
    verbose=False,
)

# %%
# Each window's place in the stream, and its block. A window running past the
# stream's end, where it starts over, is left out.

onsets = np.asarray(nf.window_onsets)
start = onsets - t_start
ok = np.isfinite(onsets) & (start <= duration - 1.0)
centre = start + 0.5
in_focus = (centre >= 20) & ((centre // 10) % 2 == 0)
power = np.asarray(nf.nf_data["sensor_power"])
ratio = np.asarray(nf.nf_data["band_ratio"])
weighted = np.asarray(nf.nf_data["combined"])

# %%
# The same windows, other combiners
# ---------------------------------
# ``record_main`` gives its combiner each window's values once they are
# z-scored: from each feature's 10th value on, the first the z-score gives.
# Giving the same values to two other combiners, window by window, shows what
# each would have fed back in the same session.
#
# :class:`~mne_rt.combiners.ZScoredNormCombiner` z-scores each feature against
# its own first windows and returns their Euclidean norm over √n: how far the
# window is from those first windows, in any direction. It rises in focus
# blocks as the weighted sum does, but it would rise as much if a feature
# fell: it measures a change, not a direction. During its own warm-up, its
# first 10 windows, it gives 0.

# Counted as record_main counts them: a window with no value (NaN) does not
# count towards the warm-up.
warm = (np.cumsum(np.isfinite(power)) >= 10) & (np.cumsum(np.isfinite(ratio)) >= 10)
values = [{"sensor_power": p, "band_ratio": r} for p, r in zip(power, ratio)]
distance = np.full(len(values), np.nan)
norm = ZScoredNormCombiner(["sensor_power", "band_ratio"], warmup=10)
for i in np.flatnonzero(warm):
    distance[i] = norm.combine(values[i])

# %%
# :class:`~mne_rt.combiners.LearnedCombiner` predicts the value with a fitted
# scikit-learn model. Here a ridge regression learns, from the first 30 s,
# which weights best tell focus (1) from rest (0); the last 30 s show what
# it gives on windows it did not see. In a study, the model would be fitted
# on a calibration run and given to the next run's ``combiner=``.

fit = warm & ok & (start < 30)
X = np.c_[power, ratio]
model = Ridge(alpha=1.0).fit(X[fit], in_focus[fit].astype(float))
learned_combiner = LearnedCombiner(["sensor_power", "band_ratio"], model)
learned = np.full(len(values), np.nan)
for i in np.flatnonzero(warm):
    learned[i] = learned_combiner.combine(values[i])
print(f"Learned weights: alpha power {model.coef_[0]:.3f}, beta/theta {model.coef_[1]:.3f}")

# %%
# The three side by side
# ----------------------
# Shaded: the focus blocks. The learned combiner's first 30 s are the windows
# it was fitted on.

traces = [
    ("alpha power (z)", power, "#2F6F8F"),
    ("beta/theta (z)", ratio, "#C2703D"),
    ("weighted sum", weighted, "#444444"),
    ("distance from baseline", distance, "#444444"),
    ("learned (ridge)", learned, "#444444"),
]
shown = ok & warm
fig, axes = plt.subplots(len(traces), 1, figsize=(9, 8), sharex=True, layout="constrained")
for ax, (label, series, colour) in zip(axes, traces):
    for block_start in (20, 40):
        ax.axvspan(block_start, block_start + 10, color="0.92", lw=0)
    ax.plot(centre[shown], series[shown], "o-", color=colour, ms=3, lw=1)
    ax.set_ylabel(label, rotation=0, ha="right", va="center")
    ax.spines[["top", "right"]].set_visible(False)
axes[-1].axvline(30, color="0.5", ls=":", lw=1)
axes[-1].set_xlabel("Time in the stream (s)")

for name, series in [("weighted sum", weighted), ("distance", distance), ("learned", learned)]:
    late = ok & warm & (start >= 30)
    print(
        f"{name:>12}: focus {np.mean(series[late & in_focus]):6.2f}, "
        f"rest {np.mean(series[late & ~in_focus]):6.2f}"
    )

# %%
# Which to use
# ------------
# - A **weighted sum** when you know how the features should count, with
#   ``normalize`` when their units differ.
# - The **distance from baseline** to reward any change from the start of the
#   run, whichever way it goes.
# - A **learned** combiner when a calibration run has labelled windows and the
#   weights should come from the data. A linear model's
#   :meth:`~mne_rt.combiners.LearnedCombiner.contributions` give each
#   feature's part of the value, which the NF window draws.
#
# :class:`~mne_rt.combiners.GeometricMeanCombiner` is for features that are
# positive and multiply, such as powers; it cannot take z-scores, which can
# be negative.

# sphinx_gallery_thumbnail_path = '_static/thumbs/ex_combining_features.png'
