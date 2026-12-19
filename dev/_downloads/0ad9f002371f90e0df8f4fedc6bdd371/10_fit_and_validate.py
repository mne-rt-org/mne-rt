"""
.. _tut-decoding-fit:

Fitting and validating a decoder
================================

A decoder learns, from labelled calibration trials, to tell conditions apart
in a window of data, and then gives a probability for each new window. Here it
learns left from right motor imagery, and is checked before any session: how
accurate it is, what it has learned, and how many trials and how long a
window it needs.
"""

# %%
# Calibration trials
# ------------------
# Imagining a hand movement weakens the mu rhythm (here 11 Hz) over the
# opposite motor cortex: around C4 for the left hand, C3 for the right. Each
# simulated trial is 2 s of that, on 16 channels with background noise and a
# rhythm that varies from trial to trial.

import matplotlib.pyplot as plt
import mne
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score

from mne_rt import RTDecode

mne.set_log_level("ERROR")
sfreq = 256.0
ch_names = "F3 Fz F4 FC3 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP4 P3 P4".split()
info = mne.create_info(ch_names, sfreq, ch_types="eeg")
info.set_montage("easycap-M1")
pos = np.array([info.get_montage().get_positions()["ch_pos"][ch] for ch in ch_names])


def mu_map(centre):
    """How strongly each channel sees a mu source under ``centre``."""
    return np.exp(-np.linalg.norm(pos - pos[ch_names.index(centre)], axis=1) / 0.03)


left_map, right_map = mu_map("C4"), mu_map("C3")  # what each hand's imagery weakens


def simulate_trials(n_trials, duration=2.0, seed=0):
    """Trials alternating "left" and "right", shuffled."""
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.repeat(["left", "right"], n_trials // 2))
    t = np.arange(int(duration * sfreq)) / sfreq
    X = np.empty((len(y), len(ch_names), t.size))
    for k, label in enumerate(y):
        weak = left_map if label == "left" else right_map
        strong = right_map if label == "left" else left_map
        X[k] = 8e-6 * rng.standard_normal((len(ch_names), t.size))
        for gain, where in ((6e-6, strong), (4e-6, weak)):
            freq, phase = rng.uniform(10, 12), rng.uniform(0, 2 * np.pi)
            mu = np.sin(2 * np.pi * freq * t + phase)
            X[k] += gain * rng.uniform(0.7, 1.3) * np.outer(where, mu)
    return X, y


X, y = simulate_trials(80)
print(X.shape, np.unique(y, return_counts=True))

# %%
# Fitting
# -------
# :class:`~mne_rt.RTDecode` is a scikit-learn pipeline: here
# :class:`~mne.decoding.CSP`, which finds the spatial filters whose power
# differs most between the classes and returns the log of that power, then a
# logistic regression. ``spatial_filter="scaler"`` standardises and flattens
# the window instead, for evoked responses whose shape, not power, differs.

decoder = RTDecode(info=info, spatial_filter="csp", n_components=4)
decoder.fit(X, y)
print(decoder)

# %%
# Validating
# ----------
# Accuracy on the trials the decoder was fitted on says little: it is measured
# on trials it has not seen, by cross-validation. ``decoder.pipeline`` works
# with any scikit-learn tool. Chance is 50 %.

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(decoder.pipeline, X, y, cv=cv)
print(f"Accuracy: {scores.mean():.0%} ± {scores.std():.0%}")

# %%
# What it has learned
# -------------------
# The patterns of the CSP filters show where the power that tells the classes
# apart is, the most informative first. Patterns 0 and 1 are over C3 and C4, the
# two motor cortices; the others carry little and look like noise. A decoder
# whose leading patterns are over the eyes or a temporal muscle has learned an
# artifact, and will fail when it changes.

csp = decoder.pipeline.named_steps["csp"]
fig = csp.plot_patterns(
    info, components=range(4), show=False, colorbar=False, name_format="Pattern %d"
)

# %%
# How much calibration it needs
# -----------------------------
# Accuracy rises with the number of calibration trials and with the window's
# length, as power is estimated better. The window used live must be the
# length the decoder was fitted on, so it is chosen here: long enough to
# decode, short enough for the feedback to follow the participant. Each point
# is averaged over eight simulated calibrations, as one alone varies a lot.


def accuracy(X, y):
    return cross_val_score(RTDecode(info=info).pipeline, X, y, cv=cv).mean()


seeds = range(1, 9)
n_trials = [20, 40, 80, 160]
by_trials = [np.mean([accuracy(*simulate_trials(n, seed=s)) for s in seeds]) for n in n_trials]
lengths = [0.25, 0.5, 1.0, 2.0]
calibrations = [simulate_trials(80, seed=10 + s) for s in seeds]
by_length = [
    np.mean([accuracy(Xc[:, :, : int(length * sfreq)], yc) for Xc, yc in calibrations])
    for length in lengths
]
print("trials:", dict(zip(n_trials, np.round(by_trials, 2))))
print("window:", dict(zip(lengths, np.round(by_length, 2))))

fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), layout="constrained", sharey=True)
axes[0].plot(n_trials, by_trials, "o-", color="#7E6BC4")
axes[0].set(xlabel="Calibration trials", ylabel="Accuracy", xscale="log")
axes[1].plot(lengths, by_length, "o-", color="#5DA5A4")
axes[1].set(xlabel="Window length (s)", xscale="log")
for ax, ticks in zip(axes, (n_trials, lengths)):
    ax.set_xticks(ticks, labels=[str(v) for v in ticks])
    ax.xaxis.set_minor_locator(plt.matplotlib.ticker.NullLocator())
    ax.axhline(0.5, color="0.6", lw=0.8, ls="--")
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax.spines[["top", "right"]].set_visible(False)

# %%
# On real data, the calibration is a run with cues, recorded and epoched as in
# :ref:`sphx_glr_auto_examples_decoding_ex_motor_imagery_decode.py`, and
# filtered as the session will be: the decoder sees its windows after
# ``bandpass_freq``. :ref:`tut-decoding-live` runs this decoder in a session.

# sphinx_gallery_thumbnail_path = '_static/thumbs/10_fit_and_validate.png'
