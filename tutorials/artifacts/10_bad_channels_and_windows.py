"""
.. _tut-bad-channels-windows:

Bad channels and bad windows
============================

Before correcting artifacts, find what cannot be corrected: channels that
record nothing useful, and windows too disturbed to trust. Both detectors
here work window by window, as the data arrive.
"""

# %%
# A recording with four bad channels
# ----------------------------------
# Neighbouring electrodes record much the same activity, because the skull
# spreads each source over the scalp. The simulated EEG below has that: ten
# sources with smooth maps, an alpha rhythm at the back, and a little noise of
# each electrode's own. Four channels then go wrong, each in its own way:
#
# - **T7** is flat: its electrode is unplugged.
# - **O2** is noisy: it moves on the head.
# - **F8** picks up line noise at 50 Hz.
# - **C4** has lost contact and records a signal of its own, with the same
#   amplitude and spectrum as its neighbours but unlike theirs.

import matplotlib.pyplot as plt
import mne
import numpy as np
from matplotlib.patches import Patch
from scipy.signal import butter, sosfiltfilt

from mne_rt.preprocessing import BadChannelDetector, RiemannianPotatoDetector

mne.set_log_level("ERROR")
sfreq = 256.0
montage = mne.channels.make_standard_montage("standard_1020")
ch_names = [
    "Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "T7",
    "C3", "Cz", "C4", "T8", "CP5", "CP1", "CP2", "CP6", "P7", "P3", "Pz", "P4",
    "P8", "PO3", "PO4", "O1", "Oz", "O2", "TP9", "TP10",
]  # fmt: skip
info = mne.create_info(ch_names, sfreq, "eeg")
info.set_montage(montage)
pos = np.array([info["chs"][i]["loc"][:3] for i in range(len(ch_names))])

rng = np.random.default_rng(1)


def pink(n_signals, n_samples):
    """Noise whose power falls as 1/f, as the EEG background does."""
    spectrum = np.fft.rfft(rng.standard_normal((n_signals, n_samples)), axis=1)
    f = np.fft.rfftfreq(n_samples, 1 / sfreq)
    spectrum /= np.sqrt(np.maximum(f, 1.0))
    out = np.fft.irfft(spectrum, n=n_samples, axis=1)
    return out / out.std(axis=1, keepdims=True)


centres = pos[rng.choice(len(pos), 10, replace=False)]
maps = np.exp(-(np.linalg.norm(pos[:, None] - centres[None], axis=2) ** 2) / 0.09**2)


def simulate(duration):
    """The same ten sources, with new time courses."""
    n = int(duration * sfreq)
    t = np.arange(n) / sfreq
    brain = 8e-6 * maps @ pink(10, n) / np.sqrt(maps.sum(axis=1, keepdims=True))
    back = np.exp(-(np.linalg.norm(pos - pos[ch_names.index("Oz")], axis=1) ** 2) / 0.08**2)
    alpha = np.sin(2 * np.pi * 10 * t) * (1 + 0.5 * np.sin(2 * np.pi * t / 7))
    return brain + 10e-6 * np.outer(back, alpha) + 1.5e-6 * rng.standard_normal((len(pos), n))


data = simulate(30.0)
n = data.shape[1]
t = np.arange(n) / sfreq
idx = {ch: ch_names.index(ch) for ch in ("T7", "O2", "F8", "C4")}
data[idx["T7"]] = 1e-9 * rng.standard_normal(n)
data[idx["O2"]] += 60e-6 * sosfiltfilt(butter(4, 3, fs=sfreq, output="sos"), pink(1, n))[0]
data[idx["F8"]] += 30e-6 * np.sin(2 * np.pi * 50 * t)
own = pink(1, n)[0]
data[idx["C4"]] = data[idx["C4"]].std() * own

# %%
# Finding them window by window
# -----------------------------
# :class:`~mne_rt.preprocessing.BadChannelDetector` checks each window with four
# criteria: a channel is **flat** when its RMS is below ``flat_threshold``;
# its **variance** is an outlier among the channels (robust z-score); its
# **correlation** with its nearest neighbours is low (this needs channel
# positions); its share of power above ``hf_cutoff`` is an outlier (**HF
# noise**). A channel is declared bad once it has been flagged in at least
# ``min_bad_frac`` of the last ``history_windows`` windows, so a single
# disturbed window does not exclude it, and it comes back once it recovers.
#
# Here each criterion runs alone, then all together, on 1 s windows every
# 0.5 s.

win, hop = int(sfreq), int(sfreq / 2)
for method in ("flat", "variance", "correlation", "hf_noise", "all"):
    detector = BadChannelDetector(info, method=method)
    for start in range(0, n - win + 1, hop):
        bads = detector.update(data[:, start : start + win])
    print(f"{method:>12}: {bads}")

# %%
# Each criterion catches the fault it is made for, and some catch others too:
# the flat channel's tiny noise has a high share of high frequencies, and
# line noise raises a channel's variance. C4 is caught by its correlation
# alone. The scores, the share of recent windows in which each
# channel was flagged, show how clear-cut each decision is.

scores = np.array([detector.get_scores()[ch] for ch in ch_names])
fig, ax = plt.subplots(figsize=(3.4, 3.2), layout="constrained")
im, _ = mne.viz.plot_topomap(
    scores, info, axes=ax, show=False, cmap="Reds", vlim=(0, 1), contours=0,
    names=[ch if ch in bads else "" for ch in ch_names],
)  # fmt: skip
fig.colorbar(im, ax=ax, shrink=0.7, label="Flagged share")
ax.set_title("Bad-channel scores", fontsize=10)

# %%
# Channels bad from the start are best found on the baseline and left out of
# the session (see the end of this tutorial). Interpolating them with :meth:`mne.io.Raw.interpolate_bads` is an offline
# step: done live, it would have to be recomputed each time the list
# changes.

# %%
# Bad windows: the Riemannian potato
# ----------------------------------
# A window can be disturbed on every channel at once: a blink, a movement, a
# burst of muscle activity. :class:`~mne_rt.preprocessing.RiemannianPotatoDetector`
# summarises each window by the covariance of its channels and measures how
# far it lies from the covariances of clean calibration windows, along the
# geometry these matrices live on. A distance more than ``threshold``
# standard deviations from the clean ones marks the window as an artifact.
#
# It is fitted on 30 clean windows, then tested on 60 new ones, a quarter of
# which carry a blink, an electrode pop or a burst of muscle activity.

good = [ch for ch in ch_names if ch not in idx]  # the bad channels are left out
picks = [ch_names.index(ch) for ch in good]
calib = simulate(30.0)[picks]
potato = RiemannianPotatoDetector(threshold=3.0)
potato.fit(np.stack([calib[:, i : i + win] for i in range(0, calib.shape[1] - win + 1, win)]))

test = simulate(60.0)[picks]
tw = np.arange(win) / sfreq
front = pos[[ch_names.index("Fp1"), ch_names.index("Fp2")]].mean(axis=0)
frontal = np.exp(-np.linalg.norm(pos[picks] - front, axis=1) / 0.04)
temporal = np.isin(good, ["T8", "TP10", "FC6", "CP6", "P8"])
kinds = {}
for w in rng.choice(60, 15, replace=False):
    kind = ("blink", "pop", "muscle")[len(kinds) % 3]
    seg = test[:, w * win : (w + 1) * win]
    if kind == "blink":
        seg += np.outer(frontal, 150e-6 * np.exp(-0.5 * ((tw - 0.5) / 0.08) ** 2))
    elif kind == "pop":
        seg[rng.integers(len(good))] += 100e-6 * (tw > 0.4) * np.exp(-(tw - 0.4) / 0.2)
    else:
        burst = sosfiltfilt(
            butter(4, [30, 100], "bandpass", fs=sfreq, output="sos"), rng.standard_normal(win)
        )
        seg[temporal] += 20e-6 * burst / burst.std()
    kinds[int(w)] = kind

z = np.array([potato.detect(test[:, w * win : (w + 1) * win])[1] for w in range(60)])
colors = {"blink": "#E07A5F", "pop": "#7E6BC4", "muscle": "#5DA5A4"}
fig, ax = plt.subplots(figsize=(8, 2.8), layout="constrained")
ax.bar(range(60), z, color=[colors.get(kinds.get(w), "0.75") for w in range(60)])
ax.axhline(potato.threshold, color="k", lw=0.8, ls="--")
handles = [Patch(color=c, label=k) for k, c in {**colors, "clean": "0.75"}.items()]
ax.set(xlabel="Window", ylabel="Distance (z)")
ax.legend(handles=handles, frameon=False, fontsize=8, ncols=4, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
caught = np.mean([z[w] > potato.threshold for w in kinds])
false = np.mean([z[w] > potato.threshold for w in range(60) if w not in kinds])
print(f"Artifact windows caught: {caught:.0%}; clean windows flagged: {false:.0%}")

# %%
# Windows outside the potato are best skipped rather than corrected: the
# feedback for them holds at its last value.
#
# In a session
# ------------
# :meth:`~mne_rt.RTStream.find_bad_channels`, called right after the baseline,
# runs the bad-channel detector over it and leaves the channels it finds out of
# everything that follows. During the session, ``track`` runs both detectors on
# each window::
#
#     nf.record_baseline(baseline_duration=60)
#     nf.find_bad_channels()
#     nf.record_main(
#         duration=300,
#         track={"bad_channels": True, "bad_windows": {"threshold": 3.0}},
#     )
#
# ``"bad_windows"`` fits the potato on the baseline; a window outside it gives
# no feedback and is saved as ``n/a``, with a ``rejected`` column in the table.
# ``"bad_channels"`` reports a channel that goes bad mid-session, which stays in
# the analysis: what was fitted on the channels needs it.

# sphinx_gallery_thumbnail_path = '_static/thumbs/10_bad_channels_and_windows.png'
