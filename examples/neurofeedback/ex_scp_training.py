"""
Slow cortical potential training
================================

Cued negativity and positivity trials, each measured from its own start, with
transfer trials that give no feedback.
"""

# %%
# The task
# --------
# In SCP training (:footcite:t:`birbaumer1990slow`) each trial cues the
# participant to shift the slow potential at Cz negative or positive, and the
# feedback shows the shift from the level at the trial's start. Transfer
# trials ask for the same with no feedback, to see whether the skill holds
# without it.
#
# The recording here is simulated: background EEG, a steady drift of the
# electrodes that adds up to more than the shifts themselves, and a participant who shifts Cz by 8 µV in the cued
# direction with feedback and by 5 µV without. Each trial lasts 6 s: the shift
# builds from 0.5 s, holds, and relaxes in the last 1.5 s.

import tempfile

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne_lsl.lsl import local_clock
from scipy.signal import lfilter

from mne_rt import RTStream
from mne_rt.protocols import ThresholdProtocol

sfreq = 250.0
ch_names = ["Fz", "C3", "Cz", "C4", "Pz"]
info = mne.create_info(ch_names, sfreq, ch_types="eeg")
info.set_montage("easycap-M1")

trial_s = 6.0
first_trial = 4.0  # leaves time for record_main's setup
trials = [
    "negativity",
    "positivity",
    "negativity_transfer",
    "positivity",
    "negativity",
    "positivity_transfer",
    "negativity",
    "positivity",
    "negativity_transfer",
    "positivity_transfer",
]
marker_id = {name: k + 1 for k, name in enumerate(sorted(set(trials)))}

rng = np.random.default_rng(1)
t = np.arange(int((first_trial + trial_s * len(trials) + 6) * sfreq)) / sfreq
data = lfilter([1.0], [1.0, -0.95], 1e-6 * rng.standard_normal((len(ch_names), t.size)))
data -= 0.4e-6 * t  # the electrodes' drift, 0.4 µV/s
shift = np.zeros_like(t)
for k, name in enumerate(trials):
    tau = t - (first_trial + k * trial_s)
    size = (5e-6 if name.endswith("transfer") else 8e-6) * (
        -1 if name.startswith("negativity") else 1
    )
    build = 1 - np.exp(-np.clip(tau - 0.5, 0, None) / 1.0)
    relax = np.clip((trial_s - tau) / 1.5, 0, 1)
    shift += np.where((tau >= 0) & (tau < trial_s), size * build * relax, 0.0)
data[ch_names.index("Cz")] += shift
data[ch_names.index("Fz")] += 0.5 * shift
data[ch_names.index("Pz")] += 0.5 * shift

# %%
# The session
# -----------
# Two instances of ``scp`` read Cz every 1 s window: one gives the level
# itself, the other, with ``baseline="trial"``, its shift from the first
# window after each trial's marker. That window ends just after the marker, so
# its level is the level as the trial starts. Each cued condition has its own
# :class:`~mne_rt.protocols.ThresholdProtocol`: negativity trials reward a
# shift below −2 µV, positivity trials one above +2 µV. ``gate_conditions``
# sends feedback only in those two, and the transfer conditions have no
# protocol, so their windows are not judged.

nf = RTStream(
    subject_id="01",
    session="01",
    subjects_dir=tempfile.mkdtemp(prefix="mne_rt_example_"),
    montage="easycap-M1",
    data_type="eeg",
    verbose=False,
)
t_start = local_clock()  # the array's first sample
nf.connect_to_array(data, info, verbose=False)
lag = local_clock() - t_start  # the markers' schedule starts this much later
onsets = [first_trial + k * trial_s - lag for k in range(len(trials))]
nf.connect_marker_array([marker_id[n] for n in trials], onsets, marker_id=marker_id)

nf.record_main(
    duration=first_trial + trial_s * len(trials) + 2,
    modality=["scp@level", "scp@trial"],
    picks=["Cz"],
    winsize=1.0,
    modality_params={"scp@trial": {"baseline": "trial"}},
    protocol={
        "scp@trial": {
            "negativity": ThresholdProtocol(threshold=-2e-6, direction="down"),
            "positivity": ThresholdProtocol(threshold=2e-6, direction="up"),
        }
    },
    gate_conditions=["negativity", "positivity"],
    signal_smoothing=1.0,
    viewers=[],
    save=(),
    verbose=False,
)

# %%
# Analysis
# --------
# Each window's time since its trial's marker comes from the windows' marker
# counts: a trial starts at the first window that counted its marker.

level = np.asarray(nf.nf_data["scp@level"]) * 1e6
shift = np.asarray(nf.nf_data["scp@trial"]) * 1e6
conditions = np.asarray(nf.window_conditions, dtype=object)
rewarded = np.asarray(nf.rewarded_data["scp@trial"])
hop = np.median(np.diff(nf.window_onsets))
times = np.asarray(nf.window_onsets) + 1.0 - nf.window_onsets[0]  # window ends

starts = np.flatnonzero(np.asarray(nf.window_marker_counts) > 0)
n_trial = int(round(trial_s / hop))  # windows per trial

colors = {"negativity": "#7E6BC4", "positivity": "#2A9D8F"}
fig, axes = plt.subplot_mosaic(
    [["top", "top"], ["left", "right"]], figsize=(9, 6), layout="constrained"
)
top, left, right = axes["top"], axes["left"], axes["right"]

top.plot(times, level, color="0.3", lw=1.4, label="Cz level")
for start, end in zip(starts, [*starts[1:], len(times) - 1]):
    name = conditions[start]
    top.axvspan(
        times[start],
        min(times[end], times[start] + trial_s),
        color=colors[name.split("_")[0]],
        alpha=0.12 if name.endswith("transfer") else 0.3,
        lw=0,
    )
top.set_title(
    "The level at Cz drifts by more than the shifts (pale: transfer trials)",
    loc="left",
    fontsize=10,
)
top.set_ylabel("µV")
top.set_xlabel("Time (s)")

summary = {}
for name in sorted(set(trials)):
    curves = np.array(
        [
            shift[s : s + n_trial]
            for s in starts
            if conditions[s] == name and s + n_trial <= len(shift)
        ]
    )
    lag_s = np.arange(curves.shape[1]) * hop
    style = "--" if name.endswith("transfer") else "-"
    left.plot(
        lag_s,
        curves.mean(axis=0),
        style,
        color=colors[name.split("_")[0]],
        lw=1.8,
        label=name.replace("_", ", "),
    )
    hold = (lag_s >= 2) & (lag_s <= 4.5)
    summary[name] = curves[:, hold].mean(axis=1)
left.axhline(0, color="0.6", lw=0.8)
left.set_title("Shift from each trial's start, averaged", loc="left", fontsize=10)
left.set_xlabel("Time since the marker (s)")
left.set_ylabel("µV")
lo, hi = left.get_ylim()
left.set_ylim(lo, hi + 0.35 * (hi - lo))
left.legend(fontsize=8, frameon=False, ncols=2, loc="upper left")

for x, (name, values) in enumerate(summary.items()):
    right.plot(
        np.full(len(values), x),
        values,
        "o",
        ms=8,
        color=colors[name.split("_")[0]],
        mfc="white" if name.endswith("transfer") else colors[name.split("_")[0]],
    )
right.axhline(0, color="0.6", lw=0.8)
right.set_xticks(range(len(summary)), [n.replace("_", "\n") for n in summary], fontsize=8)
right.set_xlim(-0.5, len(summary) - 0.5)
right.set_title("Each trial's shift, 2 to 4.5 s", loc="left", fontsize=10)
right.set_ylabel("µV")
for ax in (top, left, right):
    ax.spines[["top", "right"]].set_visible(False)

for name, values in summary.items():
    print(f"{name:>20}: {', '.join(f'{v:+.1f}' for v in values)} µV")
for name in ("negativity", "positivity"):
    judged = conditions == name
    print(f"{name}: {rewarded[judged].mean():.0%} of its windows rewarded")

# %%
# What it shows
# -------------
# The level at Cz drifts by more than the shifts the participant makes, so a
# threshold on the level itself would reward the drift. Measured from each
# trial's start, negativity and positivity trials separate clearly, and the
# transfer trials show the same shifts, smaller, with no feedback at all: the
# simulated participant carries part of the skill over. In a real study the
# transfer trials are the ones that tell whether training worked.
#
# The drift within a trial remains: about 1 µV by the middle of a trial here,
# which makes every negativity trial look that much larger and every
# positivity trial that much smaller.
#
# References
# ----------
# .. footbibliography::

# sphinx_gallery_thumbnail_path = '_static/thumbs/ex_scp_training.png'
