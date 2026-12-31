"""
Electrodes or regions
=====================

Alpha from the left and the right occipital cortex, in turns: each scalp
electrode picks up both, while source power separates them.
"""

# %%
# Two regions, in turns
# ---------------------
# :func:`~mne_rt.simulation.simulate_label_rhythm` places a 10 Hz rhythm in a region of the
# ``fsaverage`` template brain and projects it to 64 EEG electrodes. Here the
# left lateral occipital region has 10 s bursts every 20 s, and the right one
# has its bursts in between, so exactly one of them is active at a time after
# the first 20 s, which are left quiet for the baseline. The first run fetches
# ``fsaverage`` (about 700 MB).

import tempfile

import matplotlib.pyplot as plt
import numpy as np
from mne.time_frequency import psd_array_welch
from mne_lsl.lsl import local_clock

from mne_rt import RTStream
from mne_rt.simulation import simulate_label_rhythm

bursts = dict(frequency=10.0, amplitude=40.0, duration=10.0, gap_duration=20.0)
raws = [
    simulate_label_rhythm(
        brain_label=f"lateraloccipital-{hemi}",
        n_repetition=4,
        start=start,
        add_eog_artifacts=False,
        verbose=False,
        **bursts,
    )
    for hemi, start in (("lh", 20.0), ("rh", 30.0))
]
n = min(raw.n_times for raw in raws)
data = raws[0].get_data()[:, :n] + raws[1].get_data()[:, :n]
info = raws[0].info
sfreq = info["sfreq"]

# %%
# The session
# -----------
# The baseline, during the quiet first 15 s, gives the noise covariance of the
# inverse model, as in :ref:`tut-source-space`. Two instances of
# ``source_power`` then measure alpha in the left and the right lateral
# occipital regions, every 2 s window.

nf = RTStream(
    subject_id="01",
    session="01",
    subjects_dir=tempfile.mkdtemp(prefix="mne_rt_example_"),
    montage="biosemi64",
    data_type="eeg",
    verbose=False,
)
t_start = local_clock()  # the stream's clock as it starts
nf.connect_to_array(data, info, n_repeat=np.inf, verbose=False)
nf.record_baseline(baseline_duration=15, verbose=False)

regions = {"left": "lateraloccipital-lh", "right": "lateraloccipital-rh"}
nf.record_main(
    duration=40,
    modality=[f"source_power@{side}" for side in regions],
    winsize=2.0,
    signal_smoothing=1.0,
    modality_params={f"source_power@{side}": {"rois": [roi]} for side, roi in regions.items()},
    viewers=[],
    save=(),
    verbose=False,
)

# %%
# What the electrodes see
# -----------------------
# Each window's alpha power at O1 and O2, over the left and the right
# hemisphere, is computed from the stream's own samples as ``sensor_power``
# with ``picks=["O1"]`` would compute it. Each electrode follows the region on
# its own side most, but not only it: each region's field reaches both, so O1
# keeps about a fifth of its peak during the right region's bursts, and O2
# nearly half during the left's. Each region's source power stays at about 1%
# of its peak during the other region's bursts.

winsize = 2.0
onsets = np.asarray(nf.window_onsets)
ok = np.isfinite(onsets)  # a window taken before its timestamps arrived has none
onsets = onsets[ok]
period = n / sfreq
stream_time = (onsets - t_start) % period  # each window's start, in the array
active = np.where(((stream_time + winsize / 2) // 10) % 2 == 0, "left", "right")
active[stream_time + winsize / 2 < 20] = "none"

picks = [info["ch_names"].index(ch) for ch in ("O1", "O2")]
starts = np.round(stream_time * sfreq).astype(int)
segment = np.arange(int(winsize * sfreq))


def alpha_power(x):
    """Each row's 8-13 Hz power (V²), estimated as sensor_power does by default:
    Welch, 256-sample Hann segments overlapping by half."""
    n_fft = min(256, x.shape[-1])
    psd, freqs = psd_array_welch(
        x, sfreq, fmin=8, fmax=13, n_fft=n_fft, n_overlap=n_fft // 2, window="hann", verbose=False
    )
    return psd.sum(axis=-1) * (freqs[1] - freqs[0])


electrodes = {
    ch: np.array(
        [alpha_power(data[[k]].take(s + segment, axis=1, mode="wrap"))[0] for s in starts]
    )
    for ch, k in zip(("O1", "O2"), picks)
}
sources = {
    f"{side} region": np.asarray(nf.nf_data[f"source_power@{side}"])[ok] for side in regions
}

session_time = onsets - onsets[0]
fig, axes = plt.subplots(2, 1, figsize=(8, 5), sharex=True, layout="constrained")
for ax, traces, title in (
    (axes[0], electrodes, "Electrodes: alpha power"),
    (axes[1], sources, "Regions: source power"),
):
    for k, (name, values) in enumerate(traces.items()):
        ax.plot(
            session_time,
            values / values.max(),
            lw=1.6,
            color=["#7E6BC4", "#2A9D8F"][k],
            label=name,
        )
    is_left = np.r_[False, active == "left", False].astype(int)
    for a, b in np.flatnonzero(np.diff(is_left)).reshape(-1, 2):
        ax.axvspan(session_time[a], session_time[b - 1] + 1.0, color="0.92", lw=0)
    ax.set_title(title, loc="left", fontsize=10)
    ax.set_ylabel("of its peak")
    ax.set_ylim(0, 1.08)
    ax.legend(loc="lower left", fontsize=8, frameon=True, framealpha=0.9, ncols=2)
    ax.spines[["top", "right"]].set_visible(False)
axes[-1].set_xlabel("Time (s); grey: the left region's bursts")

for name, values in {**electrodes, **sources}.items():
    peak = values.max()
    left, right = (values[active == side].mean() / peak for side in ("left", "right"))
    print(f"{name:>6}: {left:.2f} of its peak in the left bursts, {right:.2f} in the right")

# %%
# When source space is worth it
# -----------------------------
# Feedback on an electrode rewards the other hemisphere's region too: a
# participant asked to raise right occipital alpha at O2 is rewarded nearly
# half as much for the left. Source space costs a head model and a baseline to estimate the noise
# from, and separates regions only as far as the inverse can: adjacent regions
# leak into each other's estimates. A simulation like this one, with the
# regions a study targets, shows whether they come apart before the study
# relies on it. :ref:`tut-source-space` covers the other source-space
# modalities.

# sphinx_gallery_thumbnail_path = '_static/thumbs/ex_why_source_space.png'
