"""
Coherence and volume conduction
===============================

Two scalp channels can look coupled only because they pick up the same
source. This example tracks C3-C4 alpha coherence and imaginary coherence
live, on a stream that alternates between no coupling, one source seen by
both channels, and a true interaction with a delay.
"""

# %%
# A stream with three kinds of coupling
# -------------------------------------
# The stream repeats three 10 s parts. In the first, C3 and C4 each have
# their own alpha rhythm. In the second, one alpha source reaches both at the
# same instant, as volume conduction does. In the third, C4 follows C3's
# rhythm 25 ms later, a quarter of a 10 Hz cycle, as an interaction between
# two regions would.

import tempfile

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne_lsl.lsl import local_clock
from scipy.signal import butter, sosfiltfilt

from mne_rt import RTStream

sfreq = 256.0
ch_names = ["F3", "F4", "C3", "C4", "P3", "P4", "Cz", "Pz"]
info = mne.create_info(ch_names, sfreq, ch_types="eeg")
info.set_montage("easycap-M1")

rng = np.random.default_rng(7)
n = int(30 * sfreq)
t = np.arange(n) / sfreq
part = (t // 10).astype(int)  # 0 independent, 1 zero lag, 2 delayed
sos = butter(4, [8, 12], btype="bandpass", fs=sfreq, output="sos")


def alpha_rhythm():
    """Noise filtered to 8-12 Hz: a rhythm whose phase wanders, as a real one does."""
    x = sosfiltfilt(sos, rng.standard_normal(n))
    return x / x.std()


source = alpha_rhythm()
delayed = np.roll(source, int(0.025 * sfreq))
c3 = np.where(part == 0, alpha_rhythm(), source)
c4 = np.select([part == 0, part == 1], [alpha_rhythm(), source], delayed)

data = 4e-6 * rng.standard_normal((len(ch_names), n))
for k, name in enumerate(ch_names):
    own = {"C3": c3, "C4": c4}.get(name, alpha_rhythm())
    data[k] += 10e-6 * own

# %%
# The session
# -----------
# Two instances of ``sensor_connectivity`` run side by side on the same
# 2 s windows, one with ``method="coh"`` and one with ``method="imcoh"``.
# ``signal_smoothing=1.0`` keeps each window's own value, so the plot shows
# when the coupling changes.

nf = RTStream(
    subject_id="01",
    session="01",
    subjects_dir=tempfile.mkdtemp(prefix="mne_rt_example_"),
    montage="easycap-M1",
    data_type="eeg",
    verbose=False,
)
t_start = local_clock()  # the stream's clock as it starts
nf.connect_to_array(data, info, n_repeat=np.inf, verbose=False)

pair = {"channels": [["C3", "C4"]], "frange": [8, 13]}
modalities = ["sensor_connectivity@coh", "sensor_connectivity@imcoh"]
nf.record_main(
    duration=30,
    modality=modalities,
    winsize=2.0,
    signal_smoothing=1.0,
    modality_params={
        "sensor_connectivity@coh": {**pair, "method": "coh"},
        "sensor_connectivity@imcoh": {**pair, "method": "imcoh"},
    },
    viewers=[],
    save=(),
    verbose=False,
)

# %%
# What each one sees
# ------------------
# Coherence is high whenever the two channels share a rhythm, whether one
# source reaches both or one region drives the other. Imaginary coherence
# keeps only the part of the coupling with a delay, so it stays near zero
# for the shared source and rises only for the delayed interaction. Its sign
# says which channel leads. Neither reaches zero for independent rhythms:
# two narrow-band signals line up by chance within a short window.

onsets = np.asarray(nf.window_onsets)
ok = np.isfinite(onsets)  # a window taken before its timestamps arrived has none
onsets = onsets[ok]
session_time = onsets - onsets[0]
stream_time = (onsets + 1.0 - t_start) % (n / sfreq)  # each window's centre
window_part = (stream_time // 10).astype(int)
labels = ["independent", "same source", "delayed"]
colors = ["0.97", "#FBE3D6", "#DCEFEA"]

edges = np.r_[session_time[0], (session_time[1:] + session_time[:-1]) / 2, session_time[-1]]
fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 5), layout="constrained")
for ax, name in zip(axes, modalities):
    for k, p in enumerate(window_part):
        ax.axvspan(edges[k], edges[k + 1], color=colors[p], lw=0)
    ax.plot(session_time, np.asarray(nf.nf_data[name])[ok], color="#2F6F8F", lw=1.6)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_title(name.split("@")[1], loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axes[-1].set_xlabel("Time (s)")
handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colors]
fig.legend(handles, labels, loc="outside lower center", fontsize=8, frameon=False, ncols=3)

for p, label in enumerate(labels):
    sel = window_part == p
    coh, imcoh = (np.mean(np.asarray(nf.nf_data[m])[ok][sel]) for m in modalities)
    print(f"{label:>12}: coh {coh:.2f}, imcoh {imcoh:+.2f}")

# %%
# Which to use
# ------------
# Between scalp channels, coherence mixes real interactions with sources both
# channels see, and so rewards a participant for volume conduction as much as
# for coupling. ``imcoh``, ``wpli`` and ``ciplv`` ignore zero-lag coupling, at
# the cost of also missing true interactions without a delay. The
# :ref:`tut-connectivity` tutorial covers the other connectivity modalities,
# and :ref:`tut-source-space` measures coupling between cortical regions.

# sphinx_gallery_thumbnail_path = '_static/thumbs/ex_sensor_connectivity.png'
