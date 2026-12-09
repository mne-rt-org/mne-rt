"""
.. _tut-microstates:

Microstates
===========

EEG can be described as a sequence of a few scalp maps, or microstates, each
lasting tens of milliseconds. The ``microstates`` modality labels every
sample of a window with the closest map and feeds back one measure of one
state, such as the share of time spent in it.
"""

# %%
# Template maps
# -------------
# The modality needs the maps to compare with. Here we make four: two
# gradients (left to right, back to front), one that peaks at the centre,
# and a diagonal one, from the electrodes' positions; no two are alike.

import tempfile

import matplotlib.pyplot as plt
import mne
import numpy as np

from mne_rt import RTStream

sfreq = 256.0
ch_names = "Fp1 Fp2 F7 F3 Fz F4 F8 T7 C3 Cz C4 T8 P7 P3 Pz P4 P8 O1 O2".split()
info = mne.create_info(ch_names, sfreq, ch_types="eeg")
info.set_montage("easycap-M1")

pos = np.array([info["chs"][k]["loc"][:3] for k in range(len(ch_names))])
x, y = pos[:, 0] / np.abs(pos[:, 0]).max(), pos[:, 1] / np.abs(pos[:, 1]).max()
maps = np.array(
    [
        x,  # A: left to right
        y,  # B: back to front
        np.exp(-(x**2 + y**2) / 0.2),  # C: centre
        x * y,  # D: diagonal, front left and back right against the others
    ]
)
maps -= maps.mean(axis=1, keepdims=True)  # average reference
maps /= np.linalg.norm(maps, axis=1, keepdims=True)

fig, axes = plt.subplots(1, 4, figsize=(8, 2.2), layout="constrained")
for ax, topo, name in zip(axes, maps, "ABCD"):
    mne.viz.plot_topomap(topo, info, axes=ax, show=False, contours=0)
    ax.set_title(name)

# %%
# A signal made of them
# ---------------------
# The synthetic EEG is a sequence of these maps, each held 60 to 120 ms with
# a rising and falling strength, as microstates are. For 10 s out of every
# 20, state A is drawn three times as often as the others.

rng = np.random.default_rng(5)
n = int(60 * sfreq)
data = np.zeros((len(ch_names), n))
start = 0
while start < n:
    length = int(rng.uniform(0.06, 0.12) * sfreq)
    favour_a = (start / sfreq) % 20 < 10
    state = rng.choice(4, p=[0.5, 1 / 6, 1 / 6, 1 / 6] if favour_a else [0.25] * 4)
    envelope = np.sin(np.linspace(0, np.pi, length)) * rng.choice([-1, 1])
    stop = min(start + length, n)
    data[:, start:stop] = 20e-6 * np.outer(maps[state], envelope[: stop - start])
    start = stop
data += 2e-6 * rng.standard_normal(data.shape)

# %%
# The session
# -----------
# Templates go through ``modality_params``: an array of maps, one row per
# state, with the channel of each column. The maps are matched to the stream
# by channel name, so its order does not matter. Two instances run at once,
# ``microstates@A`` and ``microstates@B``, each feeding back its own state's
# share of time (``timecov``).

templates = {"templates": maps, "template_ch_names": ch_names, "state_names": list("ABCD")}
nf = RTStream(
    subject_id="01",
    session="01",
    subjects_dir=tempfile.mkdtemp(prefix="mne_rt_microstates_"),
    montage="easycap-M1",
    data_type="eeg",
    verbose=False,
)
nf.connect_to_array(data, info, n_repeat=np.inf, verbose=False)
nf.record_main(
    duration=40,
    modality=["microstates@A", "microstates@B"],
    modality_params={
        "microstates": templates,
        "microstates@A": {"target_state": "A"},
        "microstates@B": {"target_state": "B"},
    },
    signal_smoothing=1.0,
    show_nf_signal=False,
    show_raw_signal=False,
    verbose=False,
)

# %%
# Each window, band-passed (2 to 20 Hz) and average-referenced, has every
# sample assigned to the map it correlates with best, whatever its polarity.
# A's share of time rises to about half while it is favoured, and B's falls.

onsets = np.asarray(nf.window_onsets) - nf.window_onsets[0]
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
for name, color in [("microstates@A", "#7E6BC4"), ("microstates@B", "#5DA5A4")]:
    ax.plot(onsets, nf.nf_data[name], color=color, lw=1.6, label=name)
ax.set(xlabel="Time (s)", ylabel="Share of time", ylim=(0, 1))
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)

# %%
# Other measures and maps
# -----------------------
# ``metric`` selects what is fed back for the state: ``timecov`` (share of
# time), ``meandurs`` (mean duration, s), ``occurrences`` (per second),
# ``gev`` (explained variance) or ``mean_corr`` (mean correlation with its
# map). Their definitions match pycrostates', window by window; see
# :ref:`modality-microstates`.
#
# Real maps come from a clustering of resting EEG, for instance with
# pycrostates. A fitted ``ModKMeans`` can be passed as the templates
# directly, with its channel and state names. Fitted on the participant's own
# baseline, prepared as the modality prepares each window::
#
#     from pycrostates.cluster import ModKMeans
#
#     nf.record_baseline(baseline_duration=120)
#     baseline = nf.raw_baseline.copy().filter(2, 20).set_eeg_reference("average")
#     modk = ModKMeans(n_clusters=4).fit(baseline)
#     modk.plot()  # clusters come in any order: look, then name them
#     modk.rename_clusters(new_names=["A", "B", "C", "D"])
#     nf.record_main(
#         duration=300,
#         modality="microstates",
#         modality_params={"microstates": {"templates": modk, "target_state": "C"}},
#     )
#
# To name them without looking, align them to a group model first:
# ``modk.reorder_clusters(template=group)`` then
# ``modk.rename_clusters(new_names=group.cluster_names)``.

# sphinx_gallery_thumbnail_path = '_static/thumbs/40_microstates.png'
