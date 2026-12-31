"""
.. _tut-eye-blinks:

Eye blinks: LMS and ORICA
=========================

Blinks are the largest artifact over the front of the head, and they fall in
the low frequencies that much feedback is about. Two methods remove them as
the data arrive: LMS subtracts what an EOG reference predicts, and ORICA
removes the independent component that has a blink's map.
"""

# %%
# A recording with known blinks
# -----------------------------
# Simulated EEG without artifacts, to which blinks are added with a frontal
# map, so what each method leaves can be compared with the clean signal. An
# EOG channel records the blinks with a little noise of its own.

import matplotlib.pyplot as plt
import mne
import numpy as np

from mne_rt.preprocessing import ORICA, AdaptiveLMSFilter
from mne_rt.simulation import simulate_nf_session

mne.set_log_level("ERROR")
sfreq = 256.0
raw, _ = simulate_nf_session(
    duration=90.0,
    sfreq=sfreq,
    n_channels=64,
    n_blinks=0,
    muscle_rate=0.0,
    drift_amplitude=0.0,
    rng=0,
    verbose=False,
)
clean = raw.get_data()
t = raw.times
rng = np.random.default_rng(0)

# Blinks of 120-200 µV, about every 3 s, strongest at the frontal pole.
pos = np.array([raw.get_montage().get_positions()["ch_pos"][ch] for ch in raw.ch_names])
front = pos[[raw.ch_names.index("Fp1"), raw.ch_names.index("Fp2")]].mean(axis=0)
blink_map = np.exp(-np.linalg.norm(pos - front, axis=1) / 0.04)
onsets = np.cumsum(rng.uniform(2.0, 4.0, 40))
blink = sum(
    rng.uniform(120e-6, 200e-6) * np.exp(-0.5 * ((t - on) / 0.08) ** 2)
    for on in onsets[onsets < t[-1]]
)
artifact = np.outer(blink_map, blink)
data = clean + artifact
eog = blink + 5e-6 * rng.standard_normal(t.size)

fp1 = raw.ch_names.index("Fp1")
calib = int(30 * sfreq)  # the first 30 s play the role of the baseline
chunk = int(0.5 * sfreq)  # the rest arrives in 0.5 s chunks

# %%
# LMS: subtracting what the reference predicts
# --------------------------------------------
# :class:`~mne_rt.preprocessing.AdaptiveLMSFilter` learns, for each channel, the
# filter that best predicts it from the reference, and subtracts the
# prediction. Its step is normalised by the reference's power, so it does not
# depend on the units, and its weights carry from one chunk to the next. It
# needs no calibration, only a reference that sees the blinks and little of
# the brain: an EOG channel, or Fp1 when there is none. The reference is
# passed through unchanged.

lms = AdaptiveLMSFilter(ref_ch_idx=64, sfreq=sfreq)
with_ref = np.vstack([data, eog])
lms_out = np.hstack([lms.transform(with_ref[:, i : i + chunk]) for i in range(0, t.size, chunk)])[
    :64
]

# %%
# ORICA: removing the blink component
# -----------------------------------
# :class:`~mne_rt.preprocessing.ORICA` separates the data into independent components.
# It is fitted on a calibration recording that contains blinks, then keeps
# adapting on each new chunk with a small step. ICA needs about
# :math:`20 n^2` samples to separate :math:`n` sources, so with 64 channels
# and 30 s it keeps the strongest principal components only
# (``n_components``). The blink component is the one whose map matches a
# blink template: in a session that template comes from
# :meth:`~mne_rt.RTStream.get_blink_template`, which finds the blink in the
# baseline with ICLabel; here it is the map the blinks were made with.

n_components = int(np.sqrt(calib / 20))
orica = ORICA(n_channels=64, n_components=n_components, random_state=0)
orica.fit(data[:, :calib])
blink_idx, corrs = orica.find_blink_ic(blink_map, threshold=0.7)
assert blink_idx, "no component matches the blink template"
blink_ic = blink_idx[0]
print(f"{n_components} components; blink component {blink_ic}, r = {corrs[blink_ic]:.2f}")

orica_out = np.hstack(
    [
        orica.update_and_denoise(data[:, i : i + chunk], blink_map, threshold=0.7)
        for i in range(calib, t.size, chunk)
    ]
)

# %%
# The component ORICA found has the template's map. Its sign is arbitrary, as
# for any independent component: the map and the time course flip together.

fig, axes = plt.subplots(1, 2, figsize=(5, 2.6), layout="constrained")
mne.viz.plot_topomap(blink_map, raw.info, axes=axes[0], show=False, contours=0)
mne.viz.plot_topomap(orica.mixing_[:, blink_ic], raw.info, axes=axes[1], show=False, contours=0)
axes[0].set_title("Blink template", fontsize=10)
axes[1].set_title("ORICA's blink component", fontsize=10)

# %%
# What each leaves
# ----------------
# On Fp1, both remove the blinks. LMS starts at the first sample and improves
# as it sees blinks; ORICA starts after its calibration.

seg = slice(int(40 * sfreq), int(55 * sfreq))
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
ax.plot(t[seg], data[fp1, seg] * 1e6, color="0.75", lw=1, label="with blinks")
ax.plot(t[seg], lms_out[fp1, seg] * 1e6, color="#7E6BC4", lw=1, label="LMS")
ax.plot(
    t[seg],
    orica_out[fp1, seg.start - calib : seg.stop - calib] * 1e6,
    color="#5DA5A4",
    lw=1,
    label="ORICA",
)
ax.plot(t[seg], clean[fp1, seg] * 1e6, color="k", lw=0.6, ls=":", label="clean")
ax.set(xlabel="Time (s)", ylabel="Fp1 (µV)")
ax.legend(frameon=False, fontsize=8, ncols=4, loc="upper right")
ax.spines[["top", "right"]].set_visible(False)

# %%
# Over all channels after the calibration, the share of the blinks left: the
# difference from the clean signal, relative to the blinks themselves.


def left(out):
    after = slice(calib, None)
    return np.linalg.norm(out - clean[:, after], axis=1) / np.linalg.norm(
        artifact[:, after], axis=1
    )


frontal = blink_map > 0.2  # channels where the blinks are large
shares = {"LMS": left(lms_out[:, calib:]), "ORICA": left(orica_out)}
fig, ax = plt.subplots(figsize=(5, 2.6), layout="constrained")
ax.bar(
    list(shares),
    [np.median(s[frontal]) for s in shares.values()],
    color=["#7E6BC4", "#5DA5A4"],
    width=0.5,
)
ax.set(ylabel="Blink left", title=f"Median over the {frontal.sum()} frontal channels")
ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
ax.spines[["top", "right"]].set_visible(False)
for name, share in shares.items():
    print(f"{name}: {np.median(share[frontal]):.0%} of the blinks left on frontal channels")

# %%
# In a session
# ------------
# ``artifact_correction`` on :class:`~mne_rt.RTStream` runs either one on
# each window, before the modalities. LMS needs the reference among the
# analysed channels; ORICA needs a baseline with blinks and its blink
# template, and is fitted on the baseline when the session starts.
#
# .. code-block:: python
#
#     nf = RTStream(..., artifact_correction="lms")
#     nf.connect_to_lsl(...)
#     nf.record_baseline(baseline_duration=60)
#     nf.record_main(duration=600, modality="sensor_power", ref_channel="EOG")
#
#     nf = RTStream(..., artifact_correction="orica")
#     nf.connect_to_lsl(...)
#     nf.record_baseline(baseline_duration=120)
#     nf.get_blink_template()
#     nf.record_main(duration=600, modality="sensor_power")
#
# LMS removes only what the reference sees, and some brain activity with it
# if the reference picks that up. ORICA needs no reference but a calibration
# with blinks, and ICLabel to find the blink in it.

# sphinx_gallery_thumbnail_path = '_static/thumbs/20_eye_blinks.png'
