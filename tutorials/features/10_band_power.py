"""
.. _tut-band-power:

Band power
==========

Five modalities measure the power of a frequency band, the most common
neurofeedback signal: alone, as a ratio of two bands, against the baseline,
and between the hemispheres.
"""

# %%
# A signal that moves them
# ------------------------
# Synthetic EEG on ten 10-20 electrodes cycles every 15 s through three
# states of 5 s: rest, with weak alpha on both sides; alpha over the left
# hemisphere; alpha over the right. A theta rhythm stays the same
# throughout.

import tempfile

import matplotlib.pyplot as plt
import mne
import numpy as np

from mne_rt import RTStream

sfreq = 256.0
ch_names = ["F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "Fz", "Pz"]
info = mne.create_info(ch_names, sfreq, ch_types="eeg")
info.set_montage("easycap-M1")

rng = np.random.default_rng(2)
t = np.arange(int(60 * sfreq)) / sfreq
state = (t // 5).astype(int) % 3  # 0 rest, 1 left, 2 right
alpha = np.sin(2 * np.pi * 10 * t)
theta = 4e-6 * np.sin(2 * np.pi * 6 * t)
data = 3e-6 * rng.standard_normal((len(ch_names), t.size)) + theta
for k, name in enumerate(ch_names):
    side = {"1": 1, "3": 1, "5": 1, "2": 2, "4": 2, "6": 2}.get(name[-1], 0)
    gain = np.where(state == side, 12e-6, 3e-6) if side else 3e-6
    data[k] += gain * alpha

# %%
# The session
# -----------
# ``erd_ers`` and ``laterality_erd_ers`` compare each window with the
# baseline, so the session starts with one, over all three states. The
# other three need none.
#
# Each modality takes its class's default parameters unless
# ``modality_params`` overrides them: here ``band_ratio`` divides alpha by
# theta (its default) and the others use the alpha band, 8 to 13 Hz.

nf = RTStream(
    subject_id="01",
    session="01",
    subjects_dir=tempfile.mkdtemp(prefix="mne_rt_bandpower_"),
    montage="easycap-M1",
    data_type="eeg",
    verbose=False,
)
nf.connect_to_array(data, info, n_repeat=np.inf, verbose=False)
nf.record_baseline(baseline_duration=15, verbose=False)

modalities = ["sensor_power", "band_ratio", "erd_ers", "laterality", "laterality_erd_ers"]
nf.record_main(
    duration=30,
    modality=modalities,
    winsize=1.0,
    viewers=[],
    verbose=False,
)

# %%
# What each one shows
# -------------------
# * :class:`sensor_power <mne_rt.modalities.SensorPower>` is the mean power in the band
#   over the channels, in V²: high in both alpha states, low at rest.
# * :class:`band_ratio <mne_rt.modalities.BandRatio>` divides one band's power by
#   another's. As theta stays the same, it follows alpha.
# * :class:`erd_ers <mne_rt.modalities.ErdErs>` is the change from the baseline in
#   percent: negative is a desynchronisation (ERD), positive a
#   synchronisation (ERS).
# * :class:`laterality <mne_rt.modalities.Laterality>` is log(right / left): negative
#   when alpha is on the left, positive on the right, near zero at rest.
# * :class:`laterality_erd_ers <mne_rt.modalities.LateralityErdErs>` is the same
#   comparison in ERD/ERS: right minus left, in percentage points.
#
# The traces change over a few windows rather than at once: a window spans a
# second, windows overlap by half, and :meth:`~mne_rt.RTStream.record_main`
# smooths each value with its previous ones: ``signal_smoothing``, 0.25 by
# default, is the share of the new value, and 1 turns the smoothing off.

onsets = np.asarray(nf.window_onsets) - nf.window_onsets[0]
units = ["V²/Hz", "ratio", "%", "log ratio", "% points"]
fig, axes = plt.subplots(len(modalities), 1, sharex=True, figsize=(8, 8), layout="constrained")
for ax, name, unit in zip(axes, modalities, units):
    ax.plot(onsets, nf.nf_data[name], color="#5DA5A4", lw=1.6)
    ax.set_ylabel(unit)
    ax.set_title(name, loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axes[-1].set_xlabel("Time (s)")

# %%
# Choosing the band and the channels
# ----------------------------------
# Any of these runs on another band through ``modality_params``, and on
# fewer channels through ``picks``. To feed back SMR (12 to 15 Hz) over the
# sensorimotor cortex::
#
#     nf.record_main(
#         duration=300,
#         modality="sensor_power",
#         picks=["C3", "Cz", "C4"],
#         modality_params={"sensor_power": {"frange": [12, 15]}},
#     )
#
# To run one modality on two bands at once, give each an instance label
# after an ``@``; each keeps its own trace, reward and saved column::
#
#     nf.record_main(
#         duration=300,
#         modality=["sensor_power@theta", "sensor_power@beta"],
#         modality_params={
#             "sensor_power@theta": {"frange": [4, 8]},
#             "sensor_power@beta": {"frange": [13, 30]},
#         },
#     )
#
# ``laterality`` finds its left and right channels from their 10-20 names:
# odd numbers on the left, even on the right.

# sphinx_gallery_thumbnail_path = '_static/thumbs/10_band_power.png'
