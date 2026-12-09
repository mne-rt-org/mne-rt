"""
.. _tut-time-domain:

Time domain
===========

Four modalities read the signal's shape over time rather than its power in a
band: how regular it is, how slow drifts move, and where a rhythm is in its
cycle.
"""

# %%
# A signal that moves them
# ------------------------
# Every 20 s, the synthetic EEG here alternates between a regular 10 Hz
# rhythm and irregular noise, and a slow negative shift of 30 µV, a slow
# cortical potential, comes and goes in between.

import tempfile

import matplotlib.pyplot as plt
import mne
import numpy as np

from mne_rt import RTStream

sfreq = 256.0
ch_names = ["Fz", "FCz", "Cz", "CPz", "Pz", "C3", "C4"]
info = mne.create_info(ch_names, sfreq, ch_types="eeg")
info.set_montage("easycap-M1")

rng = np.random.default_rng(4)
t = np.arange(int(60 * sfreq)) / sfreq
regular = (t % 20) < 10
rhythm = np.where(regular, 15e-6, 2e-6) * np.sin(2 * np.pi * 10 * t)
slow = -30e-6 / (1 + np.exp(-4 * np.sin(2 * np.pi * (t - 5) / 20)))  # on from 5 to 15 s
data = 5e-6 * rng.standard_normal((len(ch_names), t.size)) + rhythm + slow

nf = RTStream(
    subject_id="01",
    session="01",
    subjects_dir=tempfile.mkdtemp(prefix="mne_rt_time_"),
    montage="easycap-M1",
    data_type="eeg",
    verbose=False,
)
nf.connect_to_array(data, info, n_repeat=np.inf, verbose=False)

# %%
# The session
# -----------
# None of these needs a baseline. The session uses 2 s windows, as slow
# potentials last seconds; ``signal_smoothing=1`` keeps each window's own
# value.

modalities = ["hjorth", "entropy", "scp", "instantaneous_phase"]
nf.record_main(
    duration=40,
    modality=modalities,
    winsize=2.0,
    signal_smoothing=1.0,
    show_nf_signal=False,
    show_raw_signal=False,
    verbose=False,
)

# %%
# What each one shows
# -------------------
# * :ref:`hjorth <modality-hjorth>` filters the window to the band (8 to
#   13 Hz) and compares the variance of the signal and of its derivatives.
#   Its value is the mean of two of Hjorth's parameters: mobility, which
#   follows the dominant frequency, and complexity, which is lowest for a pure
#   sine. It is lower while the rhythm is regular.
# * :ref:`entropy <modality-entropy>` is, by default, the spectral entropy in
#   the band: low when the power sits in a few frequencies, as for a rhythm,
#   high when it spreads, as for noise. ``method`` selects approximate,
#   sample or SVD entropy instead.
# * :ref:`scp <modality-scp>` low-passes the window at 1 Hz and averages it
#   over channels and time, in volts: it follows the slow shift, negative
#   while the potential is on.
# * :ref:`instantaneous_phase <modality-instantaneous_phase>` is the phase of
#   the band's rhythm at the end of the window, in radians. It changes from
#   window to window as the windows fall at different points of the cycle.

onsets = np.asarray(nf.window_onsets) - nf.window_onsets[0]
units = ["mobility, complexity", "entropy", "V", "rad"]
fig, axes = plt.subplots(len(modalities), 1, sharex=True, figsize=(8, 7), layout="constrained")
for ax, name, unit in zip(axes, modalities, units):
    style = dict(ls="none", marker=".") if name == "instantaneous_phase" else dict(lw=1.6)
    ax.plot(onsets, nf.nf_data[name], color="#5DA5A4", **style)
    ax.set_ylabel(unit)
    ax.set_title(name, loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axes[-1].set(xlabel="Time (s)", ylim=(-np.pi, np.pi))

# %%
# Slow cortical potentials need a DC-coupled amplifier, or one with a very
# low high-pass: most EEG amplifiers filter out what ``scp`` measures. With
# a high-pass already in the recording, set ``highpass`` in its parameters
# to the same value, so the modality knows what it can see.
#
# The phase at a window's end is where filtering and the Hilbert transform
# are least accurate, as there is no signal after it to filter with. To lock
# stimulation to a phase, check how far its estimate is from the truth on
# your data before relying on it.

# sphinx_gallery_thumbnail_path = '_static/thumbs/30_time_domain.png'
