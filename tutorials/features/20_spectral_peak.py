"""
.. _tut-spectral-peak:

Spectral peak
=============

Four modalities follow *where* the power is rather than how much: the
dominant frequency of a band, which shifts between people, with age, and with
alertness. The individual alpha frequency is the usual target.
"""

# %%
# A peak that moves
# -----------------
# The alpha rhythm here holds at 10 Hz for 20 s, for the baseline, then
# glides between 8.5 and 11.5 Hz and back every 20 s, over a background of 1/f
# noise, as EEG has. We note the stream's clock as it starts, to compare each
# window with the frequency it was given.

import tempfile

import matplotlib.pyplot as plt
import mne
import numpy as np
from mne_lsl.lsl import local_clock

from mne_rt import RTStream

sfreq = 256.0
ch_names = ["O1", "Oz", "O2", "P3", "Pz", "P4"]
info = mne.create_info(ch_names, sfreq, ch_types="eeg")
info.set_montage("easycap-M1")

rng = np.random.default_rng(3)
steady, duration = 20.0, 60.0
t = np.arange(int(duration * sfreq)) / sfreq


def true_freq(time):
    glide = 10 + 1.5 * np.sin(2 * np.pi * (time - steady) / 20)
    return np.where(time < steady, 10.0, glide)


phase = 2 * np.pi * np.cumsum(true_freq(t)) / sfreq
white = rng.standard_normal((len(ch_names), t.size))
freqs = np.fft.rfftfreq(t.size, 1 / sfreq)
pink = np.fft.irfft(np.fft.rfft(white) / np.sqrt(np.maximum(freqs, 1)), n=t.size)
data = 20e-6 * pink / pink.std() + 8e-6 * np.sin(phase)

nf = RTStream(
    subject_id="01",
    session="01",
    subjects_dir=tempfile.mkdtemp(prefix="mne_rt_peak_"),
    montage="easycap-M1",
    data_type="eeg",
    verbose=False,
)
t_start = local_clock()
nf.connect_to_array(data, info, n_repeat=np.inf, verbose=False)
nf.record_baseline(baseline_duration=15, verbose=False)

# %%
# The session
# -----------
# Two of them learn from the baseline: ``argmax_freq`` the 1/f background to
# remove, and ``individual_peak_power`` where the peak is, here 10 Hz. All
# four search the 7 to 13 Hz band, set through ``modality_params``.
# ``signal_smoothing=1`` keeps each window's own estimate, so the difference
# between the modalities shows; ``peak_alpha_freq`` smooths its own (below).

band = {"frange": [7, 13]}
modalities = ["argmax_freq", "spectral_centroid", "peak_alpha_freq", "individual_peak_power"]
nf.record_main(
    duration=40,
    modality=modalities,
    winsize=2.0,
    signal_smoothing=1.0,
    modality_params={m: band for m in modalities},
    viewers=[],
    verbose=False,
)

# %%
# What each one shows
# -------------------
# * :class:`argmax_freq <mne_rt.modalities.ArgmaxFreq>` removes the baseline's 1/f
#   background from the window's spectrum and fits a Gaussian to the peak
#   left; its centre is the value, so it is not held to the spectrum's
#   0.5 Hz bins.
# * :class:`spectral_centroid <mne_rt.modalities.SpectralCentroid>` is the band's
#   centre of mass. It moves smoothly, but the background noise pulls it
#   towards the middle of the band.
# * :class:`peak_alpha_freq <mne_rt.modalities.PeakAlphaFreq>` is the peak smoothed
#   over windows (``smoothing``, 0.85 by default, is the share of the previous
#   estimate kept). It is steady, and lags behind fast changes.
# * :class:`individual_peak_power <mne_rt.modalities.IndividualPeakPower>` is not a
#   frequency but a power: within 2 Hz of the peak that a spectral model
#   (FOOOF) finds in the baseline. That peak is fixed for the session; the
#   glide stays within 2 Hz of it here, so the power stays about level. If
#   the model finds more than one peak in the band, as with this noise, the
#   middle of the band is used instead, with a warning.

onsets = np.asarray(nf.window_onsets)
stream_time = (onsets + 1.0 - t_start) % duration  # each window's centre
session_time = onsets - onsets[0]

fig, (ax1, ax2) = plt.subplots(
    2, 1, sharex=True, figsize=(8, 5.5), height_ratios=[2, 1], layout="constrained"
)
ax1.plot(session_time, true_freq(stream_time), color="0.6", lw=3, label="true frequency")
for name, color in zip(modalities[:3], ["#7E6BC4", "#5DA5A4", "#E07A5F"]):
    ax1.plot(session_time, nf.nf_data[name], color=color, lw=1.5, label=name)
ax1.set_ylabel("Frequency (Hz)")
ax1.legend(frameon=False, ncols=2, fontsize=8)
ax2.plot(session_time, nf.nf_data["individual_peak_power"], color="#5DA5A4", lw=1.5)
ax2.set(xlabel="Time (s)", ylabel="Peak power")
ax2.set_title("individual_peak_power", loc="left", fontsize=10)
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)

# %%
# Which to use
# ------------
# To train the alpha frequency itself, ``peak_alpha_freq`` gives a stable
# value to reward; lower its ``smoothing`` to follow faster changes. To
# train the power of each person's own alpha, wherever it sits,
# ``individual_peak_power`` finds it in their baseline, so the band need not
# be set per person. For ``argmax_freq`` and ``spectral_centroid``, longer
# windows resolve frequency more finely: a 1 s window gives 1 Hz bins.

# sphinx_gallery_thumbnail_path = '_static/thumbs/20_spectral_peak.png'
