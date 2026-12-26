"""
Evoked sources, epoch by epoch
==============================

An auditory response averaged live, and how many epochs its source estimate
needs to stand out from the noise.
"""

# %%
# Tones and an auditory response
# ------------------------------
# A simulated recording: a tone every second, and with each tone an N1, a
# negative deflection at about 100 ms, from the left and the right auditory
# cortex (the transverse temporal regions of ``fsaverage``), a few µV at Cz,
# under background noise several times larger. The tones are marked on a stimulus
# channel. The first run fetches ``fsaverage`` (about 700 MB).

import tempfile

import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.signal import lfilter

from mne_rt import RTEpochs

fs_dir = mne.datasets.fetch_fsaverage(verbose=False)
subjects_dir = fs_dir.parent
src = mne.read_source_spaces(fs_dir / "bem" / "fsaverage-ico-5-src.fif", verbose=False)
bem = fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"

sfreq, n_tones = 256.0, 70
montage = mne.channels.make_standard_montage("biosemi64")
info = mne.create_info(montage.ch_names, sfreq, "eeg").set_montage(montage)
fwd = mne.make_forward_solution(info, "fsaverage", src, bem, eeg=True, meg=False, verbose=False)

labels = mne.read_labels_from_annot(
    "fsaverage", "aparc", regexp="transversetemporal", subjects_dir=subjects_dir, verbose=False
)
times = np.arange(int(0.4 * sfreq)) / sfreq
n1 = -2e-9 * np.exp(-0.5 * ((times - 0.1) / 0.025) ** 2)  # 2 nAm at 100 ms
rng = np.random.default_rng(0)
onsets = (1.0 + np.arange(n_tones) + rng.uniform(-0.1, 0.1, n_tones)) * sfreq
events = np.c_[onsets.astype(int), np.zeros(n_tones, int), np.ones(n_tones, int)]
sim = mne.simulation.SourceSimulator(src, tstep=1 / sfreq, duration=n_tones + 2.0)
for label in labels:
    sim.add_data(label, n1, events)
raw = mne.simulation.simulate_raw(info, sim, forward=fwd, verbose=False)
# Background noise, slow as the EEG's: each channel's own, low-pass filtered.
noise = lfilter([1.0], [1.0, -0.9], 4e-6 * rng.standard_normal((len(info.ch_names), raw.n_times)))
raw = mne.io.RawArray(raw.get_data() + noise, info, verbose=False)
tones = np.zeros((1, raw.n_times))
tones[0, events[:, 0]] = 1
stim = mne.io.RawArray(tones, mne.create_info(["STI"], sfreq, "stim"), verbose=False)
raw.add_channels([stim], force_update_info=True)
fname = tempfile.mkdtemp() + "/tones_raw.fif"
raw.save(fname, verbose=False)

# %%
# Epochs as they arrive
# ---------------------
# :class:`~mne_rt.RTEpochs` cuts an epoch around each tone, from 100 ms before
# it to 400 ms after, corrected for its baseline. Its ``on_trial`` callback
# runs after every accepted epoch; here it keeps the average so far, each
# time, to localise below.

rt = RTEpochs(
    event_id={"tone": 1},
    event_channels="STI",
    tmin=-0.1,
    tmax=0.4,
    baseline=(None, 0),
    picks="eeg",
)
rt.connect_to_lsl(mock_lsl=True, fname=fname, timeout=15.0)
n_epochs = 60
averages = {}


def on_trial(n_accepted, data, event_code, condition):
    averages[n_accepted] = rt.get_evoked()["tone"]


rt.on_trial = on_trial
rt.run(n_trials=n_epochs)
epochs = rt.get_epochs()
rt.disconnect()

# %%
# The inverse
# -----------
# The noise covariance comes from the epochs' 100 ms before each tone, and the
# inverse (dSPM) from it and the forward model, with the average reference
# EEG source estimates need.

epochs.set_eeg_reference(projection=True, verbose=False)
noise_cov = mne.compute_covariance(epochs, tmax=0.0, verbose=False)
inv = mne.minimum_norm.make_inverse_operator(epochs.info, fwd, noise_cov, verbose=False)

# %%
# When the response stands out
# ----------------------------
# dSPM divides the estimate by its noise, so it reads in noise standard
# deviations. In the auditory cortex at 100 ms it grows with the epochs, as
# the average's noise falls with one over the square root of their number.
# What noise alone gives there comes from a "±average": the same epochs, every
# other one's sign flipped, which cancels the response and keeps noise of the
# same size. It stays near 1 to 2 at every count, as dSPM scales noise to its
# own size. The auditory cortex starts not far above it and, from about 25
# epochs, rises clear of it, roughly as √N: a source estimate from much fewer
# epochs could be mostly noise.


def auditory_at_100ms(evoked):
    """The auditory cortex's dSPM at 100 ms."""
    evoked = evoked.copy().set_eeg_reference(projection=True, verbose=False)
    stc = mne.minimum_norm.apply_inverse(evoked, inv, method="dSPM", verbose=False)
    t = np.argmin(np.abs(stc.times - 0.1))
    return stc.extract_label_time_course(labels, src, mode="mean", verbose=False)[:, t].mean()


counts = np.array([n for n in sorted(averages) if n >= 2])
data = epochs.get_data()
signs = np.where(np.arange(len(data)) % 2, -1.0, 1.0)[:, None, None]
auditory, noise_level = [], []
for n in counts:
    auditory.append(auditory_at_100ms(averages[n]))
    m = n - n % 2  # pairs, so the response cancels exactly
    plus_minus = mne.EvokedArray(
        (signs[:m] * data[:m]).mean(axis=0), epochs.info, tmin=-0.1, nave=m
    )
    noise_level.append(auditory_at_100ms(plus_minus))
auditory, noise_level = np.array(auditory), np.array(noise_level)
for n in (5, 20, 60):
    k = int(np.flatnonzero(counts == n)[0])
    print(f"{n:>2} epochs: auditory cortex {auditory[k]:.1f}, the ±average {noise_level[k]:.1f}")

fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), layout="constrained")
cz = epochs.ch_names.index("Cz")
for k, n in enumerate((5, 20, 60)):
    color = plt.cm.Purples(0.4 + 0.3 * k)
    axes[0].plot(averages[n].times * 1e3, averages[n].data[cz] * 1e6, color=color, label=f"{n}")
axes[0].axvline(100, color="0.8", lw=1, zorder=0)
axes[0].legend(title="epochs", frameon=False, fontsize=8, title_fontsize=8)
axes[0].set(xlabel="Time (ms)", ylabel="µV")
axes[0].set_title("Cz", loc="left", fontsize=10)
axes[1].plot(counts, auditory, color="#5B3F9E", lw=1.8, label="auditory cortex, 100 ms")
axes[1].plot(counts, noise_level, color="0.55", lw=1.4, label="the ±average: noise alone")
axes[1].plot(
    counts, auditory[-1] * np.sqrt(counts / counts[-1]), ":", color="#5B3F9E", lw=1, label="√N"
)
axes[1].set(xlabel="Epochs averaged", ylabel="dSPM")
axes[1].set_title("Source estimate", loc="left", fontsize=10)
axes[1].legend(frameon=False, fontsize=8)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)

# %%
# The live view
# -------------
# :class:`~mne_rt.viz.EvokedBrainPlot` shows this on the cortex as the epochs
# arrive, with a slider through the epoch and a parcel's time course on
# click. It takes an inverse operator made beforehand, from an earlier
# recording, and is fed from ``on_trial`` with its ``update``; the
# :doc:`viewer's page </viz/evokedbrainplot>` shows it running.

# sphinx_gallery_thumbnail_path = '_static/thumbs/ex_evoked_sources_live.png'
