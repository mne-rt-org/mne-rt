"""
.. _tut-connectivity:

Connectivity
============

Four modalities measure how signals relate rather than how strong each one
is: the coupling of two channels, the ratio of two couplings, the coupling of
one rhythm's phase to another's amplitude, and a graph learned over all the
channels.
"""

# %%
# A signal that moves them
# ------------------------
# Each channel has its own alpha rhythm, whose phase wanders. For 10 s out of
# every 20, C3 and C4 share the same one instead, and on every channel the
# amplitude of a 40 Hz rhythm rises and falls with the alpha cycle. F3 and F4
# never share theirs.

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

rng = np.random.default_rng(6)
n = int(60 * sfreq)
t = np.arange(n) / sfreq
coupled = (t % 20) < 10
sos = butter(4, [8, 12], btype="bandpass", fs=sfreq, output="sos")


def alpha_rhythm():
    """Noise filtered to 8-12 Hz: a rhythm whose phase wanders, as a real one does."""
    x = sosfiltfilt(sos, rng.standard_normal(n))
    return x / x.std()


shared = alpha_rhythm()
data = 4e-6 * rng.standard_normal((len(ch_names), n))
for k, name in enumerate(ch_names):
    own = alpha_rhythm()
    alpha = np.where(coupled, shared, own) if name in ("C3", "C4") else own
    # While coupled, the 40 Hz amplitude rises and falls with the alpha cycle.
    envelope = np.where(coupled, 1 + 0.8 * np.clip(alpha / 2, -1, 1), 1.0)
    data[k] += 10e-6 * alpha + 3e-6 * envelope * np.sin(2 * np.pi * 40 * t)

# %%
# The session
# -----------
# Connectivity needs longer windows than band power, here 2 s.
# ``sensor_connectivity`` is limited to C3 with C4 here; ``connectivity_ratio``
# divides C3-C4 by F3-F4, and ``sensor_graph`` learns its graph over those four
# channels, as by default. ``cfc_sensor``
# looks at the phase of 8 to 13 Hz and the amplitude of 30 to 45 Hz.

nf = RTStream(
    subject_id="01",
    session="01",
    subjects_dir=tempfile.mkdtemp(prefix="mne_rt_connectivity_"),
    montage="easycap-M1",
    data_type="eeg",
    verbose=False,
)
t_start = local_clock()  # the stream's clock as it starts
nf.connect_to_array(data, info, n_repeat=np.inf, verbose=False)

modalities = ["sensor_connectivity", "connectivity_ratio", "cfc_sensor", "sensor_graph"]
nf.record_main(
    duration=40,
    modality=modalities,
    winsize=2.0,
    signal_smoothing=1.0,
    modality_params={"sensor_connectivity": {"channels": [["C3", "C4"]]}},
    viewers=[],
    verbose=False,
)

# %%
# What each one shows
# -------------------
# * :class:`sensor_connectivity <mne_rt.modalities.SensorConnectivity>` is a
#   connectivity measure from MNE-Connectivity between the pairs in
#   ``channels``, averaged over pairs: here the coherence of C3 and C4, high
#   while they share their rhythm. ``method`` selects another measure;
#   ``imcoh``, ``plv`` and ``wpli`` are less affected by volume conduction.
# * :class:`connectivity_ratio <mne_rt.modalities.ConnectivityRatio>` divides the
#   coupling of one pair by another's: C3-C4 over F3-F4.
# * :class:`cfc_sensor <mne_rt.modalities.CfcSensor>` is the modulation index of
#   phase-amplitude coupling: how much the 40 Hz amplitude depends on the
#   alpha phase.
# * :class:`sensor_graph <mne_rt.modalities.SensorGraph>` learns a sparse graph over
#   all channels from how similar their signals are, and reports the mean
#   weight of the configured pairs (C3-C4 and F3-F4).
#
# The shaded windows are those in which C3 and C4 share their rhythm. The
# ratio is the noisiest, as its denominator, the coupling of F3 and F4, is
# small here.

onsets = np.asarray(nf.window_onsets)
session_time = onsets - onsets[0]
stream_time = (onsets + 1.0 - t_start) % (n / sfreq)  # each window's centre
fig, axes = plt.subplots(len(modalities), 1, sharex=True, figsize=(8, 7), layout="constrained")
shared_windows = (stream_time % 20 < 10).astype(int)
edges = np.flatnonzero(np.diff(np.r_[0, shared_windows, 0]))  # starts and ends of runs
for ax, name in zip(axes, modalities):
    for first, last in zip(edges[::2], edges[1::2] - 1):
        ax.axvspan(session_time[first] - 0.5, session_time[last] + 0.5, color="0.93", lw=0)
    ax.plot(session_time, nf.nf_data[name], color="#5DA5A4", lw=1.6)
    ax.set_title(name, loc="left", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
axes[-1].set_xlabel("Time (s)")

# %%
# Windows and wavelets
# --------------------
# Connectivity is computed with Morlet wavelets of ``n_cycles`` cycles (5 by
# default), and a wavelet must fit in the window: 5 cycles at 4 Hz last
# 1.25 s, so theta needs ``winsize`` of at least that, or
# ``n_cycles="auto"``, which scales them to the window. A session refuses a
# combination that cannot fit rather than computing something else.
#
# Measured between scalp channels, much of the coupling is the same source
# seen by both. :ref:`tut-source-space` measures it between regions of the
# cortex instead.

# sphinx_gallery_thumbnail_path = '_static/thumbs/50_connectivity.png'
