"""
.. _tut-overview:

How a session works
===================

MNE-RT acquires M/EEG as it arrives, turns each short window of it into a
number, and closes the loop by feeding that number back: to a participant as
neurofeedback, to a decoder for a BCI, or to a monitor. This tutorial walks
through the parts of that loop and runs a short session with each of them.
"""

# %%
# The three phases
# ----------------
# Every session has the same three phases, each one method of
# :class:`~mne_rt.RTStream`:
#
# .. list-table::
#    :header-rows: 1
#    :widths: 18 30 52
#
#    * - Phase
#      - Method
#      - What it does
#    * - Acquisition
#      - :meth:`~mne_rt.RTStream.connect_to_lsl`
#      - Connects to the amplifier's LSL stream, or to a recording replayed as
#        one, or to an array (:meth:`~mne_rt.RTStream.connect_to_array`).
#    * - Baseline
#      - :meth:`~mne_rt.RTStream.record_baseline`
#      - Records a few minutes at rest: bad channels, the noise covariance, and
#        the reference that ERD/ERS and z-scores compare against. Optional for
#        most sensor-space modalities; needed in source space.
#    * - Real time
#      - :meth:`~mne_rt.RTStream.record_main`
#      - Runs the closed loop for a set duration, then saves every window's
#        values, rewards and quality measures.
#
# Inside the loop, each window goes through the same steps:
#
# .. image:: /_static/code_design.svg
#    :alt: MNE-RT closed-loop architecture
#    :align: center
#    :width: 75%
#
# The modalities of one window are computed in parallel threads, and the
# viewers refresh from a timer, so a slow computation never holds up
# acquisition or the display.
#
# A stream to work with
# ---------------------
# Here the stream is an array: 45 s of synthetic EEG on eight 10-20
# electrodes, with a 10 Hz alpha rhythm that moves from the left hemisphere
# to the right and back every 10 s. :meth:`~mne_rt.RTStream.connect_to_array`
# streams it at its sampling rate, through the same pipeline as an amplifier.

import tempfile

import matplotlib.pyplot as plt
import mne
import numpy as np

from mne_rt import RTStream
from mne_rt.combiners import WeightedSumCombiner

sfreq = 256.0
ch_names = ["F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2"]
info = mne.create_info(ch_names, sfreq, ch_types="eeg")
info.set_montage("easycap-M1")

rng = np.random.default_rng(0)
t = np.arange(int(45 * sfreq)) / sfreq
alpha = 10e-6 * np.sin(2 * np.pi * 10 * t)
right = (np.floor(t / 10) % 2).astype(float)  # 0 left, 1 right, every 10 s
data = 3e-6 * rng.standard_normal((len(ch_names), t.size))
for k, name in enumerate(ch_names):
    side = right if name[-1] in "2468" else 1 - right
    data[k] += alpha * (0.3 + 0.7 * side)

nf = RTStream(
    subject_id="01",
    session="01",
    subjects_dir=tempfile.mkdtemp(prefix="mne_rt_overview_"),
    montage="easycap-M1",
    data_type="eeg",
    verbose=False,
)
nf.connect_to_array(data, info, verbose=False)
nf.record_baseline(baseline_duration=5, verbose=False)

# %%
# Modalities
# ----------
# A **modality** is the brain feature computed from each window. MNE-RT has
# 22, each a string passed to ``modality=``:
#
# .. list-table::
#    :header-rows: 1
#    :widths: 20 45 35
#
#    * - Family
#      - Modalities
#      - Typical use
#    * - Band power
#      - ``sensor_power``, ``band_ratio``, ``erd_ers``, ``laterality``,
#        ``laterality_erd_ers``
#      - Alpha, SMR or theta training; motor imagery
#    * - Time domain
#      - ``hjorth``, ``entropy``, ``scp``, ``instantaneous_phase``,
#        ``microstates``
#      - Slow cortical potentials; phase-locked stimulation
#    * - Spectral peak
#      - ``spectral_centroid``, ``argmax_freq``, ``peak_alpha_freq``,
#        ``individual_peak_power``
#      - Individual alpha frequency
#    * - Connectivity
#      - ``sensor_connectivity``, ``connectivity_ratio``, ``cfc_sensor``,
#        ``sensor_graph``
#      - Coupling between regions or frequencies
#    * - Source space
#      - ``source_power``, ``source_connectivity``, ``source_graph``
#      - A region of the cortex, from an inverse model
#    * - Decoding
#      - ``decode``
#      - A fitted classifier's output (BCI)
#
# Each modality's parameters and their defaults are on its class's page, all
# listed under :ref:`modalities <modalities>`.
#
# Combining modalities
# --------------------
# Several modalities can run at once. A **combiner** from
# :mod:`mne_rt.combiners` reduces them to one value per window, saved and
# shown as one more trace, ``combined``. As the modalities have different
# units, ``normalize=True`` z-scores each first, putting them on one scale.
#
# The **analysis window** (``winsize``) is the length of signal behind each
# value: short windows react fast but are noisy, long ones are stable but
# slow. One second suits band power; source space and connectivity need two
# or more.
#
# This session runs 20 s with two modalities, alpha power and laterality
# (right minus left hemisphere, in log power), and their weighted sum.

nf.record_main(
    duration=20,
    modality=["sensor_power", "laterality"],
    winsize=1.0,
    combiner=WeightedSumCombiner(weights={"sensor_power": 0.5, "laterality": 0.5}),
    normalize=True,
    viewers=[],
    verbose=False,
)

# %%
# Every window's values are in :attr:`~mne_rt.RTStream.nf_data`, by name.
# The first 10 windows (``normalize``'s warmup) set each modality's mean and
# spread; the 9 before the last of them are shown as computed, not
# normalised, and are left out here. Laterality follows the alpha rhythm from one
# side to the other, while the total alpha power stays about level, so the combined
# value follows laterality at half its range.

fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
warmup = 9  # windows passed through unnormalised
onsets = np.asarray(nf.window_onsets) - nf.window_onsets[0]
for name, color in [("sensor_power", "#5DA5A4"), ("laterality", "#7E6BC4"), ("combined", "#E07A5F")]:
    ax.plot(onsets[warmup:], nf.nf_data[name][warmup:], label=name, color=color, lw=1.8)
ax.set(xlabel="Time (s)", ylabel="z-score")
ax.legend(frameon=False, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)

# %%
# Protocols
# ---------
# A **protocol** from :mod:`mne_rt.protocols` turns each value into a reward:
# whether the window earned one, and how much. Passed as ``protocol=`` to
# :meth:`~mne_rt.RTStream.record_main`, it runs on every window, and its
# rewards are saved with the values.
#
# .. list-table::
#    :header-rows: 1
#    :widths: 32 68
#
#    * - Protocol
#      - Rewards a window when
#    * - :class:`~mne_rt.protocols.ThresholdProtocol`
#      - the value crosses a fixed threshold
#    * - :class:`~mne_rt.protocols.ZScoreProtocol`
#      - it is some standard deviations past its running mean
#    * - :class:`~mne_rt.protocols.PercentileProtocol`
#      - it is beyond a percentile of its recent values
#    * - :class:`~mne_rt.protocols.LinearTrendProtocol`
#      - it keeps changing in one direction
#    * - :class:`~mne_rt.protocols.UpDownStaircaseProtocol`
#      - it crosses a threshold that moves to hold a target success rate
#    * - :class:`~mne_rt.protocols.MultiBandProtocol`
#      - two bands meet their conditions together, or either does
#    * - :class:`~mne_rt.protocols.OperantProtocol`
#      - a reward schedule says so (fixed or variable ratio or interval)
#    * - :class:`~mne_rt.protocols.RLProtocol`
#      - a threshold it learns by trial and error is crossed
#    * - :class:`~mne_rt.protocols.TransferProtocol`
#      - as z-score, starting from a previous session's statistics
#    * - :class:`~mne_rt.protocols.ShamProtocol`
#      - (sham control) replaces some rewards with earlier ones
#
# :doc:`/protocols` gives their formulas and parameters.
#
# Choosing a modality and a protocol
# ----------------------------------
# Common starting points:
#
# .. list-table::
#    :header-rows: 1
#    :widths: 24 26 24 26
#
#    * - Goal
#      - Modality
#      - Protocol
#      - Note
#    * - Alpha up-training
#      - ``sensor_power``
#      - z-score
#      - relaxation, pain, tinnitus
#    * - Motor imagery
#      - ``laterality`` or ``erd_ers``
#      - threshold
#      - C3 against C4
#    * - Theta/beta (ADHD)
#      - ``band_ratio``
#      - percentile
#      - reward a lower ratio
#    * - A cortical region
#      - ``source_power``
#      - z-score
#      - needs an inverse model
#    * - Slow cortical potentials
#      - ``scp``
#      - threshold
#      - needs a DC-coupled amplifier
#    * - No calibration data
#      - any
#      - RL
#      - no baseline or warm-up
#
# Next, :ref:`tut-first-session` runs a session with a reward, saves it and
# reads it back.

# sphinx_gallery_thumbnail_path = '_static/thumbs/10_overview.png'
