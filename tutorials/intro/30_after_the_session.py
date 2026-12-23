"""
.. _tut-after-session:

After the session
=================

What a session leaves behind, how to tell whether it went well, and how to
run a study across several blocks and sessions: the saved files, the quality
measures, the report, and a protocol carried over to the next session.
"""

# %%
# Two blocks of a session
# -----------------------
# A training session is usually several blocks with rests between them.
# :meth:`~mne_rt.RTStream.run_blocks` runs one
# :meth:`~mne_rt.RTStream.record_main` per block, each block a dict of its
# arguments, and saves each as its own run (``run-01``, ``run-02``).
#
# The stream here is synthetic EEG on eight 10-20 electrodes, with alpha
# bursts every few seconds and a few blinks large enough to count as
# artifacts.

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np

from mne_rt import RTStream
from mne_rt.protocols import TransferProtocol, ZScoreProtocol

sfreq = 256.0
ch_names = ["Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2"]
info = mne.create_info(ch_names, sfreq, ch_types="eeg")
info.set_montage("easycap-M1")

rng = np.random.default_rng(1)
t = np.arange(int(60 * sfreq)) / sfreq
bursts = (np.sin(2 * np.pi * t / 6) > 0.3).astype(float)  # alpha on about 40 % of the time
data = 3e-6 * rng.standard_normal((len(ch_names), t.size))
data[2:] += 12e-6 * bursts * np.sin(2 * np.pi * 10 * t)
for onset in (7.3, 23.1, 41.8):  # blinks: 150 µV on the frontal channels
    blink = 150e-6 * np.exp(-0.5 * ((t - onset) / 0.08) ** 2)
    data[:2] += blink

root = Path(tempfile.mkdtemp(prefix="mne_rt_after_"))
nf = RTStream(
    subject_id="01",
    session="01",
    subjects_dir=str(root),
    montage="easycap-M1",
    data_type="eeg",
    verbose=False,
)
nf.connect_to_array(data, info, n_repeat=np.inf, verbose=False)
nf.record_baseline(baseline_duration=5, verbose=False)

block = dict(
    duration=15,
    modality=["sensor_power"],
    protocol=ZScoreProtocol(direction="up", warmup_windows=5, zscore_threshold=0.5),
    track={"artifact_rate": 100.0, "snr": True},
    viewers=[],
)
nf.run_blocks([block, block], rest_duration=2, verbose=False)

# %%
# Quality
# -------
# Two measures tell whether a block is usable. The **artifact rate** is the
# fraction of windows with a peak-to-peak amplitude over the threshold given
# in ``track`` (100 µV by default); above about 20 %, check the electrodes or
# the participant's movement. The **SNR**, with ``"snr"`` in ``track``, is each
# window's power in the feedback band against the rest, in dB.
#
# :attr:`~mne_rt.RTStream.block_results` keeps each block's values, rewards,
# window onsets and quality measures.

for res in nf.block_results:
    rewarded = np.mean(np.asarray(res["reward_data"]["sensor_power"]) > 0)
    print(
        f"run {res['run']}: {len(res['nf_data']['sensor_power'])} windows, "
        f"{rewarded:.0%} rewarded, artifact rate {res['artifact_rate']:.0%}"
    )

fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
for res, color in zip(nf.block_results, ["#5DA5A4", "#7E6BC4"]):
    onsets = np.asarray(res["window_onsets"]) - res["window_onsets"][0]
    ax.plot(onsets, res["nf_data"]["sensor_power"], color=color, label=f"run {res['run']}")
ax.set(xlabel="Time in the block (s)", ylabel="Alpha power")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)

# %%
# The saved files
# ---------------
# Each block wrote two files under ``sub-01/ses-01/beh/``. The ``_beh.tsv``
# table is what an analysis reads: one row per window, with its onset,
# duration, values and reward. The ``_beh.json`` file holds the rest: the
# session's settings (``"meta"``), the same values (``"data"``) and a
# description of each column of the table (``"columns"``), as BIDS asks.

for path in sorted(nf.subject_dir.rglob("*_beh.*")):
    print(path.relative_to(root))

# %%
# The report
# ----------
# :meth:`~mne_rt.RTStream.create_report` writes an HTML file on the run just
# recorded, here the second block, to read after the participant has gone
# home. (For a report on every block, call
# :meth:`~mne_rt.RTStream.record_main` once per block, with ``run=``, and
# the report after each.) A section is left out when the run has nothing for
# it.
#
# .. list-table::
#    :header-rows: 1
#    :widths: 22 78
#
#    * - Section
#      - What it answers
#    * - Summary
#      - Who, when, how long, which modalities, window and hop, how much was
#        dropped
#    * - Neurofeedback
#      - The traces on the real time axis, with rewarded windows and gated
#        conditions marked: did the signal move?
#    * - Runs
#      - With earlier runs of the subject saved, each run's reward rate and
#        regulation effect: is the participant learning?
#    * - Markers
#      - Every marker received, and the windows of each condition
#    * - Quality
#      - Artifact rate, dropped windows, SNR, and each window's processing
#        time against the hop: is the session usable?
#    * - Source space
#      - The regions, atlas and inverse method of each source modality
#    * - Baseline
#      - The resting recording and its spectrum
#    * - Data dictionary
#      - Every saved column, described
#
# Two problems it states plainly, as the traces alone would hide them: a gate
# that never opened, so the participant had no feedback all run, and windows
# that took longer to compute than the hop, so the feedback lagged.

report = nf.create_report(open_browser=False)
print(report.relative_to(root))

# %%
# The next session
# ----------------
# A z-score protocol spends its first windows learning the mean and spread
# it rewards against. In a later session,
# :class:`~mne_rt.protocols.TransferProtocol` starts from those of a saved
# run instead, so the participant is rewarded on the same scale from the
# first window.

prior = next(nf.subject_dir.rglob("*run-02*_beh.json"))

nf2 = RTStream(
    subject_id="01",
    session="02",
    subjects_dir=str(root),
    montage="easycap-M1",
    data_type="eeg",
    verbose=False,
)
nf2.connect_to_array(data, info, n_repeat=np.inf, verbose=False)
nf2.record_main(
    duration=15,
    modality=["sensor_power"],
    protocol=TransferProtocol(fname=prior, modality="sensor_power", direction="up"),
    viewers=[],
    verbose=False,
)
rewarded = np.flatnonzero(np.asarray(nf2.reward_data["sensor_power"]) > 0)
first = f"first reward at window {rewarded[0]}" if rewarded.size else "no reward"
print(f"session 02: {first}, {rewarded.size} rewarded")

# %%
# To try other settings on a session already recorded, save its raw data with
# ``save=("tsv", "raw")``, then run it again through the same pipeline with
# :meth:`~mne_rt.RTStream.replay`::
#
#     nf.replay(fname="sub-01_ses-01_task-neurofeedback_raw.fif", modality=["erd_ers"])
#
# The :doc:`command line </cli>` runs blocks and reports the same way, and
# the :ref:`neurofeedback examples <sphx_glr_auto_examples_neurofeedback>`
# put these steps together in complete studies.

# sphinx_gallery_thumbnail_path = '_static/thumbs/30_after_the_session.png'
