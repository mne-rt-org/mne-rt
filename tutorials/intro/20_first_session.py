"""
.. _tut-first-session:

Your first session
==================

A neurofeedback session in five steps: a stream, a baseline, a closed loop
with a reward, the saved results, and a look at them. A simulated recording
stands in for the amplifier. The session takes about a minute; the first
run also downloads MNE's fsaverage (about 700 MB), which the simulation uses.
"""

# %%
# A stream to connect to
# ----------------------
# :func:`~mne_rt.simulation.simulate_label_rhythm` makes a 64-channel EEG recording with
# bursts of 10 Hz alpha from the occipital cortex, separated by silence.
# During the session, ``mock_lsl=True`` streams this file over LSL as an
# amplifier would.

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from mne_rt import RTStream
from mne_rt.protocols import ZScoreProtocol
from mne_rt.simulation import simulate_label_rhythm

tmp = Path(tempfile.mkdtemp(prefix="mne_rt_first_"))
fname = tmp / "alpha_bursts_raw.fif"
simulate_label_rhythm(
    brain_label="lateraloccipital-lh",
    frequency=10.0,
    amplitude=5.0,
    duration=4.0,
    gap_duration=8.0,
    n_repetition=6,
    start=1.0,
    data_type="eeg",
    sfreq=256.0,
    verbose=False,
).save(fname, verbose=False)

# %%
# Connect and record a baseline
# -----------------------------
# :class:`~mne_rt.RTStream` holds the session. The baseline, here 10 s of the
# stream, is what modalities and protocols compare the session against.
#
# With an amplifier, leave out ``mock_lsl`` and ``fname`` and name its stream
# with ``stream_name``.

nf = RTStream(
    subject_id="01",
    session="01",
    subjects_dir=str(tmp),
    montage="biosemi64",
    data_type="eeg",
    verbose=False,
)
nf.connect_to_lsl(mock_lsl=True, fname=str(fname), verbose=False)
nf.record_baseline(baseline_duration=10, verbose=False)

# %%
# Run the closed loop
# -------------------
# Every half second, the ``sensor_power`` modality computes the alpha power
# (8 to 13 Hz, its default band) over the last second, and the
# :class:`~mne_rt.protocols.ZScoreProtocol` rewards the window when that power
# is half a standard deviation above its running mean. The first 5 windows
# only set the mean.
#
# ``viewers=[]`` runs it without windows. By default the live viewers open,
# the feedback and the raw signal; ``viewers=["nf", "raw", "topo"]`` adds a
# topomap.

nf.record_main(
    duration=40,
    modality=["sensor_power"],
    winsize=1.0,
    protocol=ZScoreProtocol(direction="up", warmup_windows=5, zscore_threshold=0.5),
    viewers=[],
    verbose=False,
)

# %%
# The saved session
# -----------------
# When it ends, :meth:`~mne_rt.RTStream.record_main` saves the per-window
# values and rewards, with the session's settings, under ``sub-01/ses-01/``:
# a JSON file with everything, and a BIDS ``_beh.tsv`` table for analysis.

for path in sorted(nf.subject_dir.rglob("*_beh.*")):
    print(path.relative_to(tmp))

# %%
# Load and plot it
# ----------------
# :meth:`~mne_rt.RTStream.load_nf_data` reads a saved session back: its
# settings in ``"meta"`` and each window's values and rewards in ``"data"``.
# The alpha power rises with each burst, and the rewards follow it.

session = RTStream.load_nf_data(next(nf.subject_dir.rglob("*_beh.json")))
power = np.asarray(session["data"]["sensor_power"])
reward = np.asarray(session["data"]["reward_sensor_power"])
t = np.arange(power.size) * session["meta"]["hop_s"]

fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 4.5), layout="constrained")
ax1.plot(t, power, color="#5DA5A4")
ax1.set_ylabel("Alpha power")
ax2.bar(t, reward > 0, width=0.4, color="#7E6BC4")
ax2.set(xlabel="Time (s)", ylabel="Rewarded", yticks=[0, 1])
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)
print(f"{int((reward > 0).sum())} of {reward.size} windows rewarded")

# %%
# The same from the command line
# ------------------------------
# ``mne-rt demo`` runs this session on a bundled recording, with the live
# viewers open:
#
# .. code-block:: console
#
#     $ mne-rt demo --duration 60 --modality sensor_power --protocol zscore
#
# and ``mne-rt run`` runs it on an amplifier's LSL stream:
#
# .. code-block:: console
#
#     $ mne-rt run --subject 01 --subjects-dir ~/nf_data --stream-name MyAmp \
#           --montage easycap-M1 --duration 300 --modality sensor_power --protocol zscore
#
# Next, :ref:`tut-after-session` looks at what a session saves, how to judge
# it, and how to run a study over several blocks and sessions.

# sphinx_gallery_thumbnail_path = '_static/thumbs/20_first_session.png'
