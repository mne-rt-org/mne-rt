"""
.. _ex-sham-study:

A sham-controlled study over two sessions
=========================================

Real against sham feedback, with transfer runs, saved in BIDS and analysed offline.

Two participants train alpha power over two sessions: one with real
feedback, one with yoked sham feedback, the rewards the first participant
earned, which have nothing to do with the second one's brain.
Each session is a baseline, two feedback runs and a transfer run without
feedback. Everything is saved as a BIDS dataset, then analysed offline from
the files alone.

.. admonition:: Simulated participants

    The recordings are synthetic, and no simulated participant learns from
    feedback. The real participant's alpha is made to rise after the
    baseline, more in the second session, and the sham participant's barely
    moves. This example shows how to run and analyse such a study, not
    whether neurofeedback works.
"""

# %%
# The participants
# ----------------
# Each session's recording is eight 10-20 channels with an alpha rhythm on
# the posterior ones. ``gain`` is how much larger the alpha is after the
# baseline than during it.

import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from mne.time_frequency import psd_array_welch

from mne_rt import RTStream
from mne_rt.protocols import ZScoreProtocol

sfreq = 256.0
ch_names = ["Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2"]
info = mne.create_info(ch_names, sfreq, ch_types="eeg")
info.set_montage("easycap-M1")


def recording(gain, seed, baseline_s=9.0, duration_s=90.0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration_s * sfreq)) / sfreq
    data = 3e-6 * rng.standard_normal((len(ch_names), t.size))
    level = np.where(t < baseline_s, 1.0, 1.0 + gain)
    waxing = 0.6 + 0.4 * np.sin(2 * np.pi * t / 5)  # alpha waxes and wanes
    data[4:] += 6e-6 * level * waxing * np.sin(2 * np.pi * 10 * t)
    return data


# (group, subject) -> the alpha gain in sessions 1 and 2
participants = {("real", "01"): (0.3, 0.8), ("sham", "02"): (0.05, 0.1)}

# %%
# A yoked sham
# ------------
# The sham participant receives, window by window, the rewards the real
# participant earned in the same run: as many rewards, at the same moments,
# unrelated to their own brain. A protocol is any object whose
# ``evaluate(value)`` returns whether the window is rewarded and the reward's
# size, so a yoked sham is a few lines. (To mix sham windows into real
# feedback within one session instead, use
# :class:`~mne_rt.protocols.ShamProtocol`.)


class YokedSham:
    """Another participant's rewards, in order."""

    def __init__(self, rewards):
        self._rewards = iter(rewards)

    def evaluate(self, value):
        rewarded = bool(next(self._rewards, False))
        return rewarded, float(rewarded)


# %%
# Running the sessions
# --------------------
# Each session records a baseline, then :meth:`~mne_rt.RTStream.run_blocks`
# runs the three runs and saves each as its own run: ``run-01`` and
# ``run-02`` with feedback, ``run-03`` the transfer run. The transfer run has
# no protocol, so nothing is rewarded or sent, while its values are still
# computed and saved. ``save=("tsv", "raw")`` keeps each run's EEG beside its
# values, for the analysis below.
#
# The real participant runs first; the sham participant's protocol reads the
# rewards from the real participant's saved runs.

root = Path(tempfile.mkdtemp(prefix="mne_rt_study_"))


def earned(session, run):
    beh = (
        root / f"sub-01/ses-{session}/beh/sub-01_ses-{session}_task-neurofeedback_run-{run}_beh.tsv"
    )
    return pd.read_csv(beh, sep="\t", na_values="n/a")["reward_sensor_power"] > 0


for (group, subject), gains in participants.items():
    for session, gain in zip(("01", "02"), gains):
        nf = RTStream(
            subject_id=subject,
            session=session,
            subjects_dir=str(root),
            montage="easycap-M1",
            data_type="eeg",
            verbose=False,
        )
        seed = int(subject) * 10 + int(session)
        nf.connect_to_array(recording(gain, seed), info, n_repeat=np.inf, verbose=False)
        nf.record_baseline(baseline_duration=6, verbose=False)
        if group == "real":
            real = ZScoreProtocol(direction="up", warmup_windows=4, zscore_threshold=0.5)
            protocols = [real, real]
        else:
            protocols = [YokedSham(earned(session, run)) for run in ("01", "02")]
        run = dict(duration=8, modality="sensor_power", viewers=[], save=("tsv", "raw"))
        nf.run_blocks(
            [dict(run, protocol=p) for p in protocols] + [dict(run, protocol=None)],
            rest_duration=1,
            verbose=False,
        )

# %%
# The BIDS dataset
# ----------------
# Each session wrote its files under ``sub-<id>/ses-<id>/``: the EEG under
# ``eeg/`` and one ``_beh.tsv`` table per run under ``beh/``. A BIDS dataset
# also has two files at its root: ``dataset_description.json``, and
# ``participants.tsv``, one row per participant, here with their group.
# Write them once the participants are known; the group stays out of the file
# names, so whoever analyses the runs can stay blind to it until the end.

(root / "dataset_description.json").write_text(
    json.dumps({"Name": "Alpha neurofeedback, sham-controlled", "BIDSVersion": "1.9.0"}, indent=2)
)
pd.DataFrame(
    {
        "participant_id": [f"sub-{s}" for _, s in participants],
        "group": [g for g, _ in participants],
    }
).to_csv(root / "participants.tsv", sep="\t", index=False)

# The root, and the first participant's files
shown = [p for p in sorted(root.rglob("*")) if p.is_file() and p.parts[len(root.parts)] != "sub-02"]
print("\n".join(str(p.relative_to(root)) for p in shown))

# %%
# :func:`~mne_rt.io.save_as_bids` writes the EEG in a format other BIDS
# tools read (BrainVision, through mne-bids) when a dataset is shared.
#
# Analysis
# --------
# The analysis needs only the files. For each run, alpha power is computed
# from its EEG in 1 s windows, the same way for the session's baseline, and
# expressed as the change from that baseline in dB. The reward rate comes
# from the run's ``_beh.tsv``.


def alpha_power(fname):
    raw = mne.io.read_raw_fif(fname, verbose=False)
    data = raw.get_data(picks=["P3", "P4", "O1", "O2"])
    n = int(raw.info["sfreq"])
    windows = np.stack([data[:, s : s + n] for s in range(0, data.shape[1] - n + 1, n // 2)])
    # Welch with 256-sample Hann segments overlapping by half, as sensor_power.
    n_fft = min(256, n)
    psd, freqs = psd_array_welch(
        windows, raw.info["sfreq"], fmin=8, fmax=13, n_fft=n_fft, n_overlap=n_fft // 2,
        window="hann", verbose=False,
    )
    return np.mean(psd.sum(axis=-1) * (freqs[1] - freqs[0]))  # V²


groups = pd.read_csv(root / "participants.tsv", sep="\t").set_index("participant_id")["group"]
rows = []
for beh in sorted(root.glob("sub-*/ses-*/beh/*_beh.tsv")):
    sub, ses, _, run = beh.name.split("_")[:4]
    eeg = beh.parents[1] / "eeg"
    baseline = alpha_power(eeg / f"{sub}_{ses}_task-baseline_eeg.fif")
    table = pd.read_csv(beh, sep="\t", na_values="n/a")
    rewarded = table.get("reward_sensor_power")
    rows.append(
        {
            "group": groups[sub],
            "session": int(ses[4:]),
            "run": run,
            "transfer": rewarded is None,
            "alpha_db": 10
            * np.log10(alpha_power(eeg / beh.name.replace("_beh.tsv", "_eeg.fif")) / baseline),
            "reward_rate": np.nan if rewarded is None else 100 * (rewarded > 0).mean(),
        }
    )
runs = pd.DataFrame(rows)
print(runs.round(1).to_string(index=False))

# %%
# The real participant's alpha rises from session to session, in the
# feedback runs and in the transfer run alike; the sham participant's stays
# near the baseline. Both got the same rewards, which is what a sham control
# needs: the participant cannot tell the conditions apart from how often they
# are rewarded.

fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
for group, color in (("real", "C0"), ("sham", "C1")):
    for transfer, ax in zip((False, True), axes):
        sel = runs[(runs.group == group) & (runs.transfer == transfer)]
        means = sel.groupby("session").alpha_db.mean()
        ax.plot(means.index, means.values, "o-", color=color, label=group)
for ax, title in zip(axes, ("Feedback runs", "Transfer runs")):
    ax.axhline(0, color="0.6", lw=1)
    ax.set(title=title, xlabel="Session", xticks=[1, 2])
axes[0].set_ylabel("Alpha change from baseline (dB)")
axes[0].legend(frameon=False)
plt.show()

# %%
# A real study has many participants per group, analysed with a mixed model
# of the change from baseline by group and session (participants as a random
# effect). The table above, one row per run, is the shape such a model reads.
#
# Replay any of these runs with :class:`~mne_rt.viz.SessionReplay`, or the
# runs of a session together with :class:`~mne_rt.viz.RunComparison`::
#
#     mne-rt replay sub-01/ses-02/beh/*_run-*_beh.json

# sphinx_gallery_thumbnail_path = '_static/thumbs/ex_sham_controlled_study.png'
