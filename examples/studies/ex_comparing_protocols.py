"""
.. _ex-comparing-protocols:

Comparing two protocols in a crossover design
=============================================

A fixed against an adaptive threshold, the order counterbalanced across sessions.

Which protocol to use, a fixed threshold or one that adapts? One participant
tries both, in two sessions, with the order reversed in the second: a
crossover. Each run's protocol is written into the session's ``scans.tsv``,
and the comparison is made offline from the saved files.

.. admonition:: Simulated participant

    The recording is synthetic. The participant's alpha fades over each
    session, as with fatigue, so whichever protocol comes second meets a
    weaker signal: the order effect a crossover is there to balance.
"""

# %%
# The participant
# ---------------

import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd

from mne_rt import RTStream
from mne_rt.protocols import ThresholdProtocol

sfreq = 256.0
ch_names = ["Fp1", "Fp2", "C3", "C4", "P3", "P4", "O1", "O2"]
info = mne.create_info(ch_names, sfreq, ch_types="eeg")
info.set_montage("easycap-M1")


def recording(seed, duration_s=90.0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(duration_s * sfreq)) / sfreq
    data = 3e-6 * rng.standard_normal((len(ch_names), t.size))
    fading = 1.25 - 0.5 * np.minimum(t, 60) / 60  # alpha fades over the session
    waxing = 0.6 + 0.4 * np.sin(2 * np.pi * t / 5)
    data[4:] += 6e-6 * fading * waxing * np.sin(2 * np.pi * 10 * t)
    return data


# %%
# Two protocols, two orders
# -------------------------
# Both are :class:`~mne_rt.protocols.ThresholdProtocol`. The fixed one keeps
# the threshold a short calibration run gives at the start of each session,
# its median. The adaptive one starts there too and, after its first 10
# windows, moves it to reward about 60 % of the windows. Session 1 runs them fixed then adaptive,
# session 2 adaptive then fixed.


def make(name, threshold):
    adaptive = name == "adaptive"
    return ThresholdProtocol(
        threshold=threshold, adaptive=adaptive, target_hit_rate=0.6, adapt_rate=0.5
    )


orders = {"01": ("fixed", "adaptive"), "02": ("adaptive", "fixed")}
root = Path(tempfile.mkdtemp(prefix="mne_rt_crossover_"))
for session, order in orders.items():
    nf = RTStream(
        subject_id="01",
        session=session,
        subjects_dir=str(root),
        montage="easycap-M1",
        data_type="eeg",
        verbose=False,
    )
    nf.connect_to_array(recording(int(session)), info, n_repeat=np.inf, verbose=False)
    # Kept open for the runs, and not saved as one of them.
    nf.record_main(
        duration=8, modality="sensor_power", viewers=[], save=(), disconnect=False, verbose=False
    )
    threshold = float(np.nanmedian(nf.nf_data["sensor_power"]))
    run = dict(duration=15, modality="sensor_power", viewers=[], save=("tsv",))
    nf.run_blocks(
        [dict(run, protocol=make(name, threshold)) for name in order],
        rest_duration=1,
        verbose=False,
    )
    # BIDS keeps what differs between a session's runs in its scans.tsv.
    beh = sorted((root / f"sub-01/ses-{session}/beh").glob("*_run-*_beh.tsv"))
    pd.DataFrame(
        {"filename": [f"beh/{f.name}" for f in beh], "protocol": order, "position": [1, 2]}
    ).to_csv(root / f"sub-01/ses-{session}/sub-01_ses-{session}_scans.tsv", sep="\t", index=False)

# %%
# Analysis
# --------
# Each run's reward rate, from its ``_beh.tsv``, with its protocol and
# position from ``scans.tsv``.

rows = []
for scans in sorted(root.glob("sub-01/ses-*/*_scans.tsv")):
    for _, scan in pd.read_csv(scans, sep="\t").iterrows():
        table = pd.read_csv(scans.parent / scan.filename, sep="\t", na_values="n/a")
        rows.append(
            {
                "session": scans.parent.name,
                "protocol": scan.protocol,
                "position": scan.position,
                "reward_rate": 100 * (table.reward_sensor_power > 0).mean(),
            }
        )
runs = pd.DataFrame(rows)
print(runs.round(1).to_string(index=False))

# %%
# The fixed threshold rewards less in second position, after the alpha has
# faded: within one session, its result depends on the order. The adaptive
# one holds its rate in either position. Averaging each protocol over both
# positions, as the crossover allows, compares the protocols with the order
# effect balanced out.

fig, ax = plt.subplots(figsize=(5.5, 3.6), layout="constrained")
for name, color in (("fixed", "C0"), ("adaptive", "C1")):
    sel = runs[runs.protocol == name].sort_values("position")
    ax.plot(sel.position, sel.reward_rate, "o-", color=color, label=name)
    ax.axhline(sel.reward_rate.mean(), color=color, ls=":", lw=1)
ax.set(
    xlabel="Position in the session",
    ylabel="Reward rate (%)",
    xticks=[1, 2],
    xlim=(0.7, 2.3),
    ylim=(0, 100),
)
ax.legend(title="Protocol (dotted: mean)", frameon=False)
plt.show()

# %%
# With several participants, alternate the two orders between them, and
# test the protocol effect in a model with order (or period) as a term.

# sphinx_gallery_thumbnail_path = '_static/thumbs/ex_comparing_protocols.png'
