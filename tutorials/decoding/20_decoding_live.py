"""
.. _tut-decoding-live:

Decoding live
=============

A fitted decoder becomes a modality like any other: each window of the
session is classified, and the probability of one class is the feedback.
Here a decoder of left and right motor imagery, fitted on a calibration run,
follows a participant who switches hands every few seconds.
"""

# %%
# A calibration run and a session
# -------------------------------
# The same simulation as in :ref:`tut-decoding-fit`, made continuous:
# imagining one hand weakens the mu rhythm over the opposite motor cortex.
# The calibration run alternates cued 4 s blocks; the session, recorded
# later, alternates 8 s blocks, each announced by a marker.

import tempfile

import matplotlib.pyplot as plt
import mne
import numpy as np

from mne_rt import RTDecode, RTStream

mne.set_log_level("ERROR")
sfreq = 256.0
ch_names = "F3 Fz F4 FC3 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP4 P3 P4".split()
info = mne.create_info(ch_names, sfreq, ch_types="eeg")
info.set_montage("easycap-M1")
pos = np.array([info.get_montage().get_positions()["ch_pos"][ch] for ch in ch_names])
maps = {
    hand: np.exp(-np.linalg.norm(pos - pos[ch_names.index(ch)], axis=1) / 0.03)
    for hand, ch in (("left", "C4"), ("right", "C3"))
}


def simulate_run(n_blocks, block_s, seed):
    """Blocks alternating "right" and "left"; returns the data and each sample's hand."""
    rng = np.random.default_rng(seed)
    n = int(n_blocks * block_s * sfreq)
    t = np.arange(n) / sfreq
    hand = np.where((t // block_s).astype(int) % 2 == 0, "right", "left")
    data = 7e-6 * rng.standard_normal((len(ch_names), n))
    for side in ("left", "right"):
        # maps[side] is the cortex opposite that hand: its rhythm drifts in
        # frequency and amplitude, and weakens while that hand is imagined.
        freq = 11 + np.cumsum(rng.normal(0, 0.002, n))
        mu = np.sin(2 * np.pi * np.cumsum(freq) / sfreq)
        gain = np.where(hand == side, 3.5e-6, 6.5e-6) * rng.uniform(0.8, 1.2)
        data += np.outer(maps[side], gain * mu)
    return data, hand


calib, calib_hand = simulate_run(n_blocks=20, block_s=4.0, seed=0)
session, session_hand = simulate_run(n_blocks=6, block_s=8.0, seed=1)

# %%
# Fitting on the calibration run
# ------------------------------
# The calibration run is cut into 1 s epochs, the window length the session
# will use, each labelled with the hand of its block. The first second of
# each block is left out, while the rhythm changes.

win = int(1.0 * sfreq)
starts = [
    s
    for s in range(0, calib.shape[1] - win + 1, win // 2)
    if s % int(4.0 * sfreq) >= sfreq and calib_hand[s] == calib_hand[s + win - 1]
]
X = np.stack([calib[:, s : s + win] for s in starts])
y = calib_hand[starts]
decoder = RTDecode(info=info, spatial_filter="csp", n_components=4).fit(X, y)
print(f"{len(y)} calibration epochs; classes {list(decoder.classes_)}")

# %%
# The session
# -----------
# :meth:`~mne_rt.RTStream.set_decoder` attaches the decoder, and
# ``modality="decode"`` gives, for each window, the probability of
# ``decoder.classes_[1]``, here "right". The channels must be the ones the
# decoder was fitted on, in the same order, and the windows as long as its
# epochs.

nf = RTStream(
    subject_id="01",
    session="01",
    subjects_dir=tempfile.mkdtemp(prefix="mne_rt_decode_"),
    montage="easycap-M1",
    data_type="eeg",
    verbose=False,
)
nf.connect_to_array(session, info, verbose=False)
# The cue of each block, sent as it starts: the session labels each window
# with the last cue before it (``nf.window_conditions``).
nf.connect_marker_array(
    codes=[1, 2] * 3,
    onsets=[8.0 * k for k in range(6)],
    marker_id={"right": 1, "left": 2},
    verbose=False,
)
nf.set_decoder(decoder)
nf.record_main(
    duration=46,
    modality="decode",
    winsize=1.0,
    show_nf_signal=False,
    show_raw_signal=False,
    verbose=False,
)

# %%
# What the feedback shows
# -----------------------
# The probability of "right" rises in the right-hand blocks and falls in the
# left-hand ones. It changes over a few windows rather than at once: windows
# overlap, and :meth:`~mne_rt.RTStream.record_main` smooths each value with
# the previous ones (``signal_smoothing``). Each value is drawn at the end of
# its window, when it was computed, and with the cue in force then.

proba = np.asarray(nf.nf_data["decode"])
n = len(proba)
ends = np.asarray(nf.window_onsets[:n]) - nf.window_onsets[0] + 1.0
cue = np.asarray(nf.window_conditions[:n], dtype=object)
fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
shade = dict(step="post", color="#7E6BC4", alpha=0.12, lw=0, label='cue "right"')
ax.fill_between(ends, 0, 1, where=cue == "right", **shade)
ax.plot(ends, proba, color="#5DA5A4", lw=1.6, label='P("right")')
ax.axhline(0.5, color="0.6", lw=0.8, ls="--")
ax.set(xlabel="Time (s)", ylabel="Probability", ylim=(0, 1), xlim=(0, ends[-1]))
ax.legend(frameon=False, fontsize=8, loc="lower right", ncols=2)
ax.spines[["top", "right"]].set_visible(False)

# %%
# Over the session, the share of windows on the side of 0.5 their cue asks
# for, leaving out the first three windows after each cue, while the
# probability catches up:

cued = np.array([c in ("right", "left") for c in cue])
switch = np.r_[True, cue[1:] != cue[:-1]]
since = np.zeros(len(cue), int)
for k in range(1, len(cue)):
    since[k] = 0 if switch[k] else since[k - 1] + 1
settled = cued & (since >= 3)
correct = np.where(proba > 0.5, "right", "left") == cue
print(f"{correct[settled].mean():.0%} of settled windows on the cued side")

# %%
# In practice
# -----------
# The calibration run is recorded with cues, in the same session or an
# earlier one, filtered as the session will be (``bandpass_freq``), and
# checked as in :ref:`tut-decoding-fit` before it is used. ``class_index``
# in ``modality_params`` chooses which class's probability is reported, and
# protocols can reward it as any other value, from a fixed threshold to a
# staircase (:ref:`sphx_glr_auto_tutorials_protocols`).
#
# .. code-block:: python
#
#     nf.set_decoder(decoder)
#     nf.record_main(
#         duration=600,
#         modality="decode",
#         modality_params={"decode": {"class_index": 1}},
#         winsize=1.0,
#         protocol=ThresholdProtocol(threshold=0.6),
#     )
#
# ``mne-rt demo-decode`` runs the same steps on PhysioNet's motor imagery
# recordings from the command line.

# sphinx_gallery_thumbnail_path = '_static/thumbs/20_decoding_live.png'
