"""
.. _tut-bursts-asr:

Bursts: Artifact Subspace Reconstruction
========================================

Movement, electrode pops and muscle bursts are short and large, and each has a
map of its own. Artifact Subspace Reconstruction (ASR) learns from a clean
calibration how strong the data are allowed to be in every direction, and in
each window replaces what is far stronger by what the clean directions
predict.
"""

# %%
# A recording with known bursts
# -----------------------------
# Simulated EEG without artifacts, to which three kinds of burst are added
# after a 30 s calibration, so what ASR leaves can be compared with the clean
# signal: slow movement on most channels, electrode pops on one channel, and
# muscle activity (20-100 Hz) over one temporal side.

import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt

from mne_rt.preprocessing import ASRDenoiser
from mne_rt.simulation import simulate_nf_session

mne.set_log_level("ERROR")
sfreq = 256.0
raw, _ = simulate_nf_session(
    duration=90.0,
    sfreq=sfreq,
    n_channels=64,
    n_blinks=0,
    muscle_rate=0.0,
    drift_amplitude=0.0,
    rng=0,
    verbose=False,
)
clean = raw.get_data()
t = raw.times
n_ch = len(raw.ch_names)
rng = np.random.default_rng(0)
pos = np.array([raw.get_montage().get_positions()["ch_pos"][ch] for ch in raw.ch_names])

artifact = np.zeros_like(clean)
bursts = []  # (kind, slice)
for k, onset in enumerate(np.arange(33.0, 88.0, 5.0)):
    kind = ("movement", "pop", "muscle")[k % 3]
    span = slice(int(onset * sfreq), int((onset + 1.5) * sfreq))
    length = span.stop - span.start
    if kind == "movement":
        weights = rng.uniform(0.5, 1.0, n_ch) * rng.choice([-1, 1], n_ch)
        artifact[:, span] += 150e-6 * np.outer(weights, np.hanning(length))
    elif kind == "pop":
        ch = rng.integers(n_ch)
        artifact[ch, span] += 300e-6 * np.exp(-np.arange(length) / (0.2 * sfreq))
    else:
        side = np.clip(pos[:, 0] * rng.choice([-1, 1]) / 0.07, 0, 1) ** 2
        noise = rng.standard_normal((n_ch, length))
        sos = butter(4, [20, 100], "bandpass", fs=sfreq, output="sos")
        noise = sosfiltfilt(sos, noise, axis=1)
        artifact[:, span] += 40e-6 * side[:, None] * noise / noise.std()
    bursts.append((kind, span))
data = clean + artifact

calib = int(30 * sfreq)  # the first 30 s play the role of the baseline
chunk = int(0.5 * sfreq)  # the rest arrives in 0.5 s windows

# %%
# Calibrating and cleaning
# ------------------------
# :meth:`~mne_rt.preprocessing.ASRDenoiser.fit` cuts the calibration into windows as
# long as those it will clean, drops the most powerful tenth, and learns from
# the rest each direction's typical strength and spread. ``cutoff`` sets how
# many robust standard deviations above typical a direction must be to count
# as an artifact. :meth:`~mne_rt.preprocessing.ASRDenoiser.transform` then cleans one
# window at a time, and returns a window without artifacts unchanged.

asr = ASRDenoiser(cutoff=20).fit(data[:, :calib], sfreq=sfreq, window_len=0.5)
asr_out = np.hstack([asr.transform(data[:, i : i + chunk]) for i in range(calib, t.size, chunk)])

# %%
# One burst of each kind, on the channel where it is largest. The cleaned
# trace follows the clean one through each; only the end of the pop, once it
# has decayed below the threshold, stays.

fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), layout="constrained", sharey=False)
for ax, kind in zip(axes, ("movement", "pop", "muscle")):
    span = next(s for k, s in bursts if k == kind)
    ch = int(np.argmax(np.abs(artifact[:, span]).max(axis=1)))
    seg = slice(span.start - int(0.5 * sfreq), span.stop + int(0.5 * sfreq))
    ax.plot(t[seg], data[ch, seg] * 1e6, color="0.75", lw=1, label="with burst")
    cleaned = asr_out[ch, seg.start - calib : seg.stop - calib]
    ax.plot(t[seg], cleaned * 1e6, color="#7E6BC4", lw=1, label="ASR")
    ax.plot(t[seg], clean[ch, seg] * 1e6, color="k", lw=0.6, ls=":", label="clean")
    ax.set(title=f"{kind.capitalize()}, {raw.ch_names[ch]}", xlabel="Time (s)")
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel("µV")
axes[0].legend(frameon=False, fontsize=8)

# %%
# Choosing the cutoff
# -------------------
# Lowering the cutoff from 40 to 10 removes more of each burst, and below that
# little more; but it also changes windows that are clean, as the strongest
# direction of a short window always looks somewhat stronger than the
# calibration's. Below about 10, most clean windows are changed; 20, the
# default, leaves them alone.

in_burst = np.zeros(t.size, bool)
for _, span in bursts:
    in_burst[span] = True


def score(cutoff):
    model = ASRDenoiser(cutoff=cutoff).fit(data[:, :calib], sfreq=sfreq, window_len=0.5)
    left, changed, n_clean = [], 0, 0
    for i in range(calib, t.size, chunk):
        window = data[:, i : i + chunk]
        out = model.transform(window)
        if in_burst[i : i + chunk].any():
            error = np.linalg.norm(out - clean[:, i : i + chunk])
            left.append(error / np.linalg.norm(artifact[:, i : i + chunk]))
        else:
            n_clean += 1
            changed += not np.allclose(out, window)
    return np.median(left), changed / n_clean


cutoffs = [5, 10, 20, 40]
scores = np.array([score(c) for c in cutoffs])
fig, ax = plt.subplots(figsize=(5, 2.8), layout="constrained")
ax.plot(cutoffs, scores[:, 0], "o-", color="#7E6BC4", label="burst left")
ax.plot(cutoffs, scores[:, 1], "s-", color="#5DA5A4", label="clean windows changed")
ax.set(xscale="log", xlabel="cutoff")
ax.set_xticks(cutoffs, labels=[str(c) for c in cutoffs])
ax.xaxis.set_minor_locator(plt.matplotlib.ticker.NullLocator())
ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
ax.legend(frameon=False, fontsize=8)
ax.spines[["top", "right"]].set_visible(False)
for c, (left, changed) in zip(cutoffs, scores):
    print(f"cutoff {c:>2}: {left:.0%} of the bursts left, {changed:.0%} of clean windows changed")

# %%
# In a session
# ------------
# With ``artifact_correction="asr"``, :meth:`~mne_rt.RTStream.fit_asr`
# calibrates on the baseline, filtered as the session's stream will be. Give
# it the session's window length, and a high-pass in ``bandpass_freq``: ASR
# expects data without slow drifts, which would otherwise count as artifacts.
#
# .. code-block:: python
#
#     nf = RTStream(..., bandpass_freq=(1.0, 40.0), artifact_correction="asr")
#     nf.connect_to_lsl(...)
#     nf.record_baseline(baseline_duration=60)
#     nf.fit_asr(cutoff=20, window_len=1.0)
#     nf.record_main(duration=600, winsize=1.0, modality="sensor_power")
#
# The baseline should be as clean as it can be: what it contains, ASR learns
# to keep. ASR does not use the spectral weighting of the original method, so
# blinks, which the eye-blink methods handle better, count like any other
# activity.
#
# Other methods
# -------------
# For MEG, :class:`~mne_rt.preprocessing.RTMaxwellFilter` removes what comes from
# outside the head, using the physics of the field rather than statistics: see
# :ref:`sphx_glr_auto_examples_artifacts_ex_maxwell_realtime.py`. GEDAI, which
# separates what the head model can explain from what it cannot, runs on each
# window with the opt-in ``gedai`` extra (``fit_gedai(multiband="causal")``),
# under its authors' non-commercial licence.


# sphinx_gallery_thumbnail_path = '_static/thumbs/30_bursts_asr.png'
