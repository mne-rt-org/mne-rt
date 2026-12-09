"""
.. _tut-source-space:

Source space
============

Scalp channels each see a mixture of many brain regions. The source-space
modalities first estimate the activity of the cortex from all channels, with
an inverse model, then measure it in named regions: their power, their
coupling, or a graph over several of them.
"""

# %%
# A signal from known regions
# ---------------------------
# :func:`~mne_rt.tools.simulate_raw` places a rhythm in one region of the
# ``fsaverage`` template brain and projects it to 64 EEG electrodes, with
# sensor noise. Here a 10 Hz rhythm comes from the left and the right lateral
# occipital regions at once, in 10 s bursts every 20 s, so the two regions
# are active, and in phase, together. The first run fetches ``fsaverage``
# (about 700 MB).

import tempfile

import matplotlib.pyplot as plt
import numpy as np

from mne_rt import RTStream
from mne_rt.tools import simulate_raw

bursts = dict(frequency=10.0, amplitude=40.0, duration=10.0, gap_duration=20.0)
raws = [
    simulate_raw(
        brain_label=f"lateraloccipital-{hemi}",
        n_repetition=4,
        start=20.0,  # the first 20 s are without bursts, for the baseline
        add_eog_artifacts=False,
        fname_save=tempfile.mkdtemp() + f"/sim_{hemi}-raw.fif",
        verbose=False,
        **bursts,
    )
    for hemi in ("lh", "rh")
]
data = raws[0].get_data() + raws[1].get_data()  # each brings its own sensor noise

# %%
# The baseline and the inverse
# ----------------------------
# The inverse model is built from the baseline: its noise covariance, with a
# forward model of ``fsaverage`` for the session's montage. A baseline
# without the activity of interest gives the cleanest noise estimate, so it
# is recorded during the first 20 s, before the bursts. The inverse, dSPM by
# default (``method`` in ``source_power``, ``inverse_method`` in the
# others), is then fixed for the session, as are the rows of it for each
# region, so each window costs one matrix product.

nf = RTStream(
    subject_id="01",
    session="01",
    subjects_dir=tempfile.mkdtemp(prefix="mne_rt_source_"),
    montage="biosemi64",
    data_type="eeg",
    verbose=False,
)
nf.connect_to_array(data, raws[0].info, n_repeat=np.inf, verbose=False)
nf.record_baseline(baseline_duration=15, verbose=False)

# %%
# The session
# -----------
# Regions are named as in the atlas, here Desikan-Killiany (``aparc``), the
# session's default (``RTStream(source_atlas=...)`` changes it). Two
# instances of ``source_power`` measure the left lateral occipital region and
# a region without the rhythm, the left precentral gyrus, for comparison.
# ``source_connectivity`` measures the coherence of the two occipital
# regions, and ``source_graph`` learns a graph over four regions and reports
# the edge between those two.

occipital = ["lateraloccipital-lh", "lateraloccipital-rh"]
modalities = [
    "source_power@occipital",
    "source_power@precentral",
    "source_connectivity",
    "source_graph",
]
nf.record_main(
    duration=40,
    modality=modalities,
    winsize=2.0,
    signal_smoothing=1.0,
    modality_params={
        "source_power@occipital": {"rois": ["lateraloccipital-lh"]},
        "source_power@precentral": {"rois": ["precentral-lh"]},
        "source_connectivity": {"rois": occipital, "pairs": [occipital]},
        "source_graph": {
            "rois": occipital + ["precentral-lh", "precentral-rh"],
            "pair": occipital,
        },
    },
    show_nf_signal=False,
    show_raw_signal=False,
    verbose=False,
)

# %%
# Power rises in the occipital region with each burst and stays low in the
# precentral one: the inverse separates them, though both are seen by every
# electrode. The coupling and the graph's edge between the two occipital
# regions rise with the bursts too.

onsets = np.asarray(nf.window_onsets) - nf.window_onsets[0]
fig, axes = plt.subplots(3, 1, sharex=True, figsize=(8, 6), layout="constrained")
for name, color in [("source_power@occipital", "#7E6BC4"), ("source_power@precentral", "0.6")]:
    axes[0].plot(onsets, nf.nf_data[name], color=color, lw=1.6, label=name.split("@")[1])
axes[0].legend(frameon=False, loc="upper right")
axes[0].set_title("source_power", loc="left", fontsize=10)
for ax, name in zip(axes[1:], modalities[2:]):
    ax.plot(onsets, nf.nf_data[name], color="#5DA5A4", lw=1.6)
    ax.set_title(name, loc="left", fontsize=10)
for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
axes[-1].set_xlabel("Time (s)")

# %%
# Regions, atlases and the participant's own brain
# ------------------------------------------------
# * Any label of the atlas can be a region, and a region can be several
#   labels, as ``rois`` is a list. ``atlas`` in a modality's parameters
#   overrides the session's atlas for that modality alone.
# * With the participant's own MRI, processed by FreeSurfer, pass
#   ``RTStream(mri=True, subject_fs_id=..., subjects_fs_dir=...)``; the
#   forward model is then built on their anatomy instead of ``fsaverage``.
# * Deep regions such as the thalamus or amygdala need a volume source space,
#   ``RTStream(source_space="volume")``, with the ``aparc+aseg`` atlas. There,
#   use ``inverse_method="LCMV"`` for connectivity: a minimum-norm estimate on
#   a volume returns magnitudes, without the sign connectivity needs.
# * A region close to others shares some of their activity, as the inverse
#   blurs it. Couplings between neighbouring regions are the most affected;
#   compare with a control region, as here.
#
# The :class:`~mne_rt.viz.BrainPlot` viewer shows these values live on the
# cortex; see :doc:`/visualization`.

# sphinx_gallery_thumbnail_path = '_static/thumbs/60_source_space.png'
