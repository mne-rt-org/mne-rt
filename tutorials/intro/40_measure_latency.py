"""
.. _tut-measure-latency:

Measure your own latency
========================

How long a sample takes to become feedback on your machine: the loop's latency,
from the amplifier's sample to the output, and the time each modality takes
per window. :doc:`/latency` gives our numbers; yours depend on the machine, the
stream and the modalities, so measure them before a study.
"""

# %%
# A stream to measure
# -------------------
# Latency needs the samples' timestamps on this machine's clock: a live stream
# connected with ``processing_flags="all"`` (clock synchronisation), as here.
# An amplifier's driver stamps each chunk when it pushes it, so the thread below
# stands in for one: it pushes 10 samples at a time (39 ms at 256 Hz), each
# chunk once its last sample is due.
#
# The mock player (``connect_to_lsl(mock_lsl=True)``) is not a good stand-in
# here: it stamps a chunk's samples ahead of time, so the latencies it gives
# read up to a chunk too short.

import json
import tempfile
import threading
import time
import uuid
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mne_lsl.lsl import StreamInfo, StreamOutlet, local_clock

from mne_rt import RTStream
from mne_rt.tools import simulate_nf_session

raw, _ = simulate_nf_session(duration=90.0, verbose=False)
data = raw.get_data().T.astype(np.float32)
sfreq, chunk = raw.info["sfreq"], 10

sinfo = StreamInfo("amplifier", "eeg", len(raw.ch_names), sfreq, "float32", uuid.uuid4().hex)
sinfo.set_channel_info(raw.info)
stop = threading.Event()


def amplifier():
    outlet = StreamOutlet(sinfo, chunk)
    t_next, k = local_clock(), 0
    while not stop.is_set():
        t_next += chunk / sfreq
        time.sleep(max(0.0, t_next - local_clock()))
        outlet.push_chunk(data[k : k + chunk])  # stamped now, as a driver does
        k = (k + chunk) % (len(data) - chunk)


threading.Thread(target=amplifier, daemon=True).start()

tmp = Path(tempfile.mkdtemp(prefix="mne_rt_latency_"))
nf = RTStream(
    subject_id="01",
    session="01",
    subjects_dir=str(tmp),
    montage="standard_1020",
    data_type="eeg",
    verbose=False,
)
nf.connect_to_lsl(stream_name="amplifier", processing_flags="all", verbose=False)
nf.record_baseline(baseline_duration=10, verbose=False)

# %%
# A session with ``estimate_delays=True``
# ---------------------------------------
# With ``estimate_delays=True``, :meth:`~mne_rt.RTStream.record_main` times
# every window: how old its newest sample is when it is read and when its
# outputs are sent, and how long each modality took to compute.

modalities = ["sensor_power", "entropy", "sensor_connectivity"]
nf.record_main(
    duration=30,
    modality=modalities,
    winsize=1.0,
    viewers=[],
    estimate_delays=True,
    verbose=False,
)

# %%
# The loop's latency
# ------------------
# ``nf.latencies`` holds two lists in seconds, one value per window:
#
# * ``"sample_to_read"``: from the newest sample's timestamp to the moment the
#   window is read. Mostly the wait in the amplifier's chunk and in LSL.
# * ``"sample_to_output"``: to the moment the window's outputs (OSC, LSL, the
#   protocol) have been sent: the latency to the feedback device, without its
#   own delay (a screen's refresh, a stimulator's).
#
# Their distributions say more than a mean: the tail is what a participant
# notices.

light = {"read": "#257de0", "output": "#f47230", "text": "#3d3d3a", "grid": "#e6e6e3"}
fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
for key, color, label in (
    ("sample_to_read", light["read"], "sample → read"),
    ("sample_to_output", light["output"], "sample → output"),
):
    ms = np.sort(np.asarray(nf.latencies[key]) * 1e3)
    med = np.median(ms)
    ax.step(
        ms,
        np.arange(1, ms.size + 1) / ms.size,
        where="post",
        color=color,
        lw=2,
        label=f"{label}, median {med:.1f} ms",
    )
    ax.plot(med, 0.5, "o", color=color, ms=8, mec="white", mew=2)
ax.legend(loc="lower right", frameon=False, labelcolor=light["text"])
ax.set(xlabel="Latency (ms)", ylabel="Share of windows", ylim=(0, 1.02))
ax.grid(color=light["grid"], lw=0.8)
ax.spines[["top", "right"]].set_visible(False)

# %%
# Each modality's time
# --------------------
# :meth:`~mne_rt.RTStream.save` writes the timing to ``delays/<stem>_delays.json``:
# for the acquisition, the artifact correction, the two latencies and each
# modality, the mean, spread, worst and 95th percentile in milliseconds, and,
# with ``delay_include_trace=True``, every window's value. The modalities run
# in parallel, so the slowest one sets the time to the output.

saved = nf.save(delay_include_trace=True)
stop.set()  # the stand-in amplifier
delays = json.loads(Path(saved["delays"]).read_text())
for name, summary in delays["methods"].items():
    print(f"{name:22s} mean {summary['mean_ms']:6.2f} ms   p95 {summary['p95_ms']:6.2f} ms")

fig, ax = plt.subplots(figsize=(7, 2.6), layout="constrained")
names = list(delays["methods"])
for k, name in enumerate(names):
    ms = np.asarray(delays["methods"][name]["trace_ms"])
    lo, q1, med, q3, hi = np.percentile(ms, [5, 25, 50, 75, 95])
    ax.plot([lo, hi], [k, k], color=light["read"], lw=1.5, alpha=0.5, solid_capstyle="round")
    ax.plot([q1, q3], [k, k], color=light["read"], lw=6, solid_capstyle="round")
    ax.plot(med, k, "o", color="white", ms=5, mec=light["read"], mew=1.5)
    ax.annotate(f"{med:.1f} ms", (hi, k), xytext=(8, -4), textcoords="offset points")
ax.set_yticks(range(len(names)), names)
ax.set_ylim(len(names) - 0.4, -0.6)
ax.set_xlabel("Time per window (ms): median, 25-75 % and 5-95 %")
ax.grid(axis="x", color=light["grid"], lw=0.8)
ax.spines[["top", "right", "left"]].set_visible(False)

# %%
# Reading your numbers
# --------------------
# * ``sample_to_read`` spreads over one chunk (0 to 39 ms here): a window is
#   read at its own time, anywhere between two of the amplifier's pushes. A
#   smaller chunk, if the device allows it, narrows it.
# * The gap between ``sample_to_read`` and ``sample_to_output`` is the
#   computation, about the slowest modality's time (here
#   ``sensor_connectivity``). If it is too long, choose lighter modalities,
#   fewer channels (``picks``), or a longer step.
# * The loop's latency should stay a small share of the window's step (here
#   500 ms): if it nears the step, windows queue and feedback lags further
#   behind.
# * On a live stream, connect with ``processing_flags="all"``; without clock
#   synchronisation the latencies are not measured, and a warning says so.
#
# To compare channel counts, chunk sizes and every modality at once,
# ``benchmarks/latency.py`` in the repository runs the measurements behind
# :doc:`/latency`.

# sphinx_gallery_thumbnail_path = '_static/thumbs/40_measure_latency.png'
