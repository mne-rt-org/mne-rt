"""End-to-end latency of a neurofeedback session, from a sample to its output.

An LSL outlet plays the part of an amplifier: it pushes simulated EEG in chunks,
each stamped as it is pushed. A session computes a feature on each window and
sends it on an LSL outlet, and a separate inlet receives it. For each window this
reports, in ms:

- sample → read: how old the window's newest sample is when the loop reads it;
- sample → output: how old it is once the feature is computed and sent;
- output → received: the outlet-to-inlet transport;
- sample → received: the whole loop, as a stimulator listening on LSL sees it.

Run from the repository::

    python benchmarks/latency.py
    python benchmarks/latency.py --channels 32 64 128 --chunk-size 1 10 --duration 60

Results depend on the machine and its load; report them with the machine.
"""

import argparse
import json
import multiprocessing
import platform
import tempfile
import threading
import time
import uuid
from pathlib import Path

import mne
import numpy as np
from mne_lsl.lsl import StreamInfo, StreamInlet, StreamOutlet, local_clock, resolve_streams

from mne_rt import RTStream, set_log_level
from mne_rt.lsl_output import LSLSender


def _amplifier(name, n_channels, sfreq, chunk, stop):
    """Push chunks on time, each stamped when pushed, as an amplifier's driver does.

    In its own process, as a driver is: spinning in a thread would hold the GIL
    the session's loop needs, and add that wait to what is measured.
    """
    montage = mne.channels.make_standard_montage("biosemi128")
    info = mne.create_info(montage.ch_names[:n_channels], sfreq, "eeg")
    sinfo = StreamInfo(name, "eeg", n_channels, sfreq, "float32", uuid.uuid4().hex)
    sinfo.set_channel_info(info)
    outlet = StreamOutlet(sinfo, chunk)
    rng = np.random.default_rng(0)
    period = chunk / sfreq
    t_next = local_clock()
    while not stop.is_set():
        t_next += period
        while local_clock() < t_next:
            pass  # spin: a sleep's wake-up jitter would be measured as latency
        samples = (10e-6 * rng.standard_normal((chunk, n_channels))).astype(np.float32)
        outlet.push_sample(samples[0]) if chunk == 1 else outlet.push_chunk(samples)
    del outlet


def _receive(name: str, received: list, ready: threading.Event, stop: threading.Event):
    found = resolve_streams(timeout=10.0, name=name)
    if not found:
        return  # ready stays unset; run() reports it
    inlet = StreamInlet(found[0])
    inlet.open_stream(timeout=10.0)
    ready.set()
    while not stop.is_set():
        _, ts = inlet.pull_sample(timeout=0.2)
        if ts is not None:
            received.append((float(ts), local_clock()))
    inlet.close_stream()


def run(n_channels, sfreq, chunk_size, winsize, modality, duration, tmp):
    name = f"bench-{uuid.uuid4().hex[:8]}"
    stop_amp = multiprocessing.Event()
    amp = multiprocessing.Process(
        target=_amplifier,
        args=(f"{name}-eeg", n_channels, sfreq, chunk_size, stop_amp),
        daemon=True,
    )
    amp.start()
    sender = LSLSender(stream_name=name)
    sender.push([modality], [0.0])  # the outlet exists before the inlet looks for it
    received, ready, stop = [], threading.Event(), threading.Event()
    thread = threading.Thread(target=_receive, args=(name, received, ready, stop), daemon=True)
    thread.start()
    if not ready.wait(15.0):
        stop_amp.set()
        raise RuntimeError("The output's inlet could not connect.")
    nf = RTStream(subject_id="bench", session="01", subjects_dir=tmp / "out", montage=None)
    try:
        nf.connect_to_lsl(stream_name=f"{name}-eeg", processing_flags=["clocksync"], timeout=15.0)
        time.sleep(2.0)  # clocksync's first offset estimates can be far off
        received.clear()
        nf.record_main(
            duration=duration,
            modality=modality,
            winsize=winsize,
            viewers=[],
            outputs=[sender],
            save=(),
            estimate_delays=True,
        )
    finally:
        stop.set()
        thread.join(2.0)
        nf._disconnect()
        sender.close()
        stop_amp.set()
        amp.join(5.0)

    read = np.asarray(nf.latencies["sample_to_read"])
    out = np.asarray(nf.latencies["sample_to_output"])
    # One output per sent window, received in the order sent: the k-th received
    # is the k-th sent window, whose age at sending is out[k].
    transport = np.array([a - p for p, a in received])
    n = min(out.size, transport.size)
    if not n:
        raise RuntimeError(f"{out.size} windows sent, {transport.size} outputs received.")
    return {
        "sample -> read": read,
        "sample -> output": out,
        "output -> received": transport[:n],
        "sample -> received": out[:n] + transport[:n],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--channels", type=int, nargs="+", default=[32, 64, 128])
    p.add_argument("--sfreq", type=float, default=512.0)
    p.add_argument("--chunk-size", type=int, nargs="+", default=[10])
    p.add_argument("--winsize", type=float, default=1.0)
    p.add_argument("--modality", default="sensor_power")
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument("--json", type=Path, help="Also write the results to this file.")
    args = p.parse_args()
    set_log_level("ERROR")

    print(f"{platform.platform()}, {platform.processor() or platform.machine()}")
    print(f"{args.modality}, {args.sfreq:g} Hz, {args.winsize:g} s windows\n")
    print(f"{'channels':>8} {'chunk':>5}  {'step':<20} {'median':>7} {'p95':>7} {'max':>7}")
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for n_ch in args.channels:
            for chunk in args.chunk_size:
                steps = run(
                    n_ch, args.sfreq, chunk, args.winsize, args.modality, args.duration, Path(tmp)
                )
                for step, vals in steps.items():
                    ms = 1e3 * vals
                    row = dict(
                        channels=n_ch,
                        chunk=chunk,
                        step=step,
                        median=float(np.median(ms)),
                        p95=float(np.percentile(ms, 95)),
                        max=float(ms.max()),
                        n=int(ms.size),
                    )
                    results.append(row)
                    print(
                        f"{n_ch:>8} {chunk:>5}  {step:<20} {row['median']:>7.1f} "
                        f"{row['p95']:>7.1f} {row['max']:>7.1f}"
                    )
    if args.json:
        args.json.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
