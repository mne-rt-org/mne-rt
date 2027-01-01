"""End-to-end latency of a neurofeedback session, from a sample to its output.

An LSL outlet plays the part of an amplifier: it pushes simulated EEG in chunks,
each stamped as it is pushed. A session computes a feature on each window and
sends it on an LSL outlet, and a separate inlet receives it. For each window this
reports, in ms:

- sample → read: how old the window's newest sample is when the loop reads it;
- sample → output: how old it is once the feature is computed and sent;
- output → received: the outlet-to-inlet transport;
- sample → received: the whole loop, as a stimulator listening on LSL sees it.

It also times each feature method and each artifact correction on its own, on
a replayed 64-channel recording, as the session's per-window compute time, and
each live viewer's frame, from new data to painted, on this screen.

Run from the repository::

    python benchmarks/latency.py
    python benchmarks/latency.py --channels 32 64 128 --chunk-size 1 10 --duration 60
    python benchmarks/latency.py --viewers 32 64 128 --channels --methods --corrections
    python benchmarks/latency.py --json results.json --plot figures/
    python benchmarks/latency.py --from-json results.json --plot figures/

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


#: Sensor-space methods that run without extra input (templates, a decoder, a head model).
METHODS = (
    "sensor_power band_ratio erd_ers laterality laterality_erd_ers hjorth spectral_centroid "
    "argmax_freq individual_peak_power peak_alpha_freq scp entropy instantaneous_phase "
    "sensor_connectivity connectivity_ratio cfc_sensor sensor_graph"
).split()

#: Source-space methods on fsaverage, as (label, modality, parameters).
SOURCE_METHODS = [
    ("source_power (dSPM)", "source_power", {}),
    ("source_power (MNE)", "source_power", {"inverse_method": "MNE"}),
    ("source_power (sLORETA)", "source_power", {"inverse_method": "sLORETA"}),
    ("source_power (eLORETA)", "source_power", {"inverse_method": "eLORETA"}),
    ("source_connectivity", "source_connectivity", {}),
    ("source_graph", "source_graph", {}),
]

#: Artifact corrections, as (label, artifact_correction, fit after the baseline).
CORRECTIONS = [
    ("ASR", "asr", lambda nf: nf.fit_asr()),
    ("LMS", "lms", lambda nf: None),
    ("ORICA", "orica", lambda nf: nf.get_blink_template()),
    ("GEDAI", "gedai", lambda nf: (nf.get_blink_template(), nf.fit_gedai())),
    ("GEDAI multiband", "gedai", lambda nf: nf.fit_gedai(multiband="causal")),
]

#: Each method's family, for the figure's colours.
FAMILIES = {
    "band power": (
        "sensor_power band_ratio erd_ers laterality laterality_erd_ers individual_peak_power"
    ).split(),
    "spectral shape": "spectral_centroid argmax_freq peak_alpha_freq".split(),
    "time domain and phase": "hjorth scp entropy instantaneous_phase".split(),
    "connectivity and coupling": (
        "sensor_connectivity connectivity_ratio cfc_sensor sensor_graph"
    ).split(),
    "source space": [label for label, _, _ in SOURCE_METHODS],
    "artifact correction": [label for label, _, _ in CORRECTIONS],
}


def _family(label):
    return next((f for f, ms in FAMILIES.items() if label in ms), "other")


def time_methods(methods, duration, winsize, tmp, *, raw, montage=None):
    """Each method's per-window compute time, alone, on a replayed recording.

    *methods* holds (label, modality, parameters). Also returns, per method, the
    time record_main took beyond the session itself: its preparation (an inverse
    model for source space), done once before the first window.
    """
    times, setup = {}, {}
    for label, m, params in methods:
        nf = RTStream(
            subject_id="bench",
            session="01",
            subjects_dir=tmp / "out",
            montage=montage,
            data_type="eeg",
        )
        nf.connect_to_array(raw.get_data(), raw.info, n_repeat=np.inf)
        try:
            nf.record_baseline(baseline_duration=10.0)
            t0 = time.perf_counter()
            nf.record_main(
                duration=duration,
                modality=m,
                winsize=winsize,
                viewers=[],
                save=(),
                estimate_delays=True,
                modality_params={m: params} if params else None,
            )
            setup[label] = max(0.0, time.perf_counter() - t0 - duration)
            vals = np.concatenate([np.asarray(v) for v in nf.method_delays.values()])
            if not vals.size:
                raise RuntimeError("no window was timed")
            times[label] = vals
        except Exception as err:
            # One method failing must not lose the others, nor the loop's results.
            print(f"  {label:<24} skipped: {type(err).__name__}: {err}")
            continue
        finally:
            nf._disconnect()
        print(
            f"  {label:<24} {1e3 * np.median(times[label]):>7.2f} ms median, "
            f"n={times[label].size}, setup {setup[label]:.1f} s"
        )
    return times, setup


def time_corrections(corrections, duration, winsize, tmp, *, raw):
    """Each artifact correction's time per window, in a sensor_power session."""
    times = {}
    for label, correction, fit in corrections:
        nf = RTStream(
            subject_id="bench",
            session="01",
            subjects_dir=tmp / "out",
            montage=None,
            data_type="eeg",
            artifact_correction=correction,
        )
        nf.connect_to_array(raw.get_data(), raw.info, n_repeat=np.inf)
        try:
            nf.record_baseline(baseline_duration=10.0)
            fit(nf)
            nf.record_main(
                duration=duration,
                modality="sensor_power",
                winsize=winsize,
                viewers=[],
                save=(),
                estimate_delays=True,
            )
            vals = np.asarray(nf.artifact_delays)
            if not vals.size:
                raise RuntimeError("no window was corrected")
            times[label] = vals
        except Exception as err:
            print(f"  {label:<24} skipped: {type(err).__name__}: {err}")
            continue
        finally:
            nf._disconnect()
        print(f"  {label:<24} {1e3 * np.median(vals):>7.2f} ms median, n={vals.size}")
    return times


#: Viewers timed by --viewers, and how often a session refreshes each (Hz).
VIEWERS = {"RawPlot": 30, "NFPlot": 30, "PSDPlot": 2, "TopomapPlot": 2, "SpectrogramPlot": 2}


def time_viewers(channels, frames=60):
    """Each viewer's frame on this screen: new data in, then painted.

    A frame is ``push`` (RawPlot: its 30 Hz flush) and the event loop's paint,
    as a session's timers run them. Simulated EEG on a BioSemi montage.
    """
    from qtpy.QtWidgets import QApplication

    from mne_rt.viz import NFPlot, PSDPlot, RawPlot, SpectrogramPlot, TopomapPlot

    app = QApplication.instance() or QApplication([])
    sfreq, rng, rows = 512.0, np.random.default_rng(0), []
    for n_ch in channels:
        info = mne.create_info(
            mne.channels.make_standard_montage(f"biosemi{n_ch}").ch_names, sfreq, "eeg"
        )
        info.set_montage(f"biosemi{n_ch}")
        window = lambda: 20e-6 * rng.standard_normal((n_ch, int(sfreq)))  # noqa: E731
        makers = {
            "RawPlot": lambda: RawPlot(info.ch_names, sfreq=sfreq, info=info),
            "NFPlot": lambda: NFPlot(["sensor_power"], {"sensor_power": 1.0}, 30.0),
            "PSDPlot": lambda: PSDPlot(info),
            "TopomapPlot": lambda: TopomapPlot(info, sfreq),
            "SpectrogramPlot": lambda: SpectrogramPlot(info, step=0.5),
        }
        for name, make in makers.items():
            w = make()
            w.show()
            for _ in range(10):
                app.processEvents()
            if name == "RawPlot":
                w.push(window()[:, : int(sfreq) // 2])  # fill a little before timing
                chunk = 20e-6 * rng.standard_normal((n_ch, int(sfreq / 30)))
                step = lambda: (w.push(chunk), w._flush_data_queue())  # noqa: E731
            elif name == "NFPlot":
                step = lambda: w.push([float(rng.standard_normal())])  # noqa: E731
            else:
                data = window()
                step = lambda: w.push(data)  # noqa: E731
            ms = []
            for k in range(frames + 5):
                t0 = time.perf_counter()
                step()
                app.processEvents()
                if k >= 5:  # the first frames lay the window out
                    ms.append(1e3 * (time.perf_counter() - t0))
            w.close()
            app.processEvents()
            ms = np.asarray(ms)
            rows.append(
                dict(
                    viewer=name,
                    channels=n_ch,
                    median=float(np.median(ms)),
                    p95=float(np.percentile(ms, 95)),
                    values_ms=[round(float(v), 3) for v in ms],
                )
            )
            print(
                f"  {name:<16} {n_ch:>4} ch  {rows[-1]['median']:>6.1f} ms median, "
                f"{rows[-1]['p95']:>6.1f} p95 (refreshed at {VIEWERS[name]} Hz in a session)"
            )
    return rows


#: The figures' inks and series, light and dark (each validated for its surface).
_STYLES = {
    "light": dict(
        text="#191919",
        muted="#666666",
        grid="#e7e7e7",
        series=["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2"],
    ),
    "dark": dict(
        text="#efefef",
        muted="#9c9c9c",
        grid="#303030",
        series=["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#9887ef"],
    ),
}


def plot(results, out_dir):
    """The loop's latency by chunk size, and each method's compute time, each
    drawn for a light and a dark page (``*_dark.png``) on a transparent ground."""
    import matplotlib

    matplotlib.use("Agg")
    out_dir.mkdir(parents=True, exist_ok=True)
    for mode, style in _STYLES.items():
        suffix = "" if mode == "light" else "_dark"
        if results.get("loop"):
            _plot_loop(results, out_dir / f"latency_loop{suffix}.png", **style)
        if results.get("methods"):
            _plot_methods(results, out_dir / f"latency_methods{suffix}.png", **style)


def _rc(text, muted, grid):
    return {
        "font.size": 10,
        "font.family": "sans-serif",
        "axes.edgecolor": grid,
        "axes.labelcolor": muted,
        "axes.titlecolor": text,
        "xtick.color": muted,
        "ytick.color": muted,
        "text.color": text,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.facecolor": "none",
        "figure.facecolor": "none",
        "savefig.transparent": True,
    }


def _plot_loop(results, path, *, text, muted, grid, series):
    import matplotlib.pyplot as plt

    loop = results["loop"]
    channels = sorted({r["channels"] for r in loop})
    chunks = sorted({r["chunk"] for r in loop})
    with plt.rc_context(_rc(text, muted, grid)):
        fig, axes = plt.subplots(
            1, len(channels), figsize=(3.4 * len(channels), 3.1), sharex=True, sharey=True
        )
        axes = np.atleast_1d(axes)
        for ax, n_ch in zip(axes, channels):
            for k, chunk in enumerate(chunks):
                rows = [
                    r
                    for r in loop
                    if r["channels"] == n_ch
                    and r["chunk"] == chunk
                    and r["step"] == "sample -> received"
                ]
                if not rows:
                    continue
                ms = np.sort(rows[0]["values_ms"])
                y = np.arange(1, ms.size + 1) / ms.size
                color = series[k % len(series)]
                ax.step(
                    ms,
                    y,
                    where="post",
                    color=color,
                    lw=2,
                    solid_capstyle="round",
                    label=f"{chunk} sample{'s' if chunk > 1 else ''} per chunk",
                )
                med = float(np.median(ms))
                ax.plot([med], [0.5], "o", ms=7, color=color, mec="none")
                ax.annotate(
                    f"{med:.1f}",
                    (med, 0.5),
                    xytext=(6, -2),
                    textcoords="offset points",
                    fontsize=8,
                    color=text,
                    ha="left",
                    va="top",
                )
            ax.set_title(f"{n_ch} channels", fontsize=10, loc="left", pad=8)
            ax.grid(color=grid, lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(length=0)
            ax.set_xlabel("sample to received (ms)")
        axes[0].set_ylabel("fraction of windows")
        axes[0].set_ylim(0, 1.03)
        axes[0].set_xlim(left=0)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(
            handles,
            [*labels[:-1], labels[-1] + "    ● median, ms"] if labels else labels,
            loc="upper center",
            ncol=len(labels),
            fontsize=9,
            frameon=False,
            handlelength=1.6,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        fig.savefig(path, dpi=150)
        plt.close(fig)


def _plot_methods(results, path, *, text, muted, grid, series):
    import matplotlib.pyplot as plt
    import matplotlib.ticker
    from matplotlib.patches import Patch

    methods = {m: v for m, v in results["methods"].items() if v["values_ms"]}
    if not methods:
        return
    fams = [*FAMILIES, "other"]
    names = sorted(methods, key=lambda m: np.median(methods[m]["values_ms"]))
    data = [methods[m]["values_ms"] for m in names]
    with plt.rc_context(_rc(text, muted, grid)):
        fig, ax = plt.subplots(figsize=(8.0, 0.3 * len(names) + 1.3))
        for i, (name, vals) in enumerate(zip(names, data), start=1):
            color = series[fams.index(_family(name)) % len(series)]
            q1, med, q3 = np.percentile(vals, [25, 50, 75])
            lo, hi = np.percentile(vals, [5, 95])
            ax.plot([lo, hi], [i, i], color=color, lw=1.2, alpha=0.6, solid_capstyle="round")
            ax.plot([q1, q3], [i, i], color=color, lw=7, alpha=0.35, solid_capstyle="round")
            ax.plot([med], [i], "o", ms=6, color=color, mec="none")
            ax.text(
                1.01,
                i,
                f"{med:.1f} ms",
                transform=ax.get_yaxis_transform(),
                fontsize=8,
                color=text,
                va="center",
            )
        ax.set_yticks(range(1, len(names) + 1), names, fontsize=9, color=text)
        ax.set_ylim(0.4, len(names) + 0.6)
        ax.set_xscale("log")
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_xlabel(f"compute time per window (ms, log scale), {results['methods_setup']}")
        ax.grid(axis="x", color=grid, lw=0.8, which="major")
        ax.grid(axis="x", color=grid, lw=0.4, which="minor")
        ax.set_axisbelow(True)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", which="both", length=0)
        present = [f for f in fams if any(_family(n) == f for n in names)]
        ax.legend(
            handles=[Patch(color=series[fams.index(f) % len(series)], label=f) for f in present],
            loc="lower center",
            bbox_to_anchor=(0.5, 1.0),
            ncol=min(3, len(present)),
            fontsize=8,
            frameon=False,
            handlelength=1.0,
        )
        fig.text(
            0.01,
            0.005,
            "dot: median · thick bar: middle half of the windows · thin bar: 5th to 95th percentile",
            fontsize=7.5,
            color=muted,
        )
        fig.tight_layout(rect=(0, 0.02, 1, 1))
        fig.savefig(path, dpi=150)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--channels", type=int, nargs="*", default=[32, 64, 128], help="None: skip the loop."
    )
    p.add_argument("--sfreq", type=float, default=512.0)
    p.add_argument("--chunk-size", type=int, nargs="+", default=[10])
    p.add_argument("--winsize", type=float, default=1.0)
    p.add_argument("--modality", default="sensor_power")
    p.add_argument("--duration", type=float, default=30.0)
    p.add_argument(
        "--methods",
        nargs="*",
        default=METHODS,
        help="Feature methods to time one by one (none: skip). Default: every sensor-space "
        "method that needs no extra input.",
    )
    p.add_argument(
        "--source",
        action="store_true",
        help="Also time the source-space methods on fsaverage (fetched on first use, ~700 MB).",
    )
    p.add_argument(
        "--corrections",
        nargs="*",
        default=[label for label, _, _ in CORRECTIONS],
        help="Artifact corrections to time (none: skip). GEDAI needs the gedai extra, "
        "ORICA's blink template onnxruntime or torch.",
    )
    p.add_argument(
        "--viewers",
        type=int,
        nargs="*",
        default=[],
        help="Also time each viewer's frame, in windows on this screen, at these channel "
        "counts (32, 64 or 128: BioSemi montages).",
    )
    p.add_argument("--method-duration", type=float, default=30.0)
    p.add_argument("--json", type=Path, help="Also write the results to this file.")
    p.add_argument("--from-json", type=Path, help="Plot results saved with --json; run nothing.")
    p.add_argument("--plot", type=Path, help="Draw the figures into this folder.")
    args = p.parse_args()
    set_log_level("ERROR")
    if args.from_json:
        if not args.plot:
            p.error("--from-json needs --plot.")
        plot(json.loads(args.from_json.read_text()), args.plot)
        return

    print(f"{platform.platform()}, {platform.processor() or platform.machine()}")
    print(f"{args.modality}, {args.sfreq:g} Hz, {args.winsize:g} s windows\n")
    print(f"{'channels':>8} {'chunk':>5}  {'step':<20} {'median':>7} {'p95':>7} {'max':>7}")
    loop, viewers = [], []
    methods = {}
    if args.viewers:
        print("Each viewer's frame, from new data to painted:")
        viewers = time_viewers(args.viewers)
        print()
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
                        values_ms=[round(float(v), 4) for v in ms],
                    )
                    loop.append(row)
                    print(
                        f"{n_ch:>8} {chunk:>5}  {step:<20} {row['median']:>7.1f} "
                        f"{row['p95']:>7.1f} {row['max']:>7.1f}"
                    )
        setup_s, info = {}, None
        if args.methods:
            from mne_rt.tools import simulate_nf_session

            print(f"\nCompute time per window, each method alone, {args.winsize:g} s windows:")
            raw, _ = simulate_nf_session(duration=args.method_duration + 20.0)
            info = raw.info
            times, setup = time_methods(
                [(m, m, {}) for m in args.methods],
                args.method_duration,
                args.winsize,
                Path(tmp),
                raw=raw,
            )
            methods.update(times)
            setup_s.update(setup)
        if args.corrections:
            from mne_rt.tools import simulate_nf_session

            print(f"\nArtifact correction per window, each alone, {args.winsize:g} s windows:")
            # Causal multiband GEDAI shows nothing for its filters' delay (17 s).
            raw, _ = simulate_nf_session(duration=args.method_duration + 40.0)
            info = raw.info
            wanted = [c for c in CORRECTIONS if c[0] in args.corrections]
            times = time_corrections(
                wanted, args.method_duration + 20.0, args.winsize, Path(tmp), raw=raw
            )
            methods.update(times)
            setup_s.update(dict.fromkeys(times, 0.0))
        if args.source:
            from mne_rt.tools import simulate_raw

            print("\nSource space, fsaverage:")
            raw = simulate_raw(
                brain_label="lateraloccipital-lh",
                n_repetition=max(1, int(np.ceil((args.method_duration + 20.0) / 20.0))),
                start=10.0,
                add_eog_artifacts=False,
                fname_save=str(Path(tmp) / "source-raw.fif"),
                frequency=10.0,
                amplitude=40.0,
                duration=10.0,
                gap_duration=10.0,
                verbose=False,
            )
            info = raw.info
            times, setup = time_methods(
                SOURCE_METHODS,
                args.method_duration,
                args.winsize,
                Path(tmp),
                raw=raw,
                montage="biosemi64",
            )
            methods.update(times)
            setup_s.update(setup)
    results = {
        "machine": f"{platform.platform()}, {platform.processor() or platform.machine()}",
        "loop": loop,
        "viewers": viewers,
        "methods": {
            m: {"values_ms": [round(1e3 * float(v), 4) for v in t], "setup_s": round(setup_s[m], 2)}
            for m, t in methods.items()
        },
        "methods_setup": (
            f"{info['nchan']} channels at {info['sfreq']:g} Hz" if methods and info else ""
        ),
    }
    if args.json:
        args.json.write_text(json.dumps(results, indent=1))
    if args.plot:
        plot(results, args.plot)


if __name__ == "__main__":
    main()
