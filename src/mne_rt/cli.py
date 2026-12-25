"""Command-line interface for MNE-RT.

Usage
-----
::

    mne-rt --help
    mne-rt --version
    mne-rt info
    mne-rt demo        [options]
    mne-rt demo-erp    [options]
    mne-rt demo-decode [options]
    mne-rt baseline    [options]
    mne-rt run         [options]

Install note
------------
After ``pip install -e .`` the entry-point in ``pyproject.toml`` exposes
the ``mne-rt`` shell command::

    [project.scripts]
    mne-rt = "mne_rt.cli:main"
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import textwrap
from pathlib import Path


class _ConsoleHandler(logging.Handler):
    """Status lines to the current stdout, warnings and errors to stderr, looked
    up when written so that redirected streams (and pytest's capture) get them."""

    def emit(self, record: logging.LogRecord) -> None:
        stream = sys.stderr if record.levelno >= logging.WARNING else sys.stdout
        stream.write(self.format(record) + "\n")
        stream.flush()


# The command's own status lines: shown by default, unlike the library's INFO
# messages, and silenced with --verbose ERROR.
_say = logging.getLogger("mne_rt.cli")
_say.propagate = False
if not _say.handlers:
    _say.addHandler(_ConsoleHandler())
_say.setLevel(logging.INFO)


def _viewers(**shown: bool) -> list[str]:
    """record_main's ``viewers`` from the command's show/hide flags."""
    return [name for name, on in shown.items() if on]


# Top-level parser


def _show_epoch_windows(*windows) -> None:
    """Show the epoch viewers that are open, tiled over the screen, EpochPlot first."""
    windows = [w for w in windows if w is not None]
    for w in windows:
        w.show()  # first: a window's frame size is known once it is shown
    from mne_rt.viz._layout import tile_windows

    tile_windows(windows)  # not headless or on Wayland, where it cannot place them


def _epoch_feeder(rt, epoch_w, erp_windows, n_pre: int):
    """What feeds the epoch viewers from ``rt``: ``feed(n_accepted, data, code)``,
    for its ``on_trial``. Made in the GUI thread.

    EpochPlot gets each epoch, numbered as ``rt`` numbers it, and the ERP
    viewers every epoch, with those marked bad left out of their averages.
    A mark made in EpochPlot goes to ``rt``. The ERP viewers are redrawn by
    one timer in the GUI thread, within a tenth of a second of a new trial
    or a mark: redrawn from both the acquisition thread and the GUI thread,
    the older of two redraws could land last and bring a bad epoch back.
    """
    import numpy as np
    from qtpy.QtCore import QTimer

    erp_windows = [w for w in erp_windows if w is not None]
    dirty = [False]

    def refresh() -> None:
        if not dirty[0] or rt.n_accepted_ == 0:
            return
        dirty[0] = False
        # Every epoch, and which to keep: TopoPlot's Reset hides epochs by
        # their position among all of them.
        data, conds = rt.get_trials(include_bad=True)
        keep = np.ones(len(conds), dtype=bool)
        keep[[i for i in rt.bad_epochs if i < len(conds)]] = False
        for w in erp_windows:
            w.update(data, conds, keep=keep)

    owner = epoch_w if epoch_w is not None else (erp_windows[0] if erp_windows else None)
    # EvokedBrainPlot is no widget: its window is its plotter's.
    owner = getattr(getattr(owner, "plotter", None), "app_window", owner)
    if owner is not None and erp_windows:
        timer = QTimer(owner)  # stops with the window
        timer.setInterval(100)
        timer.timeout.connect(refresh)
        timer.start()

    if epoch_w is not None:

        def _on_bad(ids) -> None:
            # Only this run's epochs: a mark beyond them is not one of its.
            n = rt.n_accepted_
            rt.set_bad_epochs([i for i in ids if i < n])
            dirty[0] = True

        epoch_w.bad_epochs_changed.connect(_on_bad)

    def feed(n_accepted: int, data, event_code: int) -> None:
        if epoch_w is not None:
            if n_accepted == 1:  # a new run: the marks were the last one's
                epoch_w.reset_bad_epochs()
            # Split at t=0, so the trigger marker lands where the event was;
            # `data` is the one epoch, (n_ch, n_times).
            epoch_w.push(data[:, :n_pre])
            epoch_w.push_trigger(code=event_code, epoch_id=n_accepted - 1)
            epoch_w.push(data[:, n_pre:])
        dirty[0] = True

    feed.refresh = refresh  # for the tests: what the timer runs
    return feed


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mne-rt",
        description=textwrap.dedent("""\
            MNE-RT
            -------------------------------------
            Real-time M/EEG signal processing and analysis.
        """),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Use 'mne-rt <command> --help' for per-command options.",
    )
    parser.add_argument(
        "--version",
        action="store_true",
        help="Print the installed MNE-RT version and exit.",
    )
    parser.add_argument(
        "--verbose",
        "-v",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="WARNING",
        help="Logging verbosity level (default: WARNING).",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    _add_info_parser(subparsers)
    _add_demo_parser(subparsers)
    _add_demo_erp_parser(subparsers)
    _add_demo_decode_parser(subparsers)
    _add_baseline_parser(subparsers)
    _add_run_parser(subparsers)
    _add_replay_parser(subparsers)

    return parser


# Sub-command parsers


def _add_info_parser(sub):
    p = sub.add_parser(
        "info",
        help="Display system and dependency information.",
        description="Print MNE-RT version, Python version, and key dependency versions.",
    )
    return p


def _add_demo_parser(sub):
    p = sub.add_parser(
        "demo",
        help="Launch a demo real-time session from simulated EEG data.",
        description=textwrap.dedent("""\
            Run a full demo real-time session using simulated EEG.
            No amplifier or recording file is required.
        """),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--duration",
        type=float,
        default=120.0,
        help="Session duration in seconds (default: 120).",
    )
    p.add_argument(
        "--modality",
        nargs="+",
        default=["sensor_power", "band_ratio", "entropy", "hjorth"],
        metavar="MODALITY",
        help=(
            "Feature modality(ies) to demonstrate.  "
            "Available: sensor_power, band_ratio, entropy, hjorth, "
            "sensor_connectivity, erd_ers, laterality, spectral_centroid, "
            "cfc_sensor, scp, peak_alpha_freq, connectivity_ratio.  "
            "(default: sensor_power band_ratio entropy hjorth)"
        ),
    )
    p.add_argument(
        "--winsize",
        type=float,
        default=1.0,
        help="Analysis window length in seconds (default: 1.0).",
    )
    p.add_argument(
        "--no-nf",
        action="store_true",
        help="Disable the scrolling real-time NF signal plot (NFPlot).",
    )
    p.add_argument(
        "--no-raw",
        action="store_true",
        help="Disable the scrolling raw M/EEG viewer (RawPlot).",
    )
    p.add_argument(
        "--no-topomap",
        action="store_true",
        help="Disable the real-time scalp topomap display (TopomapPlot).",
    )
    p.add_argument(
        "--no-brain",
        action="store_true",
        help="Disable the 3-D brain activation display even if FreeSurfer is found.",
    )
    p.add_argument(
        "--subjects-fs-dir",
        metavar="DIR",
        help=(
            "FreeSurfer subjects directory; its fsaverage is drawn.  "
            "Auto-detected from FREESURFER_HOME/subjects if not given."
        ),
    )
    p.add_argument(
        "--surf",
        choices=["inflated", "pial", "white", "sphere", "flat"],
        default="inflated",
        help="Cortical surface geometry for brain display (default: inflated).",
    )
    p.add_argument(
        "--smoothing",
        type=float,
        default=0.25,
        metavar="ALPHA",
        help=(
            "EMA smoothing factor for feature values (default: 0.25). "
            "1.0 = no smoothing; 0.1 = heavy smoothing."
        ),
    )
    p.add_argument(
        "--no-save",
        action="store_true",
        help="Skip saving session data and report at the end of the demo.",
    )
    p.add_argument(
        "--protocol",
        choices=["threshold", "zscore"],
        default=None,
        metavar="TYPE",
        help=(
            "Reward protocol applied to the first modality, drawn as a "
            "dashed horizontal line on NFPlot.  'threshold' -> "
            "ThresholdProtocol, a fixed level (see --threshold).  "
            "'zscore' -> ZScoreProtocol, an adaptive boundary that tracks "
            "a rolling mean/std (see --zscore-threshold/--zscore-warmup). "
            "Usually inferred automatically from whichever of --threshold "
            "or --zscore-*  you pass; only needed to disambiguate if both "
            "are given together. Omit all three to run without a protocol "
            "(no line shown)."
        ),
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=argparse.SUPPRESS,
        metavar="VALUE",
        help=("Fixed reward level; passing this alone enables ThresholdProtocol (default: 0.0)."),
    )
    p.add_argument(
        "--threshold-direction",
        choices=["up", "down"],
        default="up",
        help=(
            "Reward direction, shared by both protocol types: 'up' rewards "
            "values above the boundary, 'down' rewards values below it "
            "(default: up)."
        ),
    )
    p.add_argument(
        "--zscore-threshold",
        type=float,
        default=argparse.SUPPRESS,
        metavar="Z",
        help=(
            "Minimum |z-score| required to reward; passing this or "
            "--zscore-warmup alone enables ZScoreProtocol (default: 0.5)."
        ),
    )
    p.add_argument(
        "--zscore-warmup",
        type=int,
        default=argparse.SUPPRESS,
        metavar="N",
        help=(
            "Windows used only to seed the rolling mean/std baseline before "
            "any reward can be issued; passing this or --zscore-threshold "
            "alone enables ZScoreProtocol (default: 20)."
        ),
    )
    p.add_argument(
        "--zscore-min-std",
        type=float,
        default=argparse.SUPPRESS,
        metavar="STD",
        help=(
            "Absolute floor on the running standard deviation, in the raw "
            "units of the feature. Not needed by default: z-scoring adapts to "
            "the feature's own scale, and a signal with no spread yields a "
            "z-score of 0. Set this only if you want an absolute floor and "
            "know your feature's magnitude -- a floor above the real spread "
            "replaces it and the threshold line ends up wildly off-scale."
        ),
    )
    return p


def _add_demo_erp_parser(sub):
    p = sub.add_parser(
        "demo-erp",
        help="Launch an ERP demo: RTEpochs + epoch visualisation plots.",
        description=textwrap.dedent("""\
            Run a demo that streams MNE sample-dataset EEG through a mock LSL
            player, collects auditory epochs via RTEpochs, and drives five
            epoch visualisation plots (EpochPlot, TopoPlot, ButterflyPlot,
            CompareEvoked, TFRPlot).  Downloads MNE sample data on first run
            (~1.5 GB).
        """),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--n-trials",
        type=int,
        default=70,
        metavar="N",
        help="Number of EEG trials to collect (default: 70).",
    )
    p.add_argument(
        "--no-epoch-plot",
        action="store_true",
        help="Disable the EpochPlot scrolling raw viewer with trigger overlays.",
    )
    p.add_argument(
        "--no-topo",
        action="store_true",
        help="Disable the scalp-layout TopoPlot (ERP display).",
    )
    p.add_argument(
        "--no-butterfly",
        action="store_true",
        help="Disable the ButterflyPlot (all-channel overlay).",
    )
    p.add_argument(
        "--no-compare",
        action="store_true",
        help="Disable CompareEvoked (per-channel comparison with peak markers).",
    )
    p.add_argument(
        "--no-tfr",
        action="store_true",
        help="Disable the TFRPlot (Morlet wavelet time-frequency heatmaps).",
    )
    p.add_argument(
        "--brain",
        action="store_true",
        help=(
            "Also open EvokedBrainPlot: each condition's evoked response on the "
            "cortex, through the sample subject's EEG inverse operator "
            "(needs the viz extra)."
        ),
    )
    return p


def _add_demo_decode_parser(sub):
    p = sub.add_parser(
        "demo-decode",
        help="Launch a real-time motor-imagery decoding demo (CSP + RTDecode).",
        description=textwrap.dedent("""\
            Load PhysioNet EEG Motor Movement/Imagery data, fit an RTDecode
            (CSP + logistic regression) classifier on left- vs. right-hand
            imagery epochs, then stream held-out epochs through
            connect_to_array and classify them window-by-window in real
            time as the "decode" NF modality.  Downloads ~15 MB of PhysioNet
            data on first run.
        """),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--subject",
        type=int,
        default=1,
        metavar="N",
        help="PhysioNet EEGBCI subject number (default: 1).",
    )
    p.add_argument(
        "--n-test-epochs",
        type=int,
        default=10,
        metavar="N",
        help="Held-out epochs per class streamed live for the real-time demo (default: 10).",
    )
    p.add_argument(
        "--winsize",
        type=float,
        default=2.0,
        help="Decode window length in seconds; must match the CSP fit window (default: 2.0).",
    )
    p.add_argument(
        "--n-components",
        type=int,
        default=4,
        metavar="N",
        help="Number of CSP spatial filters (default: 4).",
    )
    p.add_argument(
        "--no-nf",
        action="store_true",
        help="Disable the scrolling real-time NF signal plot (NFPlot).",
    )
    p.add_argument(
        "--no-save",
        action="store_true",
        help="Skip saving session data at the end of the demo.",
    )
    return p


def _add_baseline_parser(sub):
    p = sub.add_parser(
        "baseline",
        help="Record a resting-state baseline session.",
        description=textwrap.dedent("""\
            Connect to a live LSL stream (or simulate one) and record a
            baseline segment.  The inverse operator is computed and saved.
        """),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_common_session_args(p)
    p.add_argument(
        "--duration",
        type=float,
        default=120.0,
        help="Baseline duration in seconds (default: 120).",
    )
    p.add_argument(
        "--mock",
        action="store_true",
        help="Use simulated data instead of a live LSL stream.",
    )
    p.add_argument(
        "--fname",
        metavar="FILE",
        help="Any MNE-readable file to simulate (.fif, .vhdr, .edf, .bdf, .set, ...) - requires --mock.",
    )
    return p


def _add_replay_parser(sub):
    p = sub.add_parser(
        "replay",
        help="Replay a saved session.",
        description=textwrap.dedent("""\
            Scrub or play through a session saved by 'mne-rt run': its features,
            rewards, markers and operator events, and its raw signal when saved
            (--save raw). Given several, or a subject's folder, compare them: the
            runs stacked on one time axis (or overlaid), each with its block
            averages, and the reward rate and regulation effect (task minus
            rest) over the runs.
        """),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "session",
        nargs="+",
        help="The session's beh/<stem>_beh.json; several, or a subject's folder, to compare runs.",
    )
    p.add_argument(
        "--raw",
        default=None,
        help="The raw file the session saved, if moved from eeg/<stem>_eeg.fif.",
    )
    p.add_argument(
        "--baseline",
        default=None,
        help="The session's baseline, for 'Analyse window', if moved from "
        "eeg/sub-<id>_ses-<id>_task-baseline_eeg.fif.",
    )
    p.add_argument(
        "--speed",
        type=float,
        default=1.0,
        choices=[0.5, 1.0, 2.0, 4.0, 8.0],
        help="Playback speed (default: 1), and the clip's with --export.",
    )
    p.add_argument(
        "--export",
        default=None,
        metavar="CLIP",
        help="Write the replay to this .mp4 or .gif instead of opening it, then exit.",
    )
    p.add_argument(
        "--start", type=float, default=None, help="With --export: from this second (default: 0)."
    )
    p.add_argument(
        "--stop", type=float, default=None, help="With --export: to this second (default: the end)."
    )
    p.add_argument(
        "--fps", type=int, default=None, help="With --export: frames per second (30, a GIF 10)."
    )
    p.add_argument(
        "--width", type=int, default=None, help="With --export: the clip's width in pixels."
    )
    p.add_argument(
        "--task",
        default=None,
        help="With several runs: the condition regulated in (default: guessed).",
    )
    p.add_argument(
        "--rest",
        default=None,
        help="With several runs: the condition compared with (default: 'rest').",
    )
    p.add_argument(
        "--transfer",
        nargs="+",
        default=None,
        metavar="RUN",
        help="With several runs: the transfer runs (no feedback), by label (run 3) or file.",
    )
    p.add_argument(
        "--reference",
        choices=["recorded", "baseline"],
        default="recorded",
        help="With several runs: values as recorded, or as the change from each run's baseline.",
    )
    p.add_argument(
        "--layout",
        choices=["stacked", "overlay"],
        default="stacked",
        help="With several runs: a row per run, or every run on one plot.",
    )
    p.add_argument(
        "--align",
        default=None,
        metavar="CONDITION",
        help="With several runs: count each run's time from its first block of this condition.",
    )
    p.add_argument(
        "--bids-task",
        default=None,
        metavar="TASK",
        help="With a subject's folder: the BIDS task whose runs to compare.",
    )
    return p


def _add_run_parser(sub):
    p = sub.add_parser(
        "run",
        help="Run a real-time M/EEG main session.",
        description=textwrap.dedent("""\
            Connect to an LSL stream, extract real-time features,
            and drive all configured visualisation windows.
        """),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    _add_common_session_args(p)
    p.add_argument(
        "--duration",
        type=float,
        required=True,
        help="Session duration in seconds.",
    )
    p.add_argument(
        "--modality",
        nargs="+",
        default=["sensor_power"],
        metavar="MODALITY",
        help="Feature modality(ies) to extract (default: sensor_power).",
    )
    p.add_argument(
        "--winsize",
        type=float,
        default=1.0,
        help="Analysis window length in seconds (default: 1.0).",
    )
    p.add_argument(
        "--mock",
        action="store_true",
        help="Use simulated data instead of a live LSL stream.",
    )
    p.add_argument(
        "--fname",
        metavar="FILE",
        help="Any MNE-readable file to simulate (.fif, .vhdr, .edf, .bdf, .set, ...) - requires --mock.",
    )
    p.add_argument(
        "--artifact-correction",
        choices=["lms", "orica", "gedai", "asr", "maxwell", "cwl"],
        default=None,
        help=(
            "Real-time artifact correction method (default: none). "
            "lms/orica/gedai/asr/cwl: EEG/MEG. maxwell: MEG only (SSS/tSSS)."
        ),
    )
    p.add_argument(
        "--cwl-reference-picks",
        type=lambda s: [
            int(p.strip()) if p.strip().isdigit() else p.strip() for p in s.split(",") if p.strip()
        ],
        help="Comma-separated CWL/reference channel names or indices (required by --artifact-correction cwl).",
    )
    p.add_argument(
        "--cwl-delay", type=float, default=0.0, help="CWL reference delay in seconds (default: 0)."
    )
    p.add_argument(
        "--cwl-window",
        type=float,
        default=4.0,
        help="CWL fitting window duration in seconds (default: 4).",
    )
    p.add_argument(
        "--cwl-overlap",
        type=float,
        default=0.5,
        help="CWL fitting window overlap in [0, 1) (default: 0.5).",
    )
    p.add_argument("--cwl-ridge", type=float, default=1e-6, help="CWL ridge term (default: 1e-6).")
    p.add_argument(
        "--no-nf",
        action="store_true",
        help="Disable the scrolling real-time NF signal plot (NFPlot).",
    )
    p.add_argument(
        "--protocol",
        choices=["threshold", "zscore"],
        default=None,
        metavar="TYPE",
        help=(
            "Reward protocol applied to the first modality, drawn as a "
            "dashed horizontal line on NFPlot.  'threshold' -> "
            "ThresholdProtocol, a fixed level (see --threshold).  "
            "'zscore' -> ZScoreProtocol, an adaptive boundary that tracks "
            "a rolling mean/std (see --zscore-threshold/--zscore-warmup). "
            "Usually inferred automatically from whichever of --threshold "
            "or --zscore-*  you pass; only needed to disambiguate if both "
            "are given together. Omit all three to run without a protocol "
            "(no line shown)."
        ),
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=argparse.SUPPRESS,
        metavar="VALUE",
        help=("Fixed reward level; passing this alone enables ThresholdProtocol (default: 0.0)."),
    )
    p.add_argument(
        "--threshold-direction",
        choices=["up", "down"],
        default="up",
        help=(
            "Reward direction, shared by both protocol types: 'up' rewards "
            "values above the boundary, 'down' rewards values below it "
            "(default: up)."
        ),
    )
    p.add_argument(
        "--zscore-threshold",
        type=float,
        default=argparse.SUPPRESS,
        metavar="Z",
        help=(
            "Minimum |z-score| required to reward; passing this or "
            "--zscore-warmup alone enables ZScoreProtocol (default: 0.5)."
        ),
    )
    p.add_argument(
        "--zscore-warmup",
        type=int,
        default=argparse.SUPPRESS,
        metavar="N",
        help=(
            "Windows used only to seed the rolling mean/std baseline before "
            "any reward can be issued; passing this or --zscore-threshold "
            "alone enables ZScoreProtocol (default: 20)."
        ),
    )
    p.add_argument(
        "--zscore-min-std",
        type=float,
        default=argparse.SUPPRESS,
        metavar="STD",
        help=(
            "Absolute floor on the running standard deviation, in the raw "
            "units of the feature. Not needed by default: z-scoring adapts to "
            "the feature's own scale, and a signal with no spread yields a "
            "z-score of 0. Set this only if you want an absolute floor and "
            "know your feature's magnitude -- a floor above the real spread "
            "replaces it and the threshold line ends up wildly off-scale."
        ),
    )
    p.add_argument(
        "--no-raw",
        action="store_true",
        help="Disable the scrolling raw M/EEG viewer (RawPlot).",
    )
    p.add_argument(
        "--topomap",
        action="store_true",
        help="Show the real-time scalp topomap display (TopomapPlot).",
    )
    p.add_argument(
        "--psd",
        action="store_true",
        help="Show the live power spectrum (PSDPlot), over the baseline's.",
    )
    p.add_argument(
        "--spectrogram",
        action="store_true",
        help="Show the live spectrogram (SpectrogramPlot): power over time and frequency.",
    )
    p.add_argument(
        "--operator",
        action="store_true",
        help="Open the operator panel: session state, signal quality, and controls to "
        "pause the feedback, mark events, add notes and end the session.",
    )
    p.add_argument(
        "--brain",
        action="store_true",
        help="Show the 3-D brain activation display.",
    )
    p.add_argument(
        "--connectivity",
        action="store_true",
        help="Show the connectivity viewer: the pairs a connectivity modality computes, "
        "live (ConnectivityPlot).",
    )
    # ERP / epoch plot flags
    p.add_argument(
        "--topo",
        action="store_true",
        help="Enable the scalp-layout TopoPlot ERP display (requires --stim-ch).",
    )
    p.add_argument(
        "--epoch-plot",
        action="store_true",
        help="Enable the EpochPlot scrolling raw viewer with trigger overlays (requires --stim-ch).",
    )
    p.add_argument(
        "--butterfly",
        action="store_true",
        help="Enable the ButterflyPlot overlay (requires --stim-ch).",
    )
    p.add_argument(
        "--compare-evoked",
        action="store_true",
        help="Enable CompareEvoked per-channel plot (requires --stim-ch).",
    )
    p.add_argument(
        "--tfr",
        action="store_true",
        help="Enable the TFRPlot Morlet wavelet heatmap (requires --stim-ch).",
    )
    p.add_argument(
        "--stim-ch",
        metavar="CHANNEL",
        help="Stimulus/trigger channel name for epoch extraction (e.g. STI 014).",
    )
    p.add_argument(
        "--tmin",
        type=float,
        default=-0.1,
        metavar="SEC",
        help="Epoch start relative to stimulus in seconds (default: -0.1).",
    )
    p.add_argument(
        "--tmax",
        type=float,
        default=0.5,
        metavar="SEC",
        help="Epoch end relative to stimulus in seconds (default: 0.5).",
    )
    p.add_argument(
        "--event-id",
        nargs="+",
        metavar="NAME=CODE",
        help=(
            "Event definitions as NAME=CODE pairs, e.g. "
            "--event-id left=1 right=2 (default: stimulus=1)."
        ),
    )
    p.add_argument(
        "--surf",
        choices=["inflated", "pial", "white", "sphere", "flat"],
        default="inflated",
        help="Brain surface geometry (default: inflated).",
    )
    p.add_argument(
        "--osc-host",
        metavar="HOST",
        default=None,
        help="Enable OSC output and send to this host (e.g. 127.0.0.1).",
    )
    p.add_argument(
        "--osc-port",
        type=int,
        default=9000,
        metavar="PORT",
        help="OSC destination port (default: 9000).",
    )
    p.add_argument(
        "--osc-prefix",
        metavar="PREFIX",
        default="/mne_rt",
        help="OSC address prefix (default: /mne_rt).",
    )
    p.add_argument(
        "--lsl-output",
        action="store_true",
        help=(
            "Broadcast feature values as an LSL stream outlet named 'MNE_RT'.  "
            "Any LSL-aware application (PsychoPy, Psychtoolbox, OpenViBE, ...) "
            "can subscribe to this stream.  Faster and more reliable than OSC "
            "for same-machine integration."
        ),
    )
    p.add_argument(
        "--lsl-stream-name",
        metavar="NAME",
        default="MNE_RT",
        help="LSL outlet stream name (default: MNE_RT).  Only used with --lsl-output.",
    )
    p.add_argument(
        "--monitor",
        type=int,
        default=None,
        metavar="PORT",
        help="Serve the session's state read-only at http://HOST:PORT/state, for an "
        "operator outside the room.",
    )
    p.add_argument(
        "--monitor-host",
        default="127.0.0.1",
        metavar="HOST",
        help="With --monitor: the address to listen on (default 127.0.0.1, this machine "
        "only; 0.0.0.0 for every network it is on).",
    )
    p.add_argument(
        "--monitor-token",
        default=None,
        metavar="TOKEN",
        help="With --monitor: a token each request must carry (?token=TOKEN).",
    )
    p.add_argument(
        "--smoothing",
        type=float,
        default=0.25,
        metavar="ALPHA",
        help=(
            "EMA smoothing factor for feature values (default: 0.25). "
            "1.0 = no smoothing; 0.1 = heavy smoothing."
        ),
    )
    markers = p.add_mutually_exclusive_group()
    markers.add_argument(
        "--marker-stream",
        metavar="NAME",
        help="LSL stream carrying the paradigm's numeric markers, which label the windows.",
    )
    markers.add_argument(
        "--mock-markers",
        action="store_true",
        help="Use the replayed recording's annotations as the markers (requires --mock).",
    )
    p.add_argument(
        "--marker-id",
        nargs="+",
        metavar="NAME=CODE",
        help="Conditions of the marker stream as NAME=CODE pairs, e.g. --marker-id left=1 right=2.",
    )
    p.add_argument(
        "--gate",
        nargs="+",
        metavar="CONDITION",
        help="Give feedback only during these conditions (needs markers).",
    )
    p.add_argument(
        "--calibrate",
        type=float,
        metavar="SEC",
        help=(
            "Record SEC seconds of cued calibration, fit a decoder on it and check it "
            "before the session (for --modality decode; needs markers)."
        ),
    )
    p.add_argument(
        "--no-check",
        action="store_true",
        help="With --calibrate, start the session without the decoder check window.",
    )
    return p


def _pairs(values, option: str) -> dict:
    """``["left=1", "right=2"]`` as ``{"left": 1, "right": 2}``."""
    out = {}
    for pair in values or []:
        name, sep, code = pair.partition("=")
        if not sep or not name.strip() or not code.strip().lstrip("-").isdigit():
            raise ValueError(f"{option} takes NAME=CODE pairs, got {pair!r}.")
        out[name.strip()] = int(code)
    return out


def _calibrate(nf, args):
    """Calibrate and check the decoder.

    True to start the session, False when the operator cancels, None when the
    calibration gave nothing to fit (logged).
    """
    while True:
        try:
            nf.record_calibration(args.calibrate, winsize=args.winsize, verbose=args.verbose)
            nf.fit_decoder(verbose=args.verbose)
        except (RuntimeError, ValueError) as exc:
            _say.error(f"ERROR: calibration failed: {exc}")
            return None
        if args.no_check:
            return True
        from mne_rt.viz import check_decoder

        choice = check_decoder(nf)
        if choice != "again":
            return choice == "feedback"


def _add_common_session_args(p: argparse.ArgumentParser) -> None:
    """Add subject/session args shared by baseline and run sub-commands."""
    p.add_argument(
        "--subject",
        required=True,
        metavar="ID",
        help="Subject identifier (BIDS subject label, e.g. 'sub01').",
    )
    p.add_argument(
        "--session",
        default="01",
        metavar="LABEL",
        help="BIDS session label (e.g. '01', 'pre', 'week1'; default: '01').",
    )
    p.add_argument(
        "--subjects-dir",
        required=True,
        metavar="DIR",
        help="Root directory containing one folder per subject.",
    )
    p.add_argument(
        "--montage",
        default=None,
        metavar="NAME",
        help=(
            "EEG montage name or .bvct file path (default: colin27_1020 with "
            "--device dsi, otherwise easycap-M1)."
        ),
    )
    p.add_argument(
        "--stream-name",
        metavar="NAME",
        help="Name of the live LSL stream to connect to (e.g. 'DSI').  Ignored with --mock.",
    )
    p.add_argument(
        "--device",
        choices=["dsi"],
        help=(
            "Acquisition-system conventions to apply: 'dsi' for Wearable Sensing "
            "DSI headsets streamed with dsi2lsl (plain channel names, scalp EEG only)."
        ),
    )
    p.add_argument(
        "--data-type",
        choices=["eeg", "meg"],
        default="eeg",
        help="Recording modality (default: eeg).",
    )
    p.add_argument(
        "--subjects-fs-dir",
        metavar="DIR",
        help="FreeSurfer subjects directory (required for source modalities).",
    )


def _resolve_montage(args) -> str:
    """``--montage``, or the default for ``--device``."""
    if args.montage is not None:
        return args.montage
    # The DSI-24 uses the old T3/T4/T5/T6 labels, which easycap-M1 lacks.
    # colin27_1020 has them. Before MNE 1.13 it was called standard_1020;
    # RTStream translates the name to the one this MNE has.
    return "colin27_1020" if args.device == "dsi" else "easycap-M1"


def _stream_kwargs(args) -> dict:
    """``connect_to_lsl`` arguments selecting a live stream and its device."""
    kwargs = {"stream_name": None if args.mock else args.stream_name}
    if args.device is not None:
        kwargs["device"] = args.device
        # dsi2lsl declares trigger/aux inputs as EEG; `device` retypes them.
        kwargs["pick_types"] = "eeg"
    return kwargs


# Command handlers


def _build_protocol_from_args(args):
    """Build the reward protocol requested via ``--protocol`` (or ``None``).

    Shared by ``demo`` and ``run``, which expose identical
    ``--protocol``/``--threshold*``/``--zscore*`` flags. ``--threshold`` and
    ``--zscore-*`` default to :data:`argparse.SUPPRESS`, so their presence on
    ``args`` means the user explicitly passed them -- this lets a bare
    ``--threshold`` (without ``--protocol threshold``) still enable
    :class:`~mne_rt.protocols.ThresholdProtocol`.
    """
    proto_type = getattr(args, "protocol", None)
    has_threshold = hasattr(args, "threshold")
    has_zscore = (
        hasattr(args, "zscore_threshold")
        or hasattr(args, "zscore_warmup")
        or hasattr(args, "zscore_min_std")
    )

    if proto_type is None:
        if has_threshold and has_zscore:
            raise SystemExit(
                "Both --threshold and --zscore-* flags were given without "
                "--protocol; pass --protocol threshold or --protocol zscore "
                "to disambiguate."
            )
        if has_threshold:
            proto_type = "threshold"
        elif has_zscore:
            proto_type = "zscore"
        else:
            return None

    direction = getattr(args, "threshold_direction", "up")

    if proto_type == "threshold":
        from mne_rt.protocols import ThresholdProtocol

        threshold = getattr(args, "threshold", 0.0)
        protocol = ThresholdProtocol(threshold=threshold, direction=direction)
        _say.info(
            f"Protocol -> ThresholdProtocol(threshold={threshold}, "
            f"direction={protocol.direction!r})"
        )
        return protocol

    from mne_rt.protocols import ZScoreProtocol

    zscore_threshold = getattr(args, "zscore_threshold", 0.5)
    zscore_warmup = getattr(args, "zscore_warmup", 20)
    zscore_min_std = getattr(args, "zscore_min_std", None)
    protocol = ZScoreProtocol(
        direction=direction,
        warmup_windows=zscore_warmup,
        zscore_threshold=zscore_threshold,
        min_std=zscore_min_std,
    )
    _say.info(
        f"Protocol -> ZScoreProtocol(zscore_threshold={zscore_threshold}, "
        f"warmup_windows={zscore_warmup}, min_std={zscore_min_std}, "
        f"direction={protocol.direction!r})"
    )
    return protocol


def _cmd_info(args) -> None:
    """Print version and dependency information."""
    import platform

    lines = [
        "MNE-RT - Real-Time M/EEG Analysis",
        "-" * 40,
    ]
    try:
        from mne_rt import __version__

        lines.append(f"  mne-rt version : {__version__}")
    except Exception:
        lines.append("  mne-rt version : unknown")

    lines.append(f"  Python         : {platform.python_version()}")

    for pkg in [
        "mne",
        "numpy",
        "scipy",
        "pyvista",
        "qtpy",
        "pyqtgraph",
        "mne_lsl",
        "mne_connectivity",
        "mne_features",
    ]:
        try:
            from importlib.metadata import version

            lines.append(f"  {pkg:<22}: {version(pkg)}")
        except Exception:
            lines.append(f"  {pkg:<22}: not installed")

    print("\n".join(lines))


def _cmd_demo(args) -> None:
    """Run a demo real-time session from simulated EEG."""
    from mne_rt import RTStream, set_log_level

    set_log_level(args.verbose)

    _say.info("MNE-RT Demo - simulating EEG ...")
    import tempfile
    from pathlib import Path

    tmp = Path(tempfile.mkdtemp(prefix="mne_rt_demo_"))
    subjects_dir = str(tmp)

    # Use the bundled pericalcarine simulation (loops automatically via n_repeat=inf)
    _pkg_root = Path(__file__).parent.parent.parent  # repo root
    fname_sim = _pkg_root / "data" / "simulated" / "pericalcarine-lh_10Hz_1-raw.fif"
    if not fname_sim.is_file():
        # A pip install ships no recordings: simulate one (sensor space, no download).
        from mne_rt.tools import simulate_nf_session

        raw = simulate_nf_session(duration=300.0, rng_seed=0, verbose=False)[0]
        fname_sim = tmp / "demo-raw.fif"
        raw.save(fname_sim, verbose=False)
        _say.info("No bundled recording here; using a simulated one.")

    # Resolve FreeSurfer subjects directory: explicit arg -> env vars -> known paths
    subjects_fs_dir = getattr(args, "subjects_fs_dir", None)
    if subjects_fs_dir is None:
        _candidates = []
        if os.environ.get("FREESURFER_HOME"):
            _candidates.append(Path(os.environ["FREESURFER_HOME"]) / "subjects")
        if os.environ.get("SUBJECTS_DIR"):
            _candidates.append(Path(os.environ["SUBJECTS_DIR"]))
        _candidates += [
            Path("/Applications/freesurfer/dev/subjects"),
            Path("/usr/local/freesurfer/subjects"),
        ]

        # Versioned installs, e.g. /Applications/freesurfer/8.2.0, newest first
        # by version (as text, 8.2.0 would come before 8.10.0).
        def _version(subjects: Path) -> tuple:
            return tuple(int(x) if x.isdigit() else -1 for x in subjects.parent.name.split("."))

        for _root in (Path("/Applications/freesurfer"), Path("/usr/local/freesurfer")):
            if _root.is_dir():
                _candidates += sorted(_root.glob("*/subjects"), key=_version, reverse=True)
        for _d in _candidates:
            if (_d / "fsaverage" / "surf").is_dir():  # what BrainPlot draws
                subjects_fs_dir = str(_d)
                break

    show_brain = (subjects_fs_dir is not None) and not getattr(args, "no_brain", True)
    show_topo = not getattr(args, "no_topomap", False)
    do_save = not getattr(args, "no_save", True)
    if show_brain:
        _say.info(f"Brain activation: using {subjects_fs_dir}")
    _check_flat_surf(getattr(args, "surf", "inflated"), subjects_fs_dir, show_brain)

    protocol = _build_protocol_from_args(args)

    nf = RTStream(
        subject_id="demo",
        session="01",
        subjects_dir=subjects_dir,
        montage="easycap-M1",
        data_type="eeg",
        subjects_fs_dir=subjects_fs_dir if show_brain else None,
        verbose=args.verbose,
    )
    nf.connect_to_lsl(mock_lsl=True, fname=str(fname_sim), verbose=args.verbose)

    # Always record a brief baseline so the report and ERD/ERS work
    _say.info("Recording brief baseline (10 s) ...")
    nf.record_baseline(baseline_duration=10, verbose=args.verbose)

    nf.record_main(
        duration=args.duration,
        modality=args.modality,
        winsize=args.winsize,
        signal_smoothing=args.smoothing,
        viewers=_viewers(nf=not args.no_nf, raw=not args.no_raw, topo=show_topo, brain=show_brain),
        viewer_options={"brain": {"surf": getattr(args, "surf", "inflated")}},
        save=("tsv", "raw") if do_save else ("tsv",),
        protocol=protocol,
        verbose=args.verbose,
    )

    if do_save:
        saved = nf.save()
        for kind, path in saved.items():
            _say.info(f"  [{kind}] -> {path}")
        try:
            report_path = nf.create_report()
            _say.info(f"  [report] -> {report_path}")
        except Exception as exc:
            _say.warning(f"  [report] skipped ({exc})")


def _cmd_demo_erp(args) -> None:
    """Run an ERP demo using MNE sample data and the five epoch plot windows."""
    import sys
    import threading
    import time

    os.environ.setdefault("MPLBACKEND", "Agg")

    import mne
    import numpy as np

    _say.info("MNE-RT ERP Demo - downloading/loading MNE sample data ...")
    data_path = mne.datasets.sample.data_path()
    raw_full = mne.io.read_raw_fif(
        str(data_path) + "/MEG/sample/sample_audvis_raw.fif",
        preload=True,
        verbose=False,
    )
    raw_full.filter(1.0, 40.0, verbose=False)
    raw_demo = raw_full.copy().crop(tmax=277.0)

    # Its own file: two demos at once overwrote each other's at a fixed path.
    import tempfile
    from pathlib import Path

    mock_path = str(Path(tempfile.mkdtemp(prefix="mne_rt_demo_erp_")) / "demo_raw.fif")
    raw_demo.save(mock_path, overwrite=True, verbose=False)
    _say.info(f"  Saved {raw_demo.times[-1]:.0f} s demo file -> {mock_path}")

    from mne_rt.viz import require_qt

    require_qt("The demo's windows")
    from qtpy.QtWidgets import QApplication

    app = QApplication.instance() or QApplication(sys.argv)

    stim_ch = "STI 014"
    event_id = {"auditory/left": 1, "auditory/right": 2}
    tmin, tmax = -0.1, 0.4

    show_epoch_plot = not getattr(args, "no_epoch_plot", False)
    show_topo = not args.no_topo
    show_butterfly = not args.no_butterfly
    show_compare = not args.no_compare
    show_tfr = not args.no_tfr
    show_brain = getattr(args, "brain", False)

    if not any([show_epoch_plot, show_topo, show_butterfly, show_compare, show_tfr, show_brain]):
        _say.warning("All plots disabled - nothing to show.  Remove --no-* flags to enable plots.")
        return

    inv = None
    if show_brain:  # before the stream starts
        from mne_rt.viz import brain_plot

        if not (brain_plot._pyvista_available and brain_plot._pyvistaqt_available):
            _say.error("--brain needs PyVista:  pip install 'mne-rt[viz]'")
            return
        _say.info("  Brain view: the sample subject's EEG inverse ...")
        inv = mne.minimum_norm.read_inverse_operator(
            data_path / "MEG" / "sample" / "sample_audvis-eeg-oct-6-eeg-inv.fif", verbose=False
        )

    _say.info("\n-- Connecting RTEpochs ----------------------------------------------")
    from mne_rt import RTEpochs

    rt = RTEpochs(
        event_id=event_id,
        event_channels=stim_ch,
        tmin=tmin,
        tmax=tmax,
        baseline=(None, 0),
        picks="eeg",
        reject={"eeg": 150e-6},
    )
    rt.connect_to_lsl(mock_lsl=True, fname=mock_path, timeout=15.0)

    from mne_rt.viz.butterfly_plot import ButterflyPlot
    from mne_rt.viz.compare_evoked import CompareEvoked
    from mne_rt.viz.epoch_plot import EpochPlot
    from mne_rt.viz.tfr_plot import TFRPlot
    from mne_rt.viz.topo_plot import TopoPlot as ERPTopoPlot

    ch_names = list(rt.epochs_stream_.info["ch_names"])
    sfreq = rt.epochs_stream_.info["sfreq"]

    common_kw = dict(
        ch_names=ch_names,
        sfreq=sfreq,
        tmin=tmin,
        tmax=tmax,
        event_id=event_id,
        info=rt.epochs_stream_.info,
        baseline=(None, 0),
    )

    # EpochPlot: scrolling raw viewer - epoch data is fed chunk-by-chunk
    # so the trigger marker lands at the correct t=0 position.
    # scale_uv=10 because ERP amplitudes are ~1-10 uV (default 100 is too coarse)
    epoch_w = (
        EpochPlot(
            ch_names=ch_names,
            sfreq=sfreq,
            tmin=tmin,
            tmax=tmax,
            event_id=event_id,
            time_window=15.0,
            scale_uv=10.0,
        )
        if show_epoch_plot
        else None
    )

    topo_w = ERPTopoPlot(**common_kw) if show_topo else None
    butt_w = ButterflyPlot(**common_kw) if show_butterfly else None
    comp_w = CompareEvoked(**common_kw) if show_compare else None
    tfr_w = TFRPlot(**common_kw) if show_tfr else None

    _show_epoch_windows(epoch_w, topo_w, butt_w, comp_w, tfr_w)
    brain_w = None
    if inv is not None:
        from mne_rt.viz.evoked_brain_plot import EvokedBrainPlot

        try:  # the inverse for the stream's channels, morphed from the sample subject
            # The sample dataset's subjects hold fsaverage too: drawn from there,
            # nothing more is downloaded.
            brain_w = EvokedBrainPlot(inv, subjects_fs_dir=data_path / "subjects", **common_kw)
        except Exception:
            rt.disconnect()
            raise
    app.processEvents()

    # Number of samples before the trigger within each epoch
    n_pre = int(round(abs(tmin) * sfreq))

    update_times: list[float] = []
    feed = _epoch_feeder(rt, epoch_w, (topo_w, butt_w, comp_w, tfr_w, brain_w), n_pre)

    def on_trial(n_accepted: int, data, event_code: int, condition: str) -> None:
        t0 = time.perf_counter()
        feed(n_accepted, data, event_code)
        dt = (time.perf_counter() - t0) * 1000
        update_times.append(dt)
        # No processEvents() here: this runs on rt.run()'s thread, and the
        # main loop below already processes the GUI's events.
        _say.info(f"  trial {n_accepted:3d} | {condition:<22s} | update {dt:.1f} ms")

    rt.on_trial = on_trial

    _say.info(f"\n-- Collecting {args.n_trials} trials ---------------------------------------")
    done = threading.Event()

    def _collect():
        rt.run(n_trials=args.n_trials)
        done.set()

    threading.Thread(target=_collect, daemon=True).start()

    all_windows = [w for w in (epoch_w, topo_w, butt_w, comp_w, tfr_w) if w is not None]
    if brain_w is not None:
        all_windows.append(brain_w.plotter.app_window)
    sentinel = all_windows[0] if all_windows else None
    while not done.is_set():
        app.processEvents()
        time.sleep(0.02)
        if sentinel is not None and not sentinel.isVisible():
            _say.info("\n  Window closed - stopping early.")
            rt.stop()
            break

    rt.disconnect()
    _say.info(f"\n  Accepted: {rt.n_accepted_} trials")
    if update_times:
        _say.info(
            f"  Latency : mean={np.mean(update_times):.1f} ms  max={np.max(update_times):.1f} ms"
        )

    if any(w.isVisible() for w in all_windows):
        _say.info("\nAll trials collected - close all windows to exit.")
        app.exec()
    else:
        _say.info("\nDone.")


def _cmd_demo_decode(args) -> None:
    """Fit RTDecode (CSP) on PhysioNet motor imagery, then decode live via connect_to_array."""
    import tempfile
    from pathlib import Path

    import mne
    import numpy as np
    from sklearn.model_selection import ShuffleSplit, cross_val_score

    from mne_rt import RTDecode, RTStream

    mne.set_log_level("WARNING")

    _say.info(f"MNE-RT Decoding Demo - loading PhysioNet subject {args.subject} ...")
    runs = [6, 10, 14]
    files = mne.datasets.eegbci.load_data(args.subject, runs, update_path=True, verbose=False)
    raws = [mne.io.read_raw_edf(f, preload=True, verbose=False) for f in files]
    raw = mne.concatenate_raws(raws)
    mne.datasets.eegbci.standardize(raw)
    raw.filter(l_freq=1.0, h_freq=40.0, verbose=False)

    events, event_id = mne.events_from_annotations(raw, verbose=False)
    tmin = 1.0
    tmax = tmin + args.winsize
    epochs = mne.Epochs(
        raw,
        events,
        event_id={"left": event_id["T1"], "right": event_id["T2"]},
        tmin=tmin,
        tmax=tmax,
        baseline=None,
        preload=True,
        verbose=False,
    )
    _say.info(f"Epochs: {len(epochs)}  |  left={len(epochs['left'])}  right={len(epochs['right'])}")

    # Hold out `--n-test-epochs` per class for the live streaming demo below;
    # everything else is used to fit and cross-validate the decoder.
    n_test = args.n_test_epochs
    train_idx, test_idx = [], []
    for label in ("left", "right"):
        idx = np.where(epochs.events[:, 2] == epochs.event_id[label])[0]
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])
    epochs_train = epochs[sorted(train_idx)]
    epochs_test = epochs[sorted(test_idx)]

    X_train = epochs_train.get_data()
    y_train = epochs_train.events[:, 2]
    y_train = np.where(y_train == epochs.event_id["left"], "left", "right")

    decoder = RTDecode(info=epochs.info, spatial_filter="csp", n_components=args.n_components)

    _say.info("Cross-validating CSP + logistic regression ...")
    cv = ShuffleSplit(n_splits=5, test_size=0.2, random_state=0)
    scores = cross_val_score(decoder.pipeline, X_train, y_train, cv=cv, n_jobs=1)
    _say.info(f"  Cross-validated accuracy: {scores.mean():.2f} +/- {scores.std():.2f}")

    decoder.fit(X_train, y_train, verbose=False)

    # Concatenate held-out test epochs, in order, into one continuous array
    # so the true left/right timeline is known exactly for the live demo.
    test_data = epochs_test.get_data()
    test_labels = np.where(epochs_test.events[:, 2] == epochs.event_id["left"], "left", "right")
    stream_data = np.concatenate(list(test_data), axis=1)
    n_samples_per_epoch = test_data.shape[2]

    tmp = Path(tempfile.mkdtemp(prefix="mne_rt_demo_decode_"))

    nf = RTStream(
        subject_id="decode-demo",
        session="01",
        subjects_dir=str(tmp),
        montage=None,
        data_type="eeg",
        verbose=args.verbose,
    )
    nf.connect_to_array(stream_data, epochs.info, chunk_size=16, n_repeat=1)
    nf.set_decoder(decoder)

    duration = stream_data.shape[1] / epochs.info["sfreq"]
    nf.record_main(
        duration=duration,
        modality=["decode"],
        winsize=args.winsize,
        viewers=_viewers(nf=not args.no_nf),
        save=("tsv",) if args.no_save else ("tsv", "raw"),
        verbose=args.verbose,
    )

    proba = np.asarray(nf.nf_data.get("decode", []))
    hop_s = args.winsize * 0.5
    sfreq = epochs.info["sfreq"]
    _say.info(f"\nLive decode windows: {len(proba)}")
    n_correct = 0
    for i, label in enumerate(test_labels):
        t0 = i * n_samples_per_epoch / sfreq
        t1 = t0 + n_samples_per_epoch / sfreq
        w0, w1 = int(t0 / hop_s), int(t1 / hop_s)
        seg = proba[w0:w1]
        if seg.size == 0:
            continue
        mean_p_right = seg.mean()
        predicted = "right" if mean_p_right >= 0.5 else "left"
        n_correct += predicted == label
        _say.info(
            f"  segment {i:2d} | true={label:<5s} | mean P(right)={mean_p_right:.2f} "
            f"| predicted={predicted:<5s} {'OK' if predicted == label else 'X'}"
        )
    n_segments = len(test_labels)
    if n_segments:
        _say.info(
            f"\nSegment-level accuracy: {n_correct}/{n_segments} ({100 * n_correct / n_segments:.0f}%)"
        )

    if not args.no_save:
        saved = nf.save()
        for kind, path in saved.items():
            _say.info(f"  [{kind}] -> {path}")


def _cmd_baseline(args) -> None:
    """Record a baseline session."""
    from mne_rt import RTStream, set_log_level

    set_log_level(args.verbose)

    nf = RTStream(
        subject_id=args.subject,
        session=args.session,
        subjects_dir=args.subjects_dir,
        montage=_resolve_montage(args),
        data_type=args.data_type,
        subjects_fs_dir=args.subjects_fs_dir,
        verbose=args.verbose,
    )
    nf.connect_to_lsl(
        mock_lsl=args.mock,
        fname=getattr(args, "fname", None),
        **_stream_kwargs(args),
        verbose=args.verbose,
    )
    nf.record_baseline(baseline_duration=args.duration, verbose=args.verbose)
    _say.info(f"Baseline complete.  Data saved to: {nf.subject_dir}")


def _check_flat_surf(surf: str, subjects_fs_dir, show_brain: bool) -> None:
    """Refuse ``--surf flat`` without flat patches before the session starts."""
    if not show_brain or surf != "flat":
        return
    from mne_rt.tools.tools import _has_flat_patch

    if not _has_flat_patch(subjects_fs_dir):
        where = subjects_fs_dir or "MNE's fsaverage"
        raise SystemExit(
            f"--surf flat: the fsaverage in {where} has no flat patches "
            "(lh.cortex.patch.flat, rh.cortex.patch.flat); choose another surface."
        )


def _cmd_replay(args) -> None:
    """Open the replay window on a saved session."""
    from mne_rt.viz import require_qt

    require_qt("The replay window")
    from qtpy.QtWidgets import QApplication

    from mne_rt.viz import SessionReplay

    app = QApplication.instance() or QApplication(sys.argv)
    folder = len(args.session) == 1 and Path(args.session[0]).is_dir()
    if len(args.session) > 1 or folder:
        from mne_rt.viz import RunComparison

        if args.export or args.raw or args.baseline:
            raise SystemExit("mne-rt replay: --export, --raw and --baseline take one session.")
        if args.bids_task and not folder:
            raise SystemExit("mne-rt replay: --bids-task picks a subject's runs; give its folder.")
        # A transfer run named by its file is its position (from_subject's own,
        # for a folder).
        files = [] if folder else [str(Path(f).resolve()) for f in args.session]
        transfer = [
            files.index(str(Path(t).resolve())) if str(Path(t).resolve()) in files else t
            for t in args.transfer or []
        ]
        kwargs = dict(
            task=args.task,
            rest=args.rest,
            transfer=transfer or None,
            reference=args.reference,
            layout=args.layout,
            align=args.align,
        )
        try:
            if folder:
                win = RunComparison.from_subject(
                    args.session[0], bids_task=args.bids_task, **kwargs
                )
            else:
                win = RunComparison(args.session, **kwargs)
        except (OSError, ValueError) as err:
            raise SystemExit(f"mne-rt replay: {err}") from None
        win.show()
        app.exec()
        return
    if (
        args.task
        or args.rest
        or args.transfer
        or args.reference != "recorded"
        or args.layout != "stacked"
        or args.align
        or args.bids_task
    ):
        raise SystemExit(
            "mne-rt replay: --task, --rest, --transfer, --reference, --layout, --align and "
            "--bids-task compare runs."
        )
    win = SessionReplay(args.session[0], raw=args.raw, baseline=args.baseline, speed=args.speed)
    win.show()
    if args.export:
        try:
            out = win.export(args.export, args.start, args.stop, fps=args.fps, width=args.width)
        except (OSError, ValueError, RuntimeError) as err:
            raise SystemExit(f"mne-rt replay: the clip could not be written: {err}") from None
        finally:
            win.close()
        print(f"Clip written: {out}")
        return
    app.exec()


def _cmd_run(args) -> None:
    """Run a real-time M/EEG session."""
    import sys
    import threading
    import time

    from mne_rt import RTStream, set_log_level

    set_log_level(args.verbose)

    want_epoch_plots = any(
        [
            getattr(args, "topo", False),
            getattr(args, "epoch_plot", False),
            getattr(args, "butterfly", False),
            getattr(args, "compare_evoked", False),
            getattr(args, "tfr", False),
        ]
    )

    if want_epoch_plots and not getattr(args, "stim_ch", None):
        _say.error(
            "ERROR: --topo / --epoch-plot / --butterfly / --compare-evoked / --tfr require "
            "--stim-ch <CHANNEL>  (e.g. --stim-ch 'STI 014')"
        )
        sys.exit(1)

    decodes = any(m.split("@")[0] == "decode" for m in args.modality)
    has_markers = bool(args.marker_stream or args.mock_markers)
    problem = None
    if args.mock_markers and not args.mock:
        problem = "--mock-markers needs --mock."
    elif (args.gate or args.calibrate is not None) and not has_markers:
        problem = "--gate and --calibrate need --marker-stream or --mock-markers."
    elif args.calibrate is not None and args.calibrate <= 0:
        problem = f"--calibrate takes a positive number of seconds, got {args.calibrate}."
    elif (
        args.gate
        and args.marker_stream
        and not args.marker_id
        and not all(c.isdigit() for c in args.gate)
    ):
        # Without --marker-id the conditions are the codes, so a name never matches.
        problem = "--gate with condition names needs --marker-id NAME=CODE."
    elif args.calibrate is not None and not decodes:
        problem = "--calibrate fits a decoder, so it needs --modality decode."
    elif decodes and args.calibrate is None:
        problem = "--modality decode needs a decoder: add --calibrate SECONDS."
    try:
        marker_id = _pairs(args.marker_id, "--marker-id") or None
    except ValueError as exc:
        problem = str(exc)
    if problem:
        _say.error(f"ERROR: {problem}")
        sys.exit(1)
    if args.calibrate is not None and not args.no_check:
        from mne_rt.viz import require_qt

        # Before recording, not after: the check window comes at the end.
        require_qt("The decoder check window (or pass --no-check)")

    artifact_correction = args.artifact_correction or False
    _check_flat_surf(args.surf, getattr(args, "subjects_fs_dir", None), args.brain)

    nf = RTStream(
        subject_id=args.subject,
        session=args.session,
        subjects_dir=args.subjects_dir,
        montage=_resolve_montage(args),
        data_type=args.data_type,
        subjects_fs_dir=getattr(args, "subjects_fs_dir", None),
        artifact_correction=artifact_correction,
        verbose=args.verbose,
    )
    nf.connect_to_lsl(
        mock_lsl=args.mock,
        fname=getattr(args, "fname", None),
        **_stream_kwargs(args),
        # A marker stream may come from another machine: both need clocksync.
        **({"processing_flags": "all"} if args.marker_stream and not args.mock else {}),
        verbose=args.verbose,
    )
    if args.mock_markers:
        nf.connect_mock_markers(verbose=args.verbose)
    elif args.marker_stream:
        nf.connect_marker_stream(
            stream_name=args.marker_stream, marker_id=marker_id, verbose=args.verbose
        )
    if args.calibrate is not None:
        go = _calibrate(nf, args)
        if not go:
            nf._disconnect()  # the mock player and the marker stream too
            if go is None:
                sys.exit(1)
            _say.info("Calibration cancelled; no session was run.")
            return

    if artifact_correction == "gedai":
        _say.info("Fitting GEDAI denoiser from baseline ...")
        nf.record_baseline(baseline_duration=60, verbose=args.verbose)
        nf.fit_gedai()
    elif artifact_correction == "orica":
        _say.info("Finding the blink component of the baseline for ORICA ...")
        nf.record_baseline(baseline_duration=60, verbose=args.verbose)
        nf.get_blink_template()
        if nf.blink_template is None:
            _say.error(
                "ERROR: no blink component was found in the baseline, so ORICA has "
                "nothing to remove. Record again with blinks, or use another method."
            )
            sys.exit(1)
    elif artifact_correction == "cwl":
        if not getattr(args, "cwl_reference_picks", None):
            _say.error("ERROR: --cwl-reference-picks is required for --artifact-correction cwl.")
            sys.exit(1)
        _say.info("Fitting CWL reference correction from baseline ...")
        nf.record_baseline(baseline_duration=60, verbose=args.verbose)
        nf.fit_cwl(
            reference_picks=args.cwl_reference_picks,
            window_duration=args.cwl_window,
            overlap=args.cwl_overlap,
            ridge=args.cwl_ridge,
            delay_seconds=args.cwl_delay,
        )
    elif artifact_correction == "asr":
        _say.info("Fitting ASR denoiser from baseline ...")
        nf.record_baseline(baseline_duration=60, verbose=args.verbose)
        nf.fit_asr(window_len=args.winsize)
    elif artifact_correction == "maxwell":
        _say.info("Computing SSS/tSSS Maxwell filter from sensor geometry ...")
        nf.fit_maxwell()

    osc_sender = None
    if getattr(args, "osc_host", None):
        from mne_rt.osc import OSCSender

        osc_sender = OSCSender(
            host=args.osc_host,
            port=args.osc_port,
            prefix=args.osc_prefix,
        )
        _say.info(f"OSC output -> {osc_sender.target}  prefix={osc_sender.prefix}")

    lsl_sender = None
    if getattr(args, "lsl_output", False):
        from mne_rt.lsl_output import LSLSender

        lsl_sender = LSLSender(stream_name=getattr(args, "lsl_stream_name", "MNE_RT"))
        _say.info(f"LSL output -> stream '{lsl_sender.stream_name}'")

    monitor = None
    if getattr(args, "monitor", None) is not None:
        from mne_rt.monitor import SessionMonitor

        try:
            monitor = SessionMonitor(args.monitor, host=args.monitor_host, token=args.monitor_token)
        except (OSError, ValueError) as err:
            _say.error(f"ERROR: --monitor: {err}")
            sys.exit(1)
        _say.info(f"Session page -> {monitor.page_url}  (state: {monitor.url})")

    protocol = _build_protocol_from_args(args)

    # Epoch plot windows (RTEpochs side-channel)
    rt_epochs = None
    epoch_w = topo_w = butt_w = comp_w = tfr_w = None

    if want_epoch_plots:
        # Parse --event-id name=code pairs; default to stimulus=1
        raw_event_id = getattr(args, "event_id", None) or ["stimulus=1"]
        event_id: dict[str, int] = {}
        for pair in raw_event_id:
            name, _, code = pair.partition("=")
            event_id[name.strip()] = int(code.strip())

        tmin = getattr(args, "tmin", -0.1)
        tmax = getattr(args, "tmax", 0.5)

        from mne_rt import RTEpochs

        rt_epochs = RTEpochs(
            event_id=event_id,
            event_channels=args.stim_ch,
            tmin=tmin,
            tmax=tmax,
            baseline=(None, 0),
        )
        rt_epochs.connect_to_lsl(
            mock_lsl=args.mock,
            fname=getattr(args, "fname", None),
            timeout=30.0,
        )

        from mne_rt.viz.butterfly_plot import ButterflyPlot
        from mne_rt.viz.compare_evoked import CompareEvoked
        from mne_rt.viz.epoch_plot import EpochPlot
        from mne_rt.viz.tfr_plot import TFRPlot
        from mne_rt.viz.topo_plot import TopoPlot as ERPTopoPlot

        _run_ch_names = list(rt_epochs.epochs_stream_.info["ch_names"])
        _run_sfreq = rt_epochs.epochs_stream_.info["sfreq"]

        common_kw = dict(
            ch_names=_run_ch_names,
            sfreq=_run_sfreq,
            tmin=tmin,
            tmax=tmax,
            event_id=event_id,
            info=rt_epochs.epochs_stream_.info,
            baseline=(None, 0),
        )

        epoch_w = (
            EpochPlot(
                ch_names=_run_ch_names,
                sfreq=_run_sfreq,
                tmin=tmin,
                tmax=tmax,
                event_id=event_id,
                time_window=15.0,
                scale_uv=10.0,
            )
            if getattr(args, "epoch_plot", False)
            else None
        )
        topo_w = ERPTopoPlot(**common_kw) if args.topo else None
        butt_w = ButterflyPlot(**common_kw) if args.butterfly else None
        comp_w = CompareEvoked(**common_kw) if args.compare_evoked else None
        tfr_w = TFRPlot(**common_kw) if args.tfr else None

        _show_epoch_windows(epoch_w, topo_w, butt_w, comp_w, tfr_w)

        _n_pre = int(round(abs(tmin) * _run_sfreq))

        _feed = _epoch_feeder(rt_epochs, epoch_w, (topo_w, butt_w, comp_w, tfr_w), _n_pre)

        def _epoch_on_trial(n_accepted, data, event_code, condition):
            _feed(n_accepted, data, event_code)

        rt_epochs.on_trial = _epoch_on_trial

        _epoch_done = threading.Event()

        def _collect_epochs():
            rt_epochs.run(n_trials=999_999)
            _epoch_done.set()

        threading.Thread(target=_collect_epochs, daemon=True).start()
        _say.info(f"Epoch plots active - stimulus channel: {args.stim_ch}")

    try:
        nf.record_main(
            duration=args.duration,
            modality=args.modality,
            winsize=args.winsize,
            signal_smoothing=args.smoothing,
            viewers=_viewers(
                nf=not args.no_nf,
                raw=not args.no_raw,
                topo=args.topomap,
                psd=args.psd,
                spectrogram=args.spectrogram,
                brain=args.brain,
                connectivity=args.connectivity,
                operator=args.operator,
            ),
            viewer_options={"brain": {"surf": args.surf}},
            outputs=[s for s in (osc_sender, lsl_sender, monitor) if s is not None],
            protocol=protocol,
            gate_conditions=args.gate,
            verbose=args.verbose,
        )
    finally:
        if rt_epochs is not None:
            rt_epochs.stop()
            rt_epochs.disconnect()
        if osc_sender is not None:
            osc_sender.close()
        if lsl_sender is not None:
            lsl_sender.close()
        if monitor is not None:
            monitor.close()

    _say.info(f"Session complete.  Data saved to: {nf.subject_dir}")


# Entry point


def main(argv=None) -> None:
    """CLI entry point.

    Parameters
    ----------
    argv : list of str | None
        Command-line arguments.  ``None`` uses ``sys.argv[1:]``.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    _say.setLevel(logging.ERROR if args.verbose == "ERROR" else logging.INFO)

    if args.version:
        try:
            from mne_rt import __version__

            print(f"mne-rt {__version__}")
        except Exception:
            print("mne-rt (version unknown)")
        return

    if args.command is None:
        parser.print_help()
        return

    dispatch = {
        "info": _cmd_info,
        "demo": _cmd_demo,
        "demo-erp": _cmd_demo_erp,
        "demo-decode": _cmd_demo_decode,
        "baseline": _cmd_baseline,
        "run": _cmd_run,
        "replay": _cmd_replay,
    }

    handler = dispatch.get(args.command)
    if handler is None:
        parser.print_help()
        sys.exit(1)

    try:
        handler(args)
    except KeyboardInterrupt:
        _say.info("\nInterrupted.")
        sys.exit(0)
    except Exception as exc:
        _say.error("ERROR: %s", exc)
        raise


if __name__ == "__main__":
    main()
