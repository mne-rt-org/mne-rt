"""Tests for the mne-rt command-line interface (parser only, no I/O)."""

import socket

import pytest

from mne_rt.cli import _build_parser, _build_protocol_from_args
from mne_rt.protocols import ThresholdProtocol, ZScoreProtocol

# The arguments a session needs, under both subcommands that run one.
_SESSION = {
    "demo": ["demo"],
    "run": ["run", "--subject", "sub01", "--subjects-dir", "/tmp", "--duration", "60"],
}


@pytest.fixture()
def parser():
    return _build_parser()


_RUN = _SESSION["run"]
_ZSCORE = ["--zscore-threshold", "1.5", "--zscore-warmup", "10", "--zscore-min-std", "1e-15"]


@pytest.mark.parametrize(
    "argv, expected",
    [
        pytest.param(["--version"], {"version": True}, id="version"),
        pytest.param(["info"], {"command": "info"}, id="info"),
        pytest.param(
            ["demo"],
            {"duration": 120.0, "winsize": 1.0, "no_nf": False, "no_raw": False, "no_brain": False},
            id="demo",
        ),
        pytest.param(
            ["demo", "--duration", "30", "--modality", "sensor_power", "band_ratio"]
            + ["--winsize", "2.0", "--no-nf"],
            {"duration": 30.0, "modality": ["sensor_power", "band_ratio"], "winsize": 2.0},
            id="demo_custom",
        ),
        pytest.param(
            ["demo-decode"],
            {
                "subject": 1,
                "n_test_epochs": 10,
                "winsize": 2.0,
                "n_components": 4,
                "no_save": False,
            },
            id="demo_decode",
        ),
        pytest.param(
            ["demo-decode", "--subject", "3", "--n-test-epochs", "5", "--winsize", "1.5"]
            + ["--n-components", "6", "--no-nf", "--no-save"],
            {"subject": 3, "n_test_epochs": 5, "winsize": 1.5, "n_components": 6, "no_save": True},
            id="demo_decode_custom",
        ),
        # EvokedBrainPlot needs pyvista, which the other epoch viewers do not.
        pytest.param(["demo-erp"], {"brain": False}, id="demo_erp"),
        pytest.param(["demo-erp", "--brain"], {"brain": True}, id="demo_erp_brain"),
        pytest.param(
            ["baseline", "--subject", "sub01", "--subjects-dir", "/tmp"],
            {"subject": "sub01", "subjects_dir": "/tmp", "duration": 120.0, "mock": False},
            id="baseline",
        ),
        pytest.param(_RUN, {"command": "run", "duration": 60.0}, id="run"),
        pytest.param(
            _RUN + ["--osc-host", "192.168.1.10", "--osc-port", "9001", "--osc-prefix", "/nf"],
            {"osc_host": "192.168.1.10", "osc_port": 9001, "osc_prefix": "/nf"},
            id="run_osc",
        ),
        *[
            pytest.param(
                _RUN + ["--artifact-correction", m], {"artifact_correction": m}, id=f"run_{m}"
            )
            for m in ("lms", "orica", "gedai", "cwl")
        ],
        *[
            pytest.param(["demo", "--surf", surf], {"surf": surf}, id=f"surf_{surf}")
            for surf in ("inflated", "pial", "white", "sphere", "flat")
        ],
        pytest.param(_RUN + ["--surf", "flat"], {"surf": "flat"}, id="run_surf_flat"),
        *[
            pytest.param(
                _SESSION[c]
                + ["--protocol", "threshold", "--threshold", "0.5"]
                + ["--threshold-direction", "down"],
                {"protocol": "threshold", "threshold": 0.5, "threshold_direction": "down"},
                id=f"{c}_threshold",
            )
            for c in _SESSION
        ],
        *[
            pytest.param(
                _SESSION[c] + ["--protocol", "zscore", *_ZSCORE],
                {"protocol": "zscore", "zscore_threshold": 1.5, "zscore_warmup": 10}
                | {"zscore_min_std": 1e-15},
                id=f"{c}_zscore",
            )
            for c in _SESSION
        ],
    ],
)
def test_arguments_are_parsed(parser, argv, expected):
    args = parser.parse_args(argv)
    assert {k: getattr(args, k) for k in expected} == expected


@pytest.mark.parametrize("command", list(_SESSION))
def test_protocol_defaults(parser, command):
    """Unset protocol values stay absent, so a protocol is inferred only from what was given."""
    args = parser.parse_args(_SESSION[command])
    assert args.protocol is None
    assert args.threshold_direction == "up"
    for name in ("threshold", "zscore_threshold", "zscore_warmup", "zscore_min_std"):
        assert not hasattr(args, name)


@pytest.mark.parametrize(
    "argv",
    [
        pytest.param(_SESSION["demo"] + ["--protocol", "staircase"], id="demo_invalid_protocol"),
        pytest.param(
            _SESSION["demo"] + ["--threshold-direction", "sideways"], id="demo_invalid_direction"
        ),
        pytest.param(_SESSION["demo"] + ["--surf", "banana"], id="demo_invalid_surf"),
        pytest.param(["baseline", "--subjects-dir", "/tmp"], id="baseline_missing_subject"),
        pytest.param(
            ["run", "--subject", "sub01", "--subjects-dir", "/tmp"], id="run_missing_duration"
        ),
        pytest.param(_RUN + ["--protocol", "staircase"], id="run_invalid_protocol"),
        pytest.param(_RUN + ["--threshold-direction", "sideways"], id="run_invalid_direction"),
    ],
)
def test_invalid_arguments_exit(parser, argv):
    """argparse rejects them, exiting with its usage message."""
    with pytest.raises(SystemExit):
        parser.parse_args(argv)


@pytest.mark.parametrize(
    "argv, cls, attrs",
    [
        pytest.param(
            ["--protocol", "threshold", "--threshold", "0.3", "--threshold-direction", "down"],
            ThresholdProtocol,
            {"threshold": 0.3, "direction": "down"},
            id="threshold",
        ),
        pytest.param(
            ["--protocol", "zscore", *_ZSCORE, "--threshold-direction", "down"],
            ZScoreProtocol,
            {"zscore_threshold": 1.5, "warmup_windows": 10, "min_std": 1e-15, "direction": "down"},
            id="zscore",
        ),
        pytest.param(
            ["--threshold", "2e-13"],
            ThresholdProtocol,
            {"threshold": 2e-13, "direction": "up"},
            id="threshold_inferred",
        ),
        # No floor by default: the z-score follows the feature's own scale.
        pytest.param(
            ["--zscore-threshold", "1.2"],
            ZScoreProtocol,
            {"zscore_threshold": 1.2, "min_std": None},
            id="zscore_inferred",
        ),
        pytest.param(
            ["--zscore-min-std", "1e-15"],
            ZScoreProtocol,
            {"min_std": 1e-15},
            id="zscore_inferred_from_min_std",
        ),
    ],
)
def test_build_protocol_from_args(parser, capsys, argv, cls, attrs):
    protocol = _build_protocol_from_args(parser.parse_args(["demo", *argv]))
    assert isinstance(protocol, cls)
    assert {k: getattr(protocol, k) for k in attrs} == attrs
    assert cls.__name__ in capsys.readouterr().out


def test_build_protocol_from_args_none_or_ambiguous(parser):
    assert _build_protocol_from_args(parser.parse_args(["demo"])) is None
    args = parser.parse_args(["demo", "--threshold", "0.3", "--zscore-threshold", "1.0"])
    with pytest.raises(SystemExit):
        _build_protocol_from_args(args)


@pytest.mark.parametrize(
    "surf, show_brain, has_flat, refused",
    [
        ("flat", True, False, True),
        ("flat", True, True, False),
        ("flat", False, False, False),
        ("pial", True, False, False),
    ],
)
def test_surf_flat_without_flat_patches_is_refused_up_front(
    monkeypatch, surf, show_brain, has_flat, refused
):
    from mne_rt import cli
    from mne_rt.tools import tools

    monkeypatch.setattr(tools, "_has_flat_patch", lambda *args: has_flat)
    if refused:
        with pytest.raises(SystemExit, match="no flat patches"):
            cli._check_flat_surf(surf, "/subjects", show_brain)
    else:
        cli._check_flat_surf(surf, "/subjects", show_brain)


def test_epoch_windows_are_shown_then_tiled(monkeypatch):
    """Shown first, so the frames exist when they are measured; None skipped."""
    from mne_rt import cli
    from mne_rt.viz import _layout

    calls = []

    class _Window:
        def __init__(self, name):
            self.name = name

        def show(self):
            calls.append(("show", self.name))

    monkeypatch.setattr(
        _layout, "tile_windows", lambda ws: calls.append(("tile", [w.name for w in ws]))
    )
    cli._show_epoch_windows(_Window("epoch"), None, _Window("tfr"))
    assert calls == [("show", "epoch"), ("show", "tfr"), ("tile", ["epoch", "tfr"])]


def test_status_lines_are_logged_and_quiet_with_verbose_error(capsys, monkeypatch):
    """The command's status lines go through a logger, not print: shown by
    default, silenced with --verbose ERROR, and errors go to stderr."""
    from mne_rt import cli

    monkeypatch.setattr(cli, "_cmd_info", lambda args: cli._say.info("status line"))
    level = cli._say.level
    try:
        cli.main(["info"])
        assert "status line" in capsys.readouterr().out
        cli.main(["--verbose", "ERROR", "info"])
        assert "status line" not in capsys.readouterr().out
        cli._say.error("ERROR: boom")
        assert "boom" in capsys.readouterr().err
    finally:
        cli._say.setLevel(level)


def test_run_without_stim_ch_exits_with_an_error(capsys, tmp_path):
    """An epoch viewer without --stim-ch is refused with a message, not a crash."""
    from mne_rt import cli

    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "run",
                "--stream-name",
                "x",
                "--subject",
                "s",
                "--subjects-dir",
                str(tmp_path),
                "--duration",
                "1",
                "--topo",
            ]
        )
    assert exc.value.code == 1
    assert "--stim-ch" in capsys.readouterr().err


def test_demo_simulates_a_recording_after_a_pip_install(parser, monkeypatch, tmp_path):
    """A pip install has no bundled recording: the demo makes one instead."""
    import mne

    from mne_rt import RTStream, cli

    monkeypatch.setattr(cli, "__file__", str(tmp_path / "site-packages" / "mne_rt" / "cli.py"))
    played = {}

    class _Stop(Exception):
        pass

    def connect(self, *args, fname=None, **kwargs):
        played["fname"] = fname
        raise _Stop

    monkeypatch.setattr(RTStream, "connect_to_lsl", connect)
    with pytest.raises(_Stop):
        cli._cmd_demo(parser.parse_args(["demo", "--no-save"]))
    raw = mne.io.read_raw_fif(played["fname"], verbose=False)
    assert len(raw.ch_names) == 64 and raw.get_montage() is not None


_RUN = ["run", "--subject", "s", "--subjects-dir", "/tmp", "--duration", "1"]


@pytest.mark.parametrize(
    "extra, message",
    [
        (["--mock-markers"], "needs --mock"),
        (["--gate", "left"], "need --marker-stream"),
        (["--modality", "decode"], "add --calibrate"),
        (["--marker-stream", "cues", "--calibrate", "30"], "needs --modality decode"),
        (["--marker-stream", "cues", "--marker-id", "left"], "NAME=CODE"),
        (["--marker-stream", "cues", "--gate", "left"], "needs --marker-id"),
        (["--modality", "decode", "--marker-stream", "cues", "--calibrate", "0"], "positive"),
        (["--modality", "decode", "--calibrate", "0"], "need --marker-stream"),
    ],
)
def test_run_refuses_inconsistent_marker_options(capsys, extra, message):
    from mne_rt import cli

    with pytest.raises(SystemExit) as exc:
        cli.main(_RUN + extra)
    assert exc.value.code == 1
    assert message in capsys.readouterr().err


def test_cwl_cli_options_parse():
    """CWL reference names, delay and ridge are parsed as explicit values."""
    from mne_rt import cli

    parser = cli._build_parser()
    args = parser.parse_args(
        [
            "run",
            "--subject",
            "sub01",
            "--subjects-dir",
            "/tmp",
            "--mock",
            "--duration",
            "1",
            "--artifact-correction",
            "cwl",
            "--cwl-reference-picks",
            "CWL1,CWL2",
            "--cwl-delay",
            "0.021",
            "--cwl-window",
            "2",
            "--cwl-overlap",
            "0.25",
            "--cwl-ridge",
            "1e-4",
        ]
    )
    assert args.cwl_reference_picks == ["CWL1", "CWL2"]
    assert args.cwl_delay == pytest.approx(0.021)
    assert args.cwl_window == pytest.approx(2.0)
    assert args.cwl_overlap == pytest.approx(0.25)
    assert args.cwl_ridge == pytest.approx(1e-4)


def test_cwl_cli_numeric_reference_picks_are_indices():
    """Numeric comma-separated CWL picks must not be sent to MNE as channel names."""
    from mne_rt import cli

    args = cli._build_parser().parse_args(
        [
            "run",
            "--subject",
            "sub01",
            "--subjects-dir",
            "/tmp",
            "--mock",
            "--duration",
            "1",
            "--artifact-correction",
            "cwl",
            "--cwl-reference-picks",
            "32,33",
        ]
    )
    assert args.cwl_reference_picks == [32, 33]


@pytest.mark.parametrize("choice, runs", [("feedback", True), ("cancel", False)])
def test_run_calibrates_checks_then_decodes(monkeypatch, tmp_path, choice, runs):
    import mne_rt.viz
    from mne_rt import RTStream, cli

    calls = []
    monkeypatch.setattr(RTStream, "connect_to_lsl", lambda self, **kw: calls.append("connect"))
    monkeypatch.setattr(
        RTStream,
        "connect_marker_stream",
        lambda self, **kw: calls.append(("markers", kw["stream_name"], kw["marker_id"])),
    )
    monkeypatch.setattr(
        RTStream, "record_calibration", lambda self, d, **kw: calls.append(("calibrate", d))
    )
    monkeypatch.setattr(RTStream, "fit_decoder", lambda self, **kw: calls.append("fit"))
    monkeypatch.setattr(RTStream, "_disconnect", lambda self, **kw: calls.append("disconnect"))
    monkeypatch.setattr(
        RTStream,
        "record_main",
        lambda self, **kw: calls.append(("main", kw["modality"], kw["gate_conditions"])),
    )
    answers = iter(["again", choice])
    monkeypatch.setattr(mne_rt.viz, "check_decoder", lambda nf: next(answers))

    cli.main(
        ["run", "--subject", "s", "--subjects-dir", str(tmp_path), "--duration", "5"]
        + ["--modality", "decode", "--marker-stream", "cues", "--marker-id", "left=1", "right=2"]
        + ["--calibrate", "30", "--gate", "left", "right"]
    )
    assert calls[:2] == ["connect", ("markers", "cues", {"left": 1, "right": 2})]
    assert calls.count(("calibrate", 30.0)) == 2  # "Calibrate again" once
    ran = ("main", ["decode"], ["left", "right"]) in calls
    assert ran == runs
    if not runs:
        assert "disconnect" in calls


def test_run_exits_cleanly_when_calibration_gives_nothing_to_fit(monkeypatch, tmp_path, capsys):
    from mne_rt import RTStream, cli

    calls = []
    monkeypatch.setattr(RTStream, "connect_to_lsl", lambda self, **kw: calls.append(kw))
    monkeypatch.setattr(RTStream, "connect_marker_stream", lambda self, **kw: None)

    def no_epochs(self, d, **kw):
        raise RuntimeError("No calibration epochs")

    monkeypatch.setattr(RTStream, "record_calibration", no_epochs)
    monkeypatch.setattr(RTStream, "_disconnect", lambda self, **kw: calls.append("disconnect"))
    with pytest.raises(SystemExit) as exc:
        cli.main(
            ["run", "--subject", "s", "--subjects-dir", str(tmp_path), "--duration", "5"]
            + ["--modality", "decode", "--marker-stream", "cues", "--calibrate", "30"]
            + ["--no-check"]
        )
    assert exc.value.code == 1
    assert "calibration failed" in capsys.readouterr().err
    assert "disconnect" in calls
    assert calls[0]["processing_flags"] == "all"  # the marker stream's clock too


def test_replay_passes_the_raw_and_the_baseline(parser, monkeypatch):
    pytest.importorskip("qtpy")
    from qtpy.QtWidgets import QApplication

    from mne_rt import cli, viz

    made = {}

    class _Replay:
        def __init__(self, session, **kw):
            made.update(session=session, **kw)

        def show(self):
            pass

    monkeypatch.setattr(viz, "SessionReplay", _Replay)
    monkeypatch.setattr(QApplication, "exec", lambda self: 0)
    args = parser.parse_args(
        ["replay", "s_beh.json", "--raw", "r.fif", "--baseline", "b.fif", "--speed", "2"]
    )
    cli._cmd_replay(args)
    assert made == {"session": "s_beh.json", "raw": "r.fif", "baseline": "b.fif", "speed": 2.0}


def test_replay_exports_a_clip_and_exits(parser, monkeypatch, capsys):
    pytest.importorskip("qtpy")
    from qtpy.QtWidgets import QApplication

    from mne_rt import cli, viz

    calls = []

    class _Replay:
        def __init__(self, session, **kw):
            pass

        def show(self):
            pass

        def export(self, *args, **kw):
            calls.append((args, kw))
            return args[0]

        def close(self):
            calls.append("close")

    monkeypatch.setattr(viz, "SessionReplay", _Replay)
    monkeypatch.setattr(QApplication, "exec", lambda self: pytest.fail("opened the window"))
    args = parser.parse_args(
        [
            "replay",
            "s_beh.json",
            "--export",
            "c.mp4",
            "--start",
            "5",
            "--stop",
            "20",
            "--width",
            "800",
        ]
    )
    cli._cmd_replay(args)
    assert calls == [(("c.mp4", 5.0, 20.0), {"fps": None, "width": 800}), "close"]
    assert "Clip written: c.mp4" in capsys.readouterr().out


def test_replay_export_errors_are_one_line(parser, monkeypatch):
    pytest.importorskip("qtpy")
    from mne_rt import cli, viz

    closed = []

    class _Replay:
        def __init__(self, session, **kw):
            pass

        def show(self):
            pass

        def export(self, *args, **kw):
            raise ValueError("fname must end in .mp4 or .gif, got 'c.avi'.")

        def close(self):
            closed.append(1)

    monkeypatch.setattr(viz, "SessionReplay", _Replay)
    args = parser.parse_args(["replay", "s_beh.json", "--export", "c.avi"])
    with pytest.raises(SystemExit, match="could not be written: fname must end"):
        cli._cmd_replay(args)
    assert closed


def test_run_serves_the_session_state_with_monitor(monkeypatch, tmp_path):
    from mne_rt import RTStream, cli
    from mne_rt.monitor import SessionMonitor

    seen = {}

    def record_main(self, **kw):
        seen["outputs"] = kw.get("outputs")
        seen["serving"] = seen["outputs"][0]._thread.is_alive()

    for name in ("connect_to_lsl", "record_baseline", "save", "_disconnect"):
        monkeypatch.setattr(RTStream, name, lambda self, *a, **k: None)
    monkeypatch.setattr(RTStream, "record_main", record_main)
    with socket.socket() as s:  # a free port
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    run = ["run", "--subject", "s", "--subjects-dir", str(tmp_path), "--duration", "1"]
    try:
        cli.main(run + ["--monitor", str(port), "--monitor-token", "t"])
    except SystemExit as exc:
        pytest.fail(f"exited: {exc}")
    (monitor,) = seen["outputs"]
    assert isinstance(monitor, SessionMonitor) and seen["serving"]
    assert monitor.port == port and monitor._token == "t"
    assert not monitor._thread.is_alive()  # closed at the end


def test_run_refuses_a_monitor_port_in_use(capsys, monkeypatch, tmp_path):
    from mne_rt import RTStream, cli

    for name in ("connect_to_lsl", "record_baseline", "save", "_disconnect"):
        monkeypatch.setattr(RTStream, name, lambda self, *a, **k: None)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        run = ["run", "--subject", "s", "--subjects-dir", str(tmp_path), "--duration", "1"]
        with pytest.raises(SystemExit) as exc:
            cli.main(run + ["--monitor", str(busy.getsockname()[1])])
    assert exc.value.code == 1
    assert "--monitor" in capsys.readouterr().err


def test_replay_of_several_sessions_compares_them(parser, monkeypatch, tmp_path):
    pytest.importorskip("qtpy")
    from qtpy.QtWidgets import QApplication

    from mne_rt import cli, viz

    made = {}

    class _Runs:
        def __init__(self, fnames, **kw):
            made.clear()
            made.update(fnames=fnames, **kw)

        @classmethod
        def from_subject(cls, path, **kw):
            return cls(("subject", path), **kw)

        def show(self):
            pass

    monkeypatch.setattr(viz, "RunComparison", _Runs)
    monkeypatch.setattr(QApplication, "exec", lambda self: 0)
    cli._cmd_replay(parser.parse_args(["replay", "run-01_beh.json", "run-02_beh.json"]))
    assert made == {
        "fnames": ["run-01_beh.json", "run-02_beh.json"],
        "task": None,
        "rest": None,
        "transfer": None,
        "reference": "recorded",
        "layout": "stacked",
        "align": None,
    }
    files = ["run-01_beh.json", "run-02_beh.json", "run-03_beh.json"]
    extra = ["--task", "up", "--rest", "rest", "--reference", "baseline"]
    cli._cmd_replay(parser.parse_args(["replay", *files, *extra, "--transfer", files[2], "run 2"]))
    assert made["transfer"] == [2, "run 2"]  # a file is its position
    assert (made["task"], made["rest"], made["reference"]) == ("up", "rest", "baseline")
    with pytest.raises(SystemExit, match="take one session"):
        cli._cmd_replay(parser.parse_args(["replay", "a.json", "b.json", "--export", "c.mp4"]))
    with pytest.raises(SystemExit, match="compare runs"):
        cli._cmd_replay(parser.parse_args(["replay", "a.json", "--task", "up"]))
    with pytest.raises(SystemExit, match="compare runs"):
        cli._cmd_replay(parser.parse_args(["replay", "a.json", "--layout", "overlay"]))
    with pytest.raises(SystemExit, match="give its folder"):
        cli._cmd_replay(parser.parse_args(["replay", "a.json", "b.json", "--bids-task", "nf"]))
    # A subject's folder: every run of it, overlaid and aligned as asked.
    args = ["replay", str(tmp_path), "--bids-task", "nf", "--layout", "overlay", "--align", "up"]
    cli._cmd_replay(parser.parse_args(args))
    assert made["fnames"] == ("subject", str(tmp_path)) and made["bids_task"] == "nf"
    assert (made["layout"], made["align"]) == ("overlay", "up")
