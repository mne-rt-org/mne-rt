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


def test_version_flag(parser):
    args = parser.parse_args(["--version"])
    assert args.version is True


def test_info_subcommand(parser):
    args = parser.parse_args(["info"])
    assert args.command == "info"


def test_demo_defaults(parser):
    args = parser.parse_args(["demo"])
    assert args.command == "demo"
    assert args.duration == 120.0
    assert "sensor_power" in args.modality
    assert args.winsize == 1.0
    assert args.no_nf is False
    assert args.no_raw is False
    assert args.no_brain is False


def test_demo_custom(parser):
    args = parser.parse_args(
        [
            "demo",
            "--duration",
            "30",
            "--modality",
            "sensor_power",
            "band_ratio",
            "--winsize",
            "2.0",
            "--no-nf",
        ]
    )
    assert args.duration == 30.0
    assert args.modality == ["sensor_power", "band_ratio"]
    assert args.winsize == 2.0
    assert args.no_nf is True


def test_demo_decode_defaults(parser):
    args = parser.parse_args(["demo-decode"])
    assert args.command == "demo-decode"
    assert args.subject == 1
    assert args.n_test_epochs == 10
    assert args.winsize == 2.0
    assert args.n_components == 4
    assert args.no_nf is False
    assert args.no_save is False


def test_demo_decode_custom(parser):
    args = parser.parse_args(
        [
            "demo-decode",
            "--subject",
            "3",
            "--n-test-epochs",
            "5",
            "--winsize",
            "1.5",
            "--n-components",
            "6",
            "--no-nf",
            "--no-save",
        ]
    )
    assert args.subject == 3
    assert args.n_test_epochs == 5
    assert args.winsize == 1.5
    assert args.n_components == 6
    assert args.no_nf is True
    assert args.no_save is True


@pytest.mark.parametrize("argv, brain", [([], False), (["--brain"], True)])
def test_demo_erp_brain_is_opt_in(parser, argv, brain):
    """EvokedBrainPlot needs pyvista, which the other epoch viewers do not."""
    args = parser.parse_args(["demo-erp", *argv])
    assert args.brain is brain


@pytest.mark.parametrize("command", list(_SESSION))
def test_protocol_defaults(parser, command):
    args = parser.parse_args(_SESSION[command])
    assert args.protocol is None
    assert not hasattr(args, "threshold")
    assert args.threshold_direction == "up"
    assert not hasattr(args, "zscore_threshold")
    assert not hasattr(args, "zscore_warmup")
    assert not hasattr(args, "zscore_min_std")


@pytest.mark.parametrize("command", list(_SESSION))
def test_protocol_threshold_custom(parser, command):
    args = parser.parse_args(
        _SESSION[command]
        + ["--protocol", "threshold", "--threshold", "0.5", "--threshold-direction", "down"]
    )
    assert args.protocol == "threshold"
    assert args.threshold == 0.5
    assert args.threshold_direction == "down"


@pytest.mark.parametrize("command", list(_SESSION))
def test_protocol_zscore_custom(parser, command):
    args = parser.parse_args(
        _SESSION[command]
        + [
            "--protocol",
            "zscore",
            "--zscore-threshold",
            "1.5",
            "--zscore-warmup",
            "10",
            "--zscore-min-std",
            "1e-15",
            "--threshold-direction",
            "down",
        ]
    )
    assert args.protocol == "zscore"
    assert args.zscore_threshold == 1.5
    assert args.zscore_warmup == 10
    assert args.zscore_min_std == 1e-15
    assert args.threshold_direction == "down"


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
        pytest.param(_SESSION["run"] + ["--protocol", "staircase"], id="run_invalid_protocol"),
        pytest.param(
            _SESSION["run"] + ["--threshold-direction", "sideways"], id="run_invalid_direction"
        ),
    ],
)
def test_invalid_arguments_exit(parser, argv):
    """argparse rejects them, exiting with its usage message."""
    with pytest.raises(SystemExit):
        parser.parse_args(argv)


def test_baseline_required_args(parser):
    args = parser.parse_args(
        [
            "baseline",
            "--subject",
            "sub01",
            "--subjects-dir",
            "/tmp",
        ]
    )
    assert args.command == "baseline"
    assert args.subject == "sub01"
    assert args.subjects_dir == "/tmp"
    assert args.duration == 120.0
    assert args.mock is False


def test_run_required_args(parser):
    args = parser.parse_args(
        [
            "run",
            "--subject",
            "sub01",
            "--subjects-dir",
            "/tmp",
            "--duration",
            "300",
        ]
    )
    assert args.command == "run"
    assert args.duration == 300.0


def test_run_osc_args(parser):
    args = parser.parse_args(
        [
            "run",
            "--subject",
            "sub01",
            "--subjects-dir",
            "/tmp",
            "--duration",
            "60",
            "--osc-host",
            "192.168.1.10",
            "--osc-port",
            "9001",
            "--osc-prefix",
            "/nf",
        ]
    )
    assert args.osc_host == "192.168.1.10"
    assert args.osc_port == 9001
    assert args.osc_prefix == "/nf"


def test_run_artifact_correction(parser):
    for method in ("lms", "orica", "gedai"):
        args = parser.parse_args(
            [
                "run",
                "--subject",
                "sub01",
                "--subjects-dir",
                "/tmp",
                "--duration",
                "60",
                "--artifact-correction",
                method,
            ]
        )
        assert args.artifact_correction == method


def test_build_protocol_from_args_none(parser):
    args = parser.parse_args(["demo"])
    assert _build_protocol_from_args(args) is None


def test_build_protocol_from_args_threshold(parser, capsys):
    args = parser.parse_args(
        ["demo", "--protocol", "threshold", "--threshold", "0.3", "--threshold-direction", "down"]
    )
    protocol = _build_protocol_from_args(args)
    assert isinstance(protocol, ThresholdProtocol)
    assert protocol.threshold == 0.3
    assert protocol.direction == "down"
    assert "ThresholdProtocol" in capsys.readouterr().out


def test_build_protocol_from_args_zscore(parser, capsys):
    args = parser.parse_args(
        [
            "demo",
            "--protocol",
            "zscore",
            "--zscore-threshold",
            "1.2",
            "--zscore-warmup",
            "15",
            "--zscore-min-std",
            "1e-15",
            "--threshold-direction",
            "down",
        ]
    )
    protocol = _build_protocol_from_args(args)
    assert isinstance(protocol, ZScoreProtocol)
    assert protocol.zscore_threshold == 1.2
    assert protocol.warmup_windows == 15
    assert protocol.min_std == 1e-15
    assert protocol.direction == "down"
    assert "ZScoreProtocol" in capsys.readouterr().out


def test_build_protocol_from_args_threshold_inferred(parser, capsys):
    args = parser.parse_args(["demo", "--threshold", "2e-13", "--threshold-direction", "up"])
    assert args.protocol is None
    protocol = _build_protocol_from_args(args)
    assert isinstance(protocol, ThresholdProtocol)
    assert protocol.threshold == 2e-13
    assert protocol.direction == "up"
    assert "ThresholdProtocol" in capsys.readouterr().out


def test_build_protocol_from_args_zscore_inferred(parser, capsys):
    args = parser.parse_args(["demo", "--zscore-threshold", "1.2"])
    assert args.protocol is None
    protocol = _build_protocol_from_args(args)
    assert isinstance(protocol, ZScoreProtocol)
    assert protocol.zscore_threshold == 1.2
    # No floor by default -- the z-score follows the feature's own scale.
    assert protocol.min_std is None
    assert "ZScoreProtocol" in capsys.readouterr().out


def test_build_protocol_from_args_ambiguous_raises(parser):
    args = parser.parse_args(["demo", "--threshold", "0.3", "--zscore-threshold", "1.0"])
    with pytest.raises(SystemExit):
        _build_protocol_from_args(args)


def test_build_protocol_from_args_zscore_min_std_alone_infers_protocol(parser, capsys):
    args = parser.parse_args(["demo", "--zscore-min-std", "1e-15"])
    assert args.protocol is None
    protocol = _build_protocol_from_args(args)
    assert isinstance(protocol, ZScoreProtocol)
    assert protocol.min_std == 1e-15
    assert "ZScoreProtocol" in capsys.readouterr().out


def test_surf_choices(parser):
    for surf in ("inflated", "pial", "white", "sphere", "flat"):
        args = parser.parse_args(["demo", "--surf", surf])
        assert args.surf == surf
    assert parser.parse_args(_SESSION["run"] + ["--surf", "flat"]).surf == "flat"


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
