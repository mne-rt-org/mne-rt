"""SessionMonitor: a session's state, read-only over HTTP."""

import json
import socket
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

from mne_rt.tests._helpers import _make_array_data, _make_rt_stream
from mne_rt.viz import SessionMonitor
from mne_rt.viz.monitor import _is_loopback


def _get(url, method="GET", headers=None, raw=False):
    """The status and the body, parsed as JSON; with ``raw``, the response too."""
    req = urllib.request.Request(url, method=method, headers=headers or {})
    try:
        r = urllib.request.urlopen(req, timeout=5)
    except urllib.error.HTTPError as err:
        r = err
    with r:
        body = r.read()
        if raw:
            return r.status if hasattr(r, "status") else r.code, body, r.headers
        return getattr(r, "status", None) or r.code, json.loads(body or b"null")


@pytest.fixture()
def monitor():
    with SessionMonitor(0) as m:  # any free port: tests run in parallel
        yield m


def test_waits_then_serves_the_attached_state_then_its_last(monitor):
    assert _get(monitor.url) == (200, {"status": "waiting"})
    monitor._attach(lambda: {"status": "running", "value": np.float64(np.nan), "n": np.int64(3)})
    assert _get(monitor.url) == (200, {"status": "running", "value": None, "n": 3})
    monitor._detach()
    assert _get(monitor.url)[1]["status"] == "ended"  # until the next session


def test_a_run_not_yet_read_says_it_is_running(monitor):
    def broken():
        raise RuntimeError("tearing down")

    monitor._attach(broken)
    assert _get(monitor.url) == (200, {"status": "running"})


@pytest.mark.parametrize(
    "method, path, code",
    [
        ("POST", "/state", 405),
        ("DELETE", "/state", 405),
        ("GET", "/nothing", 404),
    ],
)
def test_it_is_read_only(monitor, method, path, code):
    assert _get(f"http://127.0.0.1:{monitor.port}{path}", method)[0] == code


def test_the_page_runs_its_own_code_and_nothing_else(monitor):
    import base64
    import hashlib
    import re

    code, body, headers = _get(monitor.page_url, raw=True)
    page = body.decode()
    assert code == 200 and headers["Content-Type"].startswith("text/html")
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Referrer-Policy"] == "no-referrer"
    csp = headers["Content-Security-Policy"]
    assert "default-src 'none'" in csp and "connect-src 'self'" in csp
    for tag in ("style", "script"):  # the policy allows exactly the page's own
        inline = re.search(rf"<{tag}>(.*?)</{tag}>", page, re.S).group(1)
        digest = base64.b64encode(hashlib.sha256(inline.encode()).digest()).decode()
        assert f"{tag}-src 'sha256-{digest}'" in csp
    assert "{{" not in page  # every colour filled in
    assert not re.search(r"(src|href)=\"?https?:", page)  # nothing fetched from elsewhere
    assert "innerHTML" not in page  # the state's text never becomes markup


def test_the_page_holds_nothing_of_the_session_so_it_loads_without_the_token():
    # A reload drops ?token= from the address: the page must still load, and
    # read the state with the token its tab kept.
    with SessionMonitor(0, token="s3cret") as m:
        m._attach(lambda: {"status": "running", "subject": "01"})
        code, body, _ = _get(m.page_url, raw=True)
        assert code == 200 and b"<html" in body and b'"01"' not in body
        assert _get(m.url)[0] == 401


def test_listening_on_every_network_gives_an_address_others_reach(monitor, monkeypatch):
    from mne_rt.viz import monitor as monitor_module

    # Not bound to every network here: a test has no business on it.
    monkeypatch.setattr(monitor_module, "_network_address", lambda: "192.0.2.7")
    monkeypatch.setattr(monitor, "_host", "0.0.0.0")
    assert monitor.page_url == f"http://192.0.2.7:{monitor.port}/"
    assert monitor.url == f"http://192.0.2.7:{monitor.port}/state"


def test_a_token_is_needed_when_given():
    with SessionMonitor(0, token="s3cret") as m:
        assert _get(m.url)[0] == 401
        assert _get(m.url + "?token=wrong")[0] == 401
        assert _get(m.url + "?token=s3cret")[0] == 200
        assert _get(m.url, headers={"Authorization": "Bearer s3cret"})[0] == 200


def test_close_frees_the_port():
    m = SessionMonitor(0)
    port = m.port
    m.close()
    with socket.socket() as s:
        s.bind(("127.0.0.1", port))


@pytest.mark.parametrize(
    "kw, match", [({"port": -1}, "port"), ({"port": "80"}, "port"), ({"token": ""}, "token")]
)
def test_refuses_bad_settings(kw, match):
    with pytest.raises(ValueError, match=match):
        SessionMonitor(**kw)


def test_a_port_in_use_is_refused(monitor):
    with pytest.raises(OSError):
        SessionMonitor(monitor.port)


@pytest.mark.parametrize(
    "host, loopback", [("127.0.0.1", True), ("localhost", True), ("::1", True), ("0.0.0.0", False)]
)
def test_only_loopback_is_this_machine(host, loopback):
    assert _is_loopback(host) is loopback


def test_a_session_publishes_its_state_while_it_runs(tmp_path, array_info, fast_clock):
    from mne_rt.protocols import ThresholdProtocol

    nf = _make_rt_stream(tmp_path, montage="easycap-M1")
    nf.connect_to_array(_make_array_data(array_info, 30.0), array_info, n_repeat=np.inf)
    seen, stop = [], threading.Event()
    with SessionMonitor(0) as m:

        def poll():
            while not stop.is_set():
                seen.append(_get(m.url)[1])
                time.sleep(0.01)

        poller = threading.Thread(target=poll, daemon=True)
        poller.start()
        try:
            nf.record_main(
                duration=4.0,
                winsize=1.0,
                modality="sensor_power",
                viewers=[],
                outputs=[m],
                protocol=ThresholdProtocol(threshold=0.0),
                run=2,
            )
        finally:
            stop.set()
            poller.join()
            nf.save()
        final = _get(m.url)[1]
    running = [s for s in seen if s.get("status") == "running" and s["n_windows"] > 0]
    assert running, "no state read while the session ran"
    s = running[-1]
    assert s["run"] == 2 and s["modalities"] == ["sensor_power"]
    assert s["feedback"]["values"]["sensor_power"] is not None
    assert s["feedback"]["reward_rate"]["sensor_power"] == 1.0  # every value over 0
    assert s["feedback"]["rewarded"]["sensor_power"] is True  # the last window's
    assert set(s["quality"]) == {"flat", "noisy", "artifact_rate"}
    assert final["status"] == "ended"
    assert final["n_windows"] == len(nf.nf_data["sensor_power"])


def test_a_failed_read_mid_run_serves_this_runs_last_state(monitor):
    monitor._attach(lambda: {"status": "ended", "run": 1})
    monitor._detach()  # run 1 over
    reads = iter([{"status": "running", "run": 2, "n": 1}, RuntimeError("rolled back")])

    def source():
        r = next(reads)
        if isinstance(r, Exception):
            raise r
        return r

    monitor._attach(source)
    assert _get(monitor.url)[1]["n"] == 1
    assert _get(monitor.url)[1] == {"status": "running", "run": 2, "n": 1}  # not run 1's


def test_a_request_naming_another_host_is_refused(monitor):
    """A page elsewhere, rebound to this machine, names its own host."""
    assert _get(monitor.url, headers={"Host": "evil.example:80"})[0] == 403
    assert _get(monitor.url, headers={"Host": f"localhost:{monitor.port}"})[0] == 200


def test_the_token_is_not_logged(caplog):
    import logging

    logger = logging.getLogger("mne_rt")
    logger.addHandler(caplog.handler)
    level = logger.level
    logger.setLevel(logging.DEBUG)
    try:
        with SessionMonitor(0, token="s3cret") as m:
            _get(m.url + "?token=s3cret")
    finally:
        logger.removeHandler(caplog.handler)
        logger.setLevel(level)
    logged = " ".join(r.getMessage() for r in caplog.records)
    assert "/state" in logged and "s3cret" not in logged


@pytest.mark.parametrize("old", ["mne_rt", "mne_rt.monitor"])
def test_the_old_paths_still_give_it_with_a_warning(old):
    """It moved to mne_rt.viz in 1.4, as MNE keeps its viewers in mne.viz."""
    import importlib

    module = importlib.import_module(old)
    with pytest.warns(FutureWarning, match="use mne_rt.viz"):
        assert module.SessionMonitor is SessionMonitor
    with pytest.raises(AttributeError):
        importlib.import_module("mne_rt.monitor").not_there  # noqa: B018


def test_the_old_module_still_behaves_as_the_module(monkeypatch):
    """After import mne_rt alone; through a star import; and patched."""
    import subprocess
    import sys

    code = (
        "import warnings, mne_rt\n"
        "warnings.simplefilter('error')\n"
        "try:\n"
        "    mne_rt.monitor.SessionMonitor\n"
        "except FutureWarning:\n"
        "    pass\n"
        "else:\n"
        "    raise SystemExit('no warning')\n"
        "warnings.simplefilter('ignore')\n"
        "ns = {}\n"
        "exec('from mne_rt.monitor import *', ns)\n"
        "from mne_rt.viz import SessionMonitor\n"
        "assert ns['SessionMonitor'] is SessionMonitor, sorted(ns)\n"
        "ns = {}\n"
        "exec('from mne_rt.viz import *', ns)\n"
        "assert ns['SessionMonitor'] is SessionMonitor\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)

    import mne_rt.monitor as old
    from mne_rt.viz import monitor as new

    monkeypatch.setattr(old, "_network_address", lambda: "192.0.2.9")
    assert new._network_address() == "192.0.2.9"
