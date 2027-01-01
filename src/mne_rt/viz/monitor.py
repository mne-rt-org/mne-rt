"""A session's state, read-only over HTTP, for an operator outside the room."""

from __future__ import annotations

import base64
import functools
import hashlib
import hmac
import ipaddress
import json
import math
import re
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Callable, Optional, Union
from urllib.parse import parse_qs, urlsplit

from mne_rt._logging import logger, set_log_level, verbose


def _clean(obj):
    """JSON-safe: NaN and infinities as null, numpy scalars as Python ones."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if hasattr(obj, "item") and not isinstance(obj, (str, bytes)):  # numpy scalar
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


@functools.lru_cache(maxsize=1)
def _page() -> tuple[bytes, str]:
    """The browser page, in the viewers' colours, and the Content-Security-Policy
    that lets its own inline style and script run, and nothing else."""
    from mne_rt.viz import _panel, _theme

    html = resources.files("mne_rt").joinpath("data", "monitor_page.html").read_text("utf-8")
    colors = {
        "BG": _theme.BG, "PANEL": _panel.BG, "BORDER": _panel.BORDER, "TEXT": _panel.TEXT,
        "DIM": _panel.DIM, "VALUE": _panel.VALUE, "ACCENT": _panel.ACCENT,
        "GOOD": _panel.GOOD, "FLAT": _panel.FLAT, "NOISY": _panel.NOISY,
        "HEADING": _theme.LABEL_TEXT,
    }  # fmt: skip
    for name, value in colors.items():
        html = html.replace("{{%s}}" % name, value)

    def digest(tag: str) -> str:
        body = re.search(rf"<{tag}>(.*?)</{tag}>", html, re.S).group(1)
        return "'sha256-%s'" % base64.b64encode(hashlib.sha256(body.encode()).digest()).decode()

    csp = (
        f"default-src 'none'; style-src {digest('style')}; script-src {digest('script')}; "
        "connect-src 'self'; img-src 'self'; base-uri 'none'; form-action 'none'; "
        "frame-ancestors 'none'"
    )
    return html.encode("utf-8"), csp


def _network_address() -> str:
    """This machine's address on its network, the one others reach it by; the
    loopback when it has none. Choosing a route sends nothing."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.254.254.254", 1))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


class _Server(ThreadingHTTPServer):
    """A port to itself: on Windows, SO_REUSEADDR (which HTTPServer sets) lets a
    second server bind a port in use, and the two then share its requests."""

    if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):  # Windows
        allow_reuse_address = False

        def server_bind(self):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            super().server_bind()


class SessionMonitor:
    """Serve a session's state read-only over HTTP while it runs.

    Pass it to :meth:`~mne_rt.RTStream.record_main` in ``outputs``, as the OSC
    and LSL senders are: while the session runs, ``GET /state`` returns its
    state as JSON (its clock, each feature's value, threshold and reward rate
    and its last windows, the condition, whether the operator paused the
    feedback, channels flat or noisy, and the operator's marks and notes), and
    ``GET /`` a page that shows it in a browser, updated every second
    (:attr:`page_url`). Nothing can be changed through either. Between
    sessions it answers with the last one's final state, so one monitor
    serves several runs on one address.

    It is built on Python's own HTTP server and runs in a thread of its own:
    a request never waits for the session, nor the session for a request.

    Parameters
    ----------
    port : int
        The port to listen on; ``0`` for any free one (see :attr:`port`).
    host : str
        The address to listen on. The default, ``"127.0.0.1"``, is this
        machine only; ``"0.0.0.0"`` is every network it is on, for an
        operator at another computer, and then a ``token`` is advised.
    token : str | None
        If given, a request for the state must carry it, as ``?token=...`` or
        an ``Authorization: Bearer ...`` header. The page itself holds nothing
        of the session; opened with ``?token=...``, it sends the token with
        each request, and keeps it for a reload of its tab.
    verbose : bool | str | int | None
        Control verbosity of the logging output.

    Notes
    -----
    The state is sent unencrypted (HTTP). On a network others share, it is
    readable by anyone who can see the traffic, token or not.

    .. versionadded:: 1.4.0

    Examples
    --------
    ::

        with SessionMonitor(8765) as monitor:
            nf.record_main(duration=300, modality="sensor_power", outputs=[monitor])

    and, from the same machine, open ``http://127.0.0.1:8765/`` in a browser
    (with a token, ``http://127.0.0.1:8765/?token=...``), or read the state
    with ``curl http://127.0.0.1:8765/state``.
    """

    @verbose
    def __init__(
        self,
        port: int = 8765,
        host: str = "127.0.0.1",
        token: Optional[str] = None,
        verbose: Union[bool, str, int, None] = None,
    ) -> None:
        set_log_level(verbose)
        if not isinstance(port, int) or isinstance(port, bool) or not 0 <= port <= 65535:
            raise ValueError(f"port must be an integer from 0 to 65535, got {port!r}.")
        if token is not None and not str(token):
            raise ValueError("token must not be empty; None for no token.")
        self._token = None if token is None else str(token)
        self._lock = threading.Lock()
        self._source: Optional[Callable[[], dict]] = None
        self._last: dict = {"status": "waiting"}
        self._good: Optional[dict] = None  # the running session's last state read
        self._server = _Server((host, port), self._handler())
        self._server.daemon_threads = True
        self._host = host
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True
        )
        self._thread.start()
        if not _is_loopback(host):
            logger.warning(
                "SessionMonitor: %s is reachable from other computers%s.",
                self.url,
                "" if self._token else "; anyone who can reach it can read the session (token=)",
            )
        logger.info("SessionMonitor: the session at %s (its state at %s)", self.page_url, self.url)

    @property
    def port(self) -> int:
        """The port it listens on (the one chosen when given ``0``)."""
        return self._server.server_address[1]

    @property
    def url(self) -> str:
        """The state's address."""
        return f"{self.page_url}state"

    @property
    def page_url(self) -> str:
        """The address of the page that shows the state in a browser. Listening on
        every network (``"0.0.0.0"``), it is this machine's address on its own,
        for the computer outside the room."""
        host = _network_address() if self._host in ("", "0.0.0.0") else self._host
        if ":" in host:  # IPv6
            host = f"[{host}]"
        return f"http://{host}:{self.port}/"

    def state(self) -> dict:
        """The state served now: the running session's, or the last one's."""
        with self._lock:
            source, last, good = self._source, self._last, self._good
        if source is None:
            return last
        try:
            state = _clean(source())
        except Exception:  # read mid-change: this session's last state, not the last one's
            logger.debug("SessionMonitor: state not read.", exc_info=True)
            return good if good is not None else {"status": "running"}
        with self._lock:
            if self._source is source:
                self._good = state
        return state

    def close(self) -> None:
        """Stop serving and free the port."""
        if self._thread.is_alive():
            self._server.shutdown()
            self._thread.join(timeout=2.0)
        self._server.server_close()

    def __enter__(self) -> "SessionMonitor":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __repr__(self) -> str:
        return f"<SessionMonitor {self.url}>"

    # Called by record_main

    def _attach(self, source: Callable[[], dict]) -> None:
        with self._lock:
            self._source, self._good = source, None

    def _detach(self) -> None:
        """Keep the session's final state, served until the next one."""
        final = self.state()
        if final.get("status") == "running":
            final = {**final, "status": "ended"}
        with self._lock:
            self._source, self._last, self._good = None, final, None

    def _handler(self):
        monitor = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "MNE-RT"
            sys_version = ""

            def log_message(self, format, *args):  # noqa: A002 (the base class's name)
                # Without the token: a debug log is no place for it.
                logger.debug(
                    "SessionMonitor: %s", re.sub(r"token=[^&\s]*", "token=***", format % args)
                )

            def _send(self, code: int, body, content_type="application/json", csp=None):
                data = (
                    body if isinstance(body, bytes) else json.dumps(body, allow_nan=False).encode()
                )
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                if csp is not None:
                    self.send_header("Content-Security-Policy", csp)
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)

            def _allowed(self, query: dict) -> bool:
                if monitor._token is None:
                    return True
                given = query.get("token", [""])[0]
                auth = self.headers.get("Authorization", "")
                if auth.startswith("Bearer "):
                    given = auth[len("Bearer ") :]
                return hmac.compare_digest(given.encode(), monitor._token.encode())

            def _local_host(self) -> bool:
                """On this machine only, a page elsewhere can still reach it by
                DNS rebinding: its requests name another host."""
                if not _is_loopback(monitor._host):
                    return True
                host = self.headers.get("Host", "")
                name = host[1 : host.index("]")] if host.startswith("[") else host.rsplit(":", 1)[0]
                return _is_loopback(name)

            def do_GET(self):  # noqa: N802 (the base class's name)
                url = urlsplit(self.path)
                if not self._local_host():
                    self._send(403, {"error": "not this machine's address"})
                elif url.path == "/":  # holds nothing of the session: no token needed
                    page, csp = _page()
                    self._send(200, page, "text/html; charset=utf-8", csp)
                elif not self._allowed(parse_qs(url.query)):
                    self._send(401, {"error": "a token is needed"})
                elif url.path == "/state":
                    self._send(200, monitor.state())
                else:
                    self._send(404, {"error": f"no {url.path}"})

            do_HEAD = do_GET

            def _read_only(self):
                self._send(405, {"error": "read-only"})

            do_POST = do_PUT = do_DELETE = do_PATCH = _read_only

        return Handler
