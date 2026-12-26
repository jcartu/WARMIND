from __future__ import annotations

import asyncio
from http.server import ThreadingHTTPServer
from pathlib import Path
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request

import pytest

from serve.scale_proxy import make_handler
from serve.warmind_gateway import (
    _install_shutdown_handlers,
    build_arg_parser,
    build_gateway_config,
    normalize_upstream_url,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_scale_proxy_rejects_truncated_request_body_with_400() -> None:
    handler = make_handler("http://127.0.0.1:9", 1.0, 5.0, client_read_timeout=2.0)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = srv.server_address[1]
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=5) as sock:
            sock.sendall(
                b"POST /v1/chat/completions HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: 100\r\n\r\n"
                b'{"short":1}'
            )
            sock.shutdown(socket.SHUT_WR)
            chunks = []
            while chunk := sock.recv(4096):
                chunks.append(chunk)
        response = b"".join(chunks)
        status_line = response.split(b"\r\n", 1)[0]
        assert status_line.startswith(b"HTTP/1.") and b" 400 " in status_line, status_line
        assert b"incomplete request body" in response, response[:200]
    finally:
        srv.shutdown()
        srv.server_close()


def test_gateway_cli_and_env_upstream_url_normalize_identically_once(monkeypatch) -> None:
    cfg_v1 = build_gateway_config(
        build_arg_parser().parse_args(["--upstream-url", "http://127.0.0.1:8000/v1/"])
    )
    assert cfg_v1.upstream_url == "http://127.0.0.1:8000"

    cfg_nested = build_gateway_config(
        build_arg_parser().parse_args(["--upstream-url", "http://127.0.0.1:8000/api/v1"])
    )
    assert cfg_nested.upstream_url == "http://127.0.0.1:8000/api"

    # CLI and FLARE_UPSTREAM_URL env var must normalize identically (once, not twice).
    double_v1 = "http://127.0.0.1:8000/api/v1/v1"
    monkeypatch.setenv("FLARE_UPSTREAM_URL", double_v1)
    cfg_env = build_gateway_config(build_arg_parser().parse_args([]))
    cfg_cli = build_gateway_config(build_arg_parser().parse_args(["--upstream-url", double_v1]))
    assert cfg_env.upstream_url == "http://127.0.0.1:8000/api/v1"
    assert cfg_cli.upstream_url == cfg_env.upstream_url

    # Authority named "v1" must never be stripped by URL path normalization.
    assert normalize_upstream_url("http://v1/") == "http://v1"
    assert normalize_upstream_url("http://127.0.0.1:8000/v10/") == "http://127.0.0.1:8000/v10"


def test_gateway_shutdown_signal_handlers_wire_stop_event() -> None:
    registered: dict[int, object] = {}

    class _FakeLoop:
        def add_signal_handler(self, sig: int, callback: object) -> None:
            registered[sig] = callback

    stop_event = asyncio.Event()
    _install_shutdown_handlers(_FakeLoop(), stop_event)  # type: ignore[arg-type]
    assert signal.SIGTERM in registered and signal.SIGINT in registered
    assert not stop_event.is_set()
    registered[signal.SIGTERM]()  # type: ignore[operator]
    assert stop_event.is_set()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX SIGTERM loop signal handlers only")
def test_gateway_subprocess_exits_cleanly_on_sigterm() -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    proc = subprocess.Popen(
        [
            sys.executable,
            str(REPO_ROOT / "serve" / "warmind_gateway.py"),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--upstream-url",
            "http://127.0.0.1:9",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # _run_server installs signal handlers before site.start(), so HTTP 200 on /health
        # confirms both readiness and active SIGTERM registration.
        deadline = time.monotonic() + 10.0
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                out, err = proc.communicate(timeout=2)
                pytest.fail(f"gateway exited prematurely rc={proc.returncode}\n{out}\n{err}")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=0.5) as resp:
                    if resp.status == 200:
                        ready = True
                        break
            except Exception:
                time.sleep(0.05)
        assert ready, "gateway /health did not become ready in time"

        proc.send_signal(signal.SIGTERM)
        rc = proc.wait(timeout=5.0)
        assert rc == 0, f"expected clean exit 0 on SIGTERM, got {rc}"
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5.0)
