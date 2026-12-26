#!/usr/bin/env python3
"""Zero-dependency HTTP reverse proxy for Full-Auto WARMIND DUO mode on Flare.

Injects `core_parameters.steering_scale = 1.0` (configurable via --steering-scale)
into JSON POST requests on /v1/chat/completions, /v1/completions, /v1/responses,
and /v1/messages when the caller does not explicitly set `steering_scale`.

Supports both standard JSON and Server-Sent Events (SSE) streaming responses
using only the Python 3 standard library.

Example:
  python3 scale_proxy.py --upstream 127.0.0.1:8000 --listen 127.0.0.1:8001 --steering-scale 1.0
"""

from __future__ import annotations

import argparse
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import socket
import threading
from typing import Any
from urllib.parse import urlsplit

INJECT_PATHS = frozenset(
    ("/v1/chat/completions", "/v1/completions", "/v1/responses", "/v1/messages")
)
HOP_BY_HOP = frozenset(
    (
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "trailers",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
    )
)


def parse_listen(listen: str) -> tuple[str, int]:
    """Parse host:port including IPv6 bracket notation like [::1]:8001."""
    if listen.startswith("["):
        if "]:" not in listen:
            raise ValueError(f"Invalid IPv6 listen address (expected [host]:port): {listen}")
        host_part, port_part = listen[1:].rsplit("]:", 1)
        return host_part, int(port_part)
    host_part, port_part = listen.rsplit(":", 1)
    return host_part, int(port_part)


def inject_steering_scale(body: bytes, default_scale: float) -> bytes:
    if not body:
        return body
    try:
        payload = json.loads(body.decode("utf-8"))
        if not isinstance(payload, dict):
            return body
        cp = payload.get("core_parameters")
        if cp is None:
            payload["core_parameters"] = {"steering_scale": default_scale}
        elif isinstance(cp, dict) and "steering_scale" not in cp:
            cp["steering_scale"] = default_scale
        else:
            return body
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")
    except Exception:
        return body


def make_handler(
    upstream_url: str,
    default_scale: float,
    timeout: float,
    max_body_bytes: int = 64 * 1024 * 1024,
    client_read_timeout: float = 60.0,
):
    if "://" not in upstream_url:
        upstream_url = f"http://{upstream_url}"
    parsed = urlsplit(upstream_url)
    use_https = parsed.scheme == "https"
    up_host = parsed.hostname or "127.0.0.1"
    up_port = parsed.port or (443 if use_https else 80)
    up_prefix = parsed.path.rstrip("/")

    class ScaleProxyHandler(BaseHTTPRequestHandler):
        # HTTP/1.0 cleanly terminates SSE streams on EOF without chunked framing mismatches.
        protocol_version = "HTTP/1.0"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json_error(self, code: int, message: str) -> None:
            err = json.dumps({"error": message}).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(err)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(err)

        def _forward(self, method: str) -> None:
            try:
                self.connection.settimeout(client_read_timeout)
            except OSError:
                pass

            # Reject any Transfer-Encoding (even paired with Content-Length) to prevent smuggling.
            te_headers = self.headers.get_all("Transfer-Encoding") or []
            if te_headers:
                self._send_json_error(411, "scale_proxy requires Content-Length (Transfer-Encoding unsupported)")
                return

            cl_headers = self.headers.get_all("Content-Length") or []
            if len(cl_headers) > 1:
                self._send_json_error(400, "multiple Content-Length headers are not allowed")
                return
            body = b""
            if cl_headers:
                raw_len = cl_headers[0].strip()
                if not raw_len.isdigit():
                    self._send_json_error(400, "invalid Content-Length header")
                    return
                nbytes = int(raw_len)
                if nbytes > max_body_bytes:
                    self._send_json_error(413, f"request body exceeds limit ({max_body_bytes} bytes)")
                    return
                try:
                    body = self.rfile.read(nbytes) if nbytes > 0 else b""
                except (TimeoutError, socket.timeout, OSError):
                    self._send_json_error(408, "client request body read timed out")
                    return
                if len(body) != nbytes:
                    self._send_json_error(
                        400,
                        f"incomplete request body: expected {nbytes} bytes, got {len(body)}",
                    )
                    return

            req_parts = urlsplit(self.path)
            target_path = f"{up_prefix}{req_parts.path}"
            if req_parts.query:
                target_path = f"{target_path}?{req_parts.query}"

            if method == "POST" and req_parts.path in INJECT_PATHS and body:
                body = inject_steering_scale(body, default_scale)

            conn_tokens = {
                tok.strip().lower()
                for val in (self.headers.get_all("Connection") or [])
                for tok in val.split(",")
                if tok.strip()
            }
            fwd_headers: dict[str, str] = {}
            for k, v in self.headers.items():
                lk = k.lower()
                if lk in HOP_BY_HOP or lk in conn_tokens:
                    continue
                if k in fwd_headers:
                    fwd_headers[k] = f"{fwd_headers[k]}, {v}"
                else:
                    fwd_headers[k] = v
            if body:
                fwd_headers["Content-Length"] = str(len(body))
            fwd_headers["Connection"] = "close"

            try:
                self.connection.settimeout(timeout)
            except OSError:
                pass

            conn_cls = http.client.HTTPSConnection if use_https else http.client.HTTPConnection
            conn = conn_cls(up_host, up_port, timeout=timeout)
            headers_sent = False
            try:
                conn.request(method, target_path, body=body if body else None, headers=fwd_headers)
                resp = conn.getresponse()
                ct = resp.getheader("Content-Type", "")
                is_stream = "text/event-stream" in ct.lower()
                resp_conn_tokens = {
                    tok.strip().lower()
                    for k, v in resp.getheaders()
                    if k.lower() == "connection"
                    for tok in v.split(",")
                    if tok.strip()
                }
                if is_stream:
                    self.send_response(resp.status, resp.reason)
                    for k, v in resp.getheaders():
                        lk = k.lower()
                        if lk in HOP_BY_HOP or lk in resp_conn_tokens:
                            continue
                        self.send_header(k, v)
                    self.send_header("Connection", "close")
                    self.end_headers()
                    headers_sent = True
                    if method != "HEAD":
                        while True:
                            chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            self.wfile.flush()
                else:
                    # Read full body BEFORE sending status/headers so upstream errors still emit clean 502!
                    data = b"" if method == "HEAD" else resp.read()
                    up_cl = resp.getheader("Content-Length")
                    self.send_response(resp.status, resp.reason)
                    for k, v in resp.getheaders():
                        lk = k.lower()
                        if lk in HOP_BY_HOP or lk in resp_conn_tokens:
                            continue
                        self.send_header(k, v)
                    if method == "HEAD":
                        if up_cl is not None:
                            self.send_header("Content-Length", up_cl)
                    else:
                        self.send_header("Content-Length", str(len(data)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    headers_sent = True
                    if data:
                        self.wfile.write(data)
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as exc:
                if not headers_sent:
                    try:
                        self._send_json_error(502, f"scale_proxy upstream error: {exc}")
                    except OSError:
                        pass
            finally:
                conn.close()

        def do_GET(self) -> None:  # noqa: N802
            self._forward("GET")

        def do_HEAD(self) -> None:  # noqa: N802
            self._forward("HEAD")

        def do_POST(self) -> None:  # noqa: N802
            self._forward("POST")

        def do_PUT(self) -> None:  # noqa: N802
            self._forward("PUT")

        def do_PATCH(self) -> None:  # noqa: N802
            self._forward("PATCH")

        def do_DELETE(self) -> None:  # noqa: N802
            self._forward("DELETE")

        def do_OPTIONS(self) -> None:  # noqa: N802
            self._forward("OPTIONS")

    return ScaleProxyHandler


def self_test() -> None:
    import urllib.request

    assert parse_listen("127.0.0.1:8001") == ("127.0.0.1", 8001)
    assert parse_listen("[::1]:8001") == ("::1", 8001)
    # Lone surrogate JSON must not raise
    surrogate = b'{"model":"m","text":"\\ud83d"}'
    assert inject_steering_scale(surrogate, 1.0) == surrogate

    class MockFlare(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_HEAD(self) -> None:  # noqa: N802
            self.send_response(200)
            self.send_header("Content-Length", "42")
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            n = int(self.headers.get("Content-Length", "0"))
            doc = json.loads(self.rfile.read(n).decode("utf-8"))
            if doc.get("stream"):
                payload = f"data: {json.dumps(doc)}\n\ndata: [DONE]\n\n".encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                payload = json.dumps(doc).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

    backend = ThreadingHTTPServer(("127.0.0.1", 0), MockFlare)
    bport = backend.server_address[1]
    threading.Thread(target=backend.serve_forever, daemon=True).start()

    proxy = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(f"127.0.0.1:{bport}", 1.0, 30.0, max_body_bytes=1024))
    pport = proxy.server_address[1]
    threading.Thread(target=proxy.serve_forever, daemon=True).start()

    try:
        # 1. Default JSON injection
        req1 = urllib.request.Request(
            f"http://127.0.0.1:{pport}/v1/chat/completions",
            data=json.dumps({"model": "WARMIND-Qwen4-35B-A3B-DUO", "messages": []}).encode(),
            headers={"Content-Type": "application/json"},
        )
        out1 = json.loads(urllib.request.urlopen(req1).read())
        assert out1["core_parameters"] == {"steering_scale": 1.0}, out1

        # 2. Explicit 0.0 override preserved
        req2 = urllib.request.Request(
            f"http://127.0.0.1:{pport}/v1/messages",
            data=json.dumps({"model": "WARMIND-Qwen4-35B-A3B-DUO", "core_parameters": {"steering_scale": 0.0}}).encode(),
            headers={"Content-Type": "application/json"},
        )
        out2 = json.loads(urllib.request.urlopen(req2).read())
        assert out2["core_parameters"] == {"steering_scale": 0.0}, out2

        # 3. SSE streaming + injection
        req3 = urllib.request.Request(
            f"http://127.0.0.1:{pport}/v1/chat/completions",
            data=json.dumps({"model": "WARMIND-Qwen4-35B-A3B-DUO", "stream": True}).encode(),
            headers={"Content-Type": "application/json"},
        )
        raw3 = urllib.request.urlopen(req3).read().decode("utf-8")
        assert '"steering_scale": 1.0' in raw3 and "[DONE]" in raw3, raw3

        # 4. Chunked POST (even with Content-Length) rejected with 411
        conn = http.client.HTTPConnection("127.0.0.1", pport, timeout=10)
        conn.putrequest("POST", "/v1/chat/completions")
        conn.putheader("Transfer-Encoding", "chunked")
        conn.putheader("Content-Length", "5")
        conn.endheaders()
        conn.send(b"0\r\n\r\n")
        assert conn.getresponse().status == 411
        conn.close()

        # 5. Oversized body rejected with 413
        conn2 = http.client.HTTPConnection("127.0.0.1", pport, timeout=10)
        conn2.putrequest("POST", "/v1/chat/completions")
        conn2.putheader("Content-Length", "2048")
        conn2.endheaders()
        assert conn2.getresponse().status == 413
        conn2.close()

        # 6. HEAD preserves Content-Length
        conn3 = http.client.HTTPConnection("127.0.0.1", pport, timeout=10)
        conn3.request("HEAD", "/v1/models")
        r6 = conn3.getresponse()
        assert r6.status == 200 and r6.getheader("Content-Length") == "42"
        conn3.close()
        print("SCALE_PROXY_SELF_TEST_PASS")
    finally:
        proxy.shutdown()
        backend.shutdown()


def main() -> None:
    ap = argparse.ArgumentParser(description="Zero-dependency Full-Auto WARMIND DUO steering proxy for Flare.")
    ap.add_argument("--upstream", default="127.0.0.1:8000", help="Upstream Flare server host:port or URL")
    ap.add_argument("--listen", default="127.0.0.1:8001", help="Host:port to bind (default 127.0.0.1:8001)")
    ap.add_argument(
        "--steering-scale",
        "--scale",
        dest="scale",
        type=float,
        default=1.0,
        help="Default steering_scale injected in [0.0, 1.0] (default 1.0)",
    )
    ap.add_argument("--timeout", type=float, default=1800.0, help="Upstream socket timeout seconds")
    ap.add_argument("--max-body-bytes", type=int, default=64 * 1024 * 1024, help="Max request body bytes (default 64 MiB)")
    ap.add_argument("--self-test", action="store_true", help="Run built-in unit self-test and exit")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    if not math.isfinite(args.scale) or not (0.0 <= args.scale <= 1.0):
        raise SystemExit(f"ERROR: --steering-scale must be finite and within [0.0, 1.0], got {args.scale}")

    host, port = parse_listen(args.listen)
    if ":" in host:
        class LocalHTTPServer(ThreadingHTTPServer):
            address_family = socket.AF_INET6
            request_queue_size = 128
    else:
        class LocalHTTPServer(ThreadingHTTPServer):
            request_queue_size = 128

    server = LocalHTTPServer(
        (host, port),
        make_handler(args.upstream, args.scale, args.timeout, max_body_bytes=args.max_body_bytes),
    )
    print(f"[scale_proxy] http://{host}:{port} -> {args.upstream} (default steering_scale={args.scale})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
