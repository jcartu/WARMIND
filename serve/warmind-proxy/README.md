# warmind-proxy

Standalone compiled Rust HTTP/1.1 and SSE reverse proxy for Full-Auto WARMIND DUO steering on Flare.

Injects `core_parameters.steering_scale` into JSON `POST` requests on `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/messages` whenever the caller omits `steering_scale`, while preserving explicit caller values (such as `0.0` for stock mode) and forwarding all nested JSON values (`messages`, `tools`, `response_format`, floats, large integers, and escapes) byte-for-byte.

## Features

- Single stripped native binary (`1.8 MB` on Linux x86_64) linking only standard system C/math/unwind libraries (`#![forbid(unsafe_code)]`, `rust-version = "1.88"`, MIT licensed, reproducible `Cargo.lock`).
- CLI flags matching `serve/scale_proxy.py` (`--listen`, `--upstream`, `--scale` / `--steering-scale`, `--max-body-bytes`, `--timeout-secs`) plus repeatable per-model default overrides (`--model-scale NAME=VAL`). `--timeout-secs` caps upstream response header latency (with connect timeout capped at `min(timeout_secs, 30 s)`), not long-running SSE body streaming.
- Unbuffered SSE streaming passthrough (chunks are flushed as received over `TCP_NODELAY` sockets with HTTP/1.1 keep-alive connection pooling, 30 s client header/idle read timeout, 60 s client body read deadline on buffered JSON injection endpoints returning HTTP `408`, and background idle upstream pool reaping).
- Top-level borrowed `serde_json::value::RawValue` injection with O(1) amortized duplicate-key tracking: avoids nested DOM expansion and borrows nested values (`messages`, `tools`, `response_format`, floats, >64-bit integers, escapes) directly from the request buffer byte-for-byte (only top-level duplicate keys collapse; invalid or compressed JSON and non-canonical path variants fail open to upstream so Flare returns its native response).
- Transparent passthrough for `/v1/models` (GET and HEAD), `/health`, `/metrics`, query strings, upstream base-path prefixes, non-injection POST bodies, and upstream 4xx/5xx error responses.
- RFC 9110 hop-by-hop and `Connection`-nominated header stripping in both directions, upstream `Host` header rewriting, bounded 5 s graceful shutdown drain on `SIGINT`/`SIGTERM` (dropping the listening socket before draining), and RFC 9112 section 6.3 handling of `Transfer-Encoding` + `Content-Length` requests via `hyper >= 1.12` (discarding `Content-Length`, framing strictly by `Transfer-Encoding`, and sending `connection: close` in both header orders).
- Request body cap (`--max-body-bytes`, default `64 MiB`): returns HTTP `413` for oversized bodies on buffered JSON injection endpoints (both `Content-Length` and chunked) and on any request declaring `Content-Length`. Unbuffered streaming requests to non-injection paths without a `Content-Length` header stream directly to upstream without buffering.

## Build

```bash
cargo build --release --locked
```

The compiled binary is written to `target/release/warmind-proxy`.

## Usage

```bash
# Default: listen on 127.0.0.1:8001, forward to 127.0.0.1:8000, inject steering_scale=1.0
./target/release/warmind-proxy \
  --listen 127.0.0.1:8001 \
  --upstream 127.0.0.1:8000 \
  --scale 1.0

# With per-model default overrides (explicit caller steering_scale still wins)
./target/release/warmind-proxy \
  --listen 127.0.0.1:8001 \
  --upstream http://127.0.0.1:8000 \
  --scale 1.0 \
  --model-scale WARMIND-Qwen4-35B-A3B-DUO=1.0 \
  --model-scale qwen4-stock=0.0
```

## Synthetic Loopback Benchmark vs `serve/scale_proxy.py`

Reproducible via the included harness (`examples/bench.rs`) on Linux x86_64 loopback (`rustc 1.100.1`, `Python 3.14.10`, 100% CPU, zero GPU; isolates pure proxy overhead against an identical local `hyper` mock HTTP/1.1 + SSE upstream). Every proxied request verifies `x-steered: 1` (confirming `core_parameters.steering_scale == 1.0` reached the upstream), and every SSE request verifies `content-type: text/event-stream` and all `129` SSE events (`128` token chunks + `[DONE]`):

```bash
cargo run --release --locked --example bench -- target/release/warmind-proxy ../scale_proxy.py
```

| Workload | Concurrency | Target | Throughput (req/s) | p50 E2E (ms) | p95 E2E (ms) | p50 First (ms) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| JSON POST (`steering_scale=1.0` verified) | C=1 (N=2000) | Direct upstream | 34,732.7 | 0.029 | 0.030 | 0.028 |
| JSON POST (`steering_scale=1.0` verified) | C=1 (N=2000) | `warmind-proxy` (Rust) | 15,604.1 | 0.063 | 0.070 | 0.063 |
| JSON POST (`steering_scale=1.0` verified) | C=1 (N=2000) | `scale_proxy.py` (Python) | 1,860.3 | 0.501 | 0.865 | 0.487 |
| JSON POST (`steering_scale=1.0` verified) | C=16 (N=3200) | Direct upstream | 257,686.5 | 0.053 | 0.082 | 0.052 |
| JSON POST (`steering_scale=1.0` verified) | C=16 (N=3200) | `warmind-proxy` (Rust) | 159,333.3 | 0.095 | 0.124 | 0.094 |
| JSON POST (`steering_scale=1.0` verified) | C=16 (N=3200) | `scale_proxy.py` (Python) | 1,851.8 | 8.584 | 9.949 | 8.342 |
| SSE POST (129 verified events) | C=1 (N=400) | Direct upstream | 7,454.7 | 0.132 | 0.158 | 0.059 |
| SSE POST (129 verified events) | C=1 (N=400) | `warmind-proxy` (Rust) | 1,326.4 | 0.733 | 0.909 | 0.100 |
| SSE POST (129 verified events) | C=1 (N=400) | `scale_proxy.py` (Python) | 901.0 | 1.057 | 1.421 | 0.480 |
| SSE POST (129 verified events) | C=8 (N=800) | Direct upstream | 55,577.0 | 0.132 | 0.172 | 0.038 |
| SSE POST (129 verified events) | C=8 (N=800) | `warmind-proxy` (Rust) | 10,807.5 | 0.717 | 0.832 | 0.092 |
| SSE POST (129 verified events) | C=8 (N=800) | `scale_proxy.py` (Python) | 537.7 | 14.486 | 18.946 | 1.351 |

Notes:
- Single-run synthetic loopback measurements (not live GPU inference). `p50 First` measures time to response headers on non-streaming JSON POSTs and time to first non-empty SSE chunk (TTFB) on streaming POSTs. At C=8 and C=16, the multi-threaded Tokio runtime also scales across cores relative to single-process Python `ThreadingHTTPServer`.
- Compared with `scale_proxy.py`, `warmind-proxy` achieves `8.4x` higher throughput and `8.0x` lower p50 latency at C=1 JSON (`0.063 ms` vs `0.501 ms`), `86.0x` higher throughput and `90.4x` lower p50 latency at C=16 JSON (`0.095 ms` vs `8.584 ms`), `1.47x` higher throughput and `4.8x` faster TTFB at C=1 SSE (`0.100 ms` vs `0.480 ms`), and `20.1x` higher throughput, `20.2x` lower E2E latency, and `14.7x` faster TTFB at C=8 SSE (`0.092 ms` vs `1.351 ms`).
- Loopback-first design: only `http://` upstreams are supported and there is no hard concurrent-connection cap (client header/idle reads time out after 30 s, and buffered JSON injection body reads time out after 60 s). Place a reverse proxy / TLS terminator in front if exposing outside localhost.

## Testing

```bash
cargo fmt --check
cargo clippy --all-targets --release -- -D warnings
cargo test --release --locked
```
