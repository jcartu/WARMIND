#![forbid(unsafe_code)]

use std::convert::Infallible;
use std::pin::Pin;
use std::process::{Child, Command, Stdio};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::header::{CONTENT_TYPE, HeaderValue};
use http::{Method, Request, Response};
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Full};
use hyper::body::{Body, Frame, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::{TokioExecutor, TokioIo};
use serde_json::Value;
use tokio::net::TcpListener;
use tokio::sync::oneshot;

const SSE_TOKEN_CHUNKS: usize = 128;

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

struct SseStream {
    remaining: usize,
    chunk: Bytes,
    sent_done: bool,
}

impl Body for SseStream {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        if self.remaining > 0 {
            self.remaining -= 1;
            return Poll::Ready(Some(Ok(Frame::data(self.chunk.clone()))));
        }
        if !self.sent_done {
            self.sent_done = true;
            return Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(
                b"data: [DONE]\n\n",
            )))));
        }
        Poll::Ready(None)
    }
}

async fn spawn_fast_upstream() -> (std::net::SocketAddr, oneshot::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, mut rx) = oneshot::channel::<()>();
    let sse_chunk = Bytes::from_static(
        b"data: {\"id\":\"cmpl\",\"choices\":[{\"delta\":{\"content\":\"tok\"}}]}\n\n",
    );
    let json_reply_steered = Bytes::from_static(
        br#"{"id":"cmpl","steered":true,"choices":[{"message":{"role":"assistant","content":"ok"}}]}"#,
    );
    let json_reply_direct = Bytes::from_static(
        br#"{"id":"cmpl","steered":false,"choices":[{"message":{"role":"assistant","content":"ok"}}]}"#,
    );

    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut rx => break,
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else { break };
                    let _ = stream.set_nodelay(true);
                    let io = TokioIo::new(stream);
                    let sse_chunk = sse_chunk.clone();
                    let json_reply_steered = json_reply_steered.clone();
                    let json_reply_direct = json_reply_direct.clone();
                    tokio::spawn(async move {
                        let svc = service_fn(move |req: Request<Incoming>| {
                            let sse_chunk = sse_chunk.clone();
                            let json_reply_steered = json_reply_steered.clone();
                            let json_reply_direct = json_reply_direct.clone();
                            async move {
                                let raw = req.into_body().collect().await.unwrap().to_bytes();
                                let parsed: Value = serde_json::from_slice(&raw)
                                    .expect("mock upstream received non-JSON body");
                                let is_stream = parsed
                                    .get("stream")
                                    .and_then(Value::as_bool)
                                    .unwrap_or(false);
                                let steered = parsed
                                    .get("core_parameters")
                                    .and_then(|cp| cp.get("steering_scale"))
                                    .and_then(Value::as_f64)
                                    .is_some_and(|v| (v - 1.0).abs() < 1e-9);
                                if is_stream {
                                    let body: BoxBody<Bytes, Infallible> = SseStream {
                                        remaining: SSE_TOKEN_CHUNKS,
                                        chunk: sse_chunk,
                                        sent_done: false,
                                    }
                                    .boxed();
                                    let mut resp = Response::new(body);
                                    resp.headers_mut().insert(
                                        CONTENT_TYPE,
                                        HeaderValue::from_static("text/event-stream"),
                                    );
                                    resp.headers_mut().insert(
                                        "x-steered",
                                        HeaderValue::from_static(if steered { "1" } else { "0" }),
                                    );
                                    Ok::<_, Infallible>(resp)
                                } else {
                                    let body: BoxBody<Bytes, Infallible> = Full::new(if steered {
                                        json_reply_steered
                                    } else {
                                        json_reply_direct
                                    })
                                    .boxed();
                                    let mut resp = Response::new(body);
                                    resp.headers_mut().insert(
                                        CONTENT_TYPE,
                                        HeaderValue::from_static("application/json"),
                                    );
                                    resp.headers_mut().insert(
                                        "x-steered",
                                        HeaderValue::from_static(if steered { "1" } else { "0" }),
                                    );
                                    Ok(resp)
                                }
                            }
                        });
                        let _ = http1::Builder::new().serve_connection(io, svc).await;
                    });
                }
            }
        }
    });
    (addr, tx)
}

fn pct(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

async fn run_bench(
    label: &str,
    target: &str,
    payload: Bytes,
    concurrency: usize,
    total_reqs: usize,
    stream: bool,
    expect_steered: bool,
) {
    let mut conn = HttpConnector::new();
    conn.set_nodelay(true);
    let client: Client<HttpConnector, Full<Bytes>> = Client::builder(TokioExecutor::new())
        .pool_max_idle_per_host(concurrency * 2)
        .build(conn);

    for _ in 0..20 {
        let req = Request::builder()
            .method(Method::POST)
            .uri(format!("http://{target}/v1/chat/completions"))
            .header(CONTENT_TYPE, "application/json")
            .body(Full::new(payload.clone()))
            .unwrap();
        let resp = client.request(req).await.unwrap();
        assert_eq!(resp.status().as_u16(), 200);
        let steered_hdr = resp
            .headers()
            .get("x-steered")
            .and_then(|v| v.to_str().ok());
        assert_eq!(
            steered_hdr,
            Some(if expect_steered { "1" } else { "0" }),
            "{label}: unexpected x-steered header"
        );
        let _ = resp.into_body().collect().await.unwrap();
    }

    let per_worker = total_reqs / concurrency;
    let started = Instant::now();
    let mut handles = Vec::with_capacity(concurrency);
    for _ in 0..concurrency {
        let client = client.clone();
        let target = target.to_string();
        let payload = payload.clone();
        handles.push(tokio::spawn(async move {
            let mut lats = Vec::with_capacity(per_worker);
            let mut ttfbs = Vec::with_capacity(per_worker);
            for _ in 0..per_worker {
                let t0 = Instant::now();
                let req = Request::builder()
                    .method(Method::POST)
                    .uri(format!("http://{target}/v1/chat/completions"))
                    .header(CONTENT_TYPE, "application/json")
                    .body(Full::new(payload.clone()))
                    .unwrap();
                let resp = client.request(req).await.unwrap();
                let hdr_ms = t0.elapsed().as_secs_f64() * 1000.0;
                assert_eq!(resp.status().as_u16(), 200);
                let steered_hdr = resp
                    .headers()
                    .get("x-steered")
                    .and_then(|v| v.to_str().ok());
                assert_eq!(steered_hdr, Some(if expect_steered { "1" } else { "0" }));
                if stream {
                    let ct = resp
                        .headers()
                        .get(CONTENT_TYPE)
                        .and_then(|v| v.to_str().ok())
                        .unwrap_or("");
                    assert!(
                        ct.starts_with("text/event-stream"),
                        "expected text/event-stream, got {ct:?}"
                    );
                    let mut body = resp.into_body();
                    let mut got_first = false;
                    let mut all = Vec::with_capacity(10_000);
                    while let Some(frame) = body.frame().await {
                        let data = frame.unwrap().into_data().unwrap();
                        if !got_first && !data.is_empty() {
                            ttfbs.push(t0.elapsed().as_secs_f64() * 1000.0);
                            got_first = true;
                        }
                        all.extend_from_slice(&data);
                    }
                    let text = std::str::from_utf8(&all).unwrap();
                    let events =
                        text.matches("\ndata: ").count() + usize::from(text.starts_with("data: "));
                    assert_eq!(
                        events,
                        SSE_TOKEN_CHUNKS + 1,
                        "expected {} SSE events, got {events}",
                        SSE_TOKEN_CHUNKS + 1
                    );
                    assert!(text.ends_with("data: [DONE]\n\n"));
                } else {
                    ttfbs.push(hdr_ms);
                    let body = resp.into_body().collect().await.unwrap().to_bytes();
                    assert!(body.windows(8).any(|w| w == b"\"steered"));
                }
                lats.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            (lats, ttfbs)
        }));
    }

    let mut all_lats = Vec::with_capacity(total_reqs);
    let mut all_ttfbs = Vec::with_capacity(total_reqs);
    for h in handles {
        let (l, t) = h.await.unwrap();
        all_lats.extend(l);
        all_ttfbs.extend(t);
    }
    let wall = started.elapsed().as_secs_f64();
    all_lats.sort_by(|a, b| a.total_cmp(b));
    all_ttfbs.sort_by(|a, b| a.total_cmp(b));
    let rps = (all_lats.len() as f64) / wall;
    println!(
        "{label:<28} | C={concurrency:<2} N={:<4} | rps={rps:8.1} | p50={:6.3}ms p95={:6.3}ms p99={:6.3}ms | first_p50={:6.3}ms",
        all_lats.len(),
        pct(&all_lats, 0.50),
        pct(&all_lats, 0.95),
        pct(&all_lats, 0.99),
        pct(&all_ttfbs, 0.50),
    );
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

async fn wait_port(port: u16) {
    for _ in 0..100 {
        if tokio::net::TcpStream::connect(("127.0.0.1", port))
            .await
            .is_ok()
        {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    panic!("port {port} never came up");
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: bench <warmind-proxy-bin> <scale_proxy.py>");
        std::process::exit(2);
    }
    let rust_bin = &args[1];
    let py_proxy = &args[2];

    let (up_addr, up_stop) = spawn_fast_upstream().await;
    let rust_port = free_port();
    let py_port = free_port();

    let _rust_child = ChildGuard(
        Command::new(rust_bin)
            .args([
                "--listen",
                &format!("127.0.0.1:{rust_port}"),
                "--upstream",
                &up_addr.to_string(),
                "--scale",
                "1.0",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap(),
    );

    let _py_child = ChildGuard(
        Command::new("python3")
            .args([
                py_proxy,
                "--listen",
                &format!("127.0.0.1:{py_port}"),
                "--upstream",
                &up_addr.to_string(),
                "--steering-scale",
                "1.0",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap(),
    );

    wait_port(rust_port).await;
    wait_port(py_port).await;

    let json_payload = Bytes::from_static(
        br#"{"model":"WARMIND-Qwen4-35B-A3B-DUO","messages":[{"role":"user","content":"hello"}],"max_tokens":16}"#,
    );
    let sse_payload = Bytes::from_static(
        br#"{"model":"WARMIND-Qwen4-35B-A3B-DUO","messages":[{"role":"user","content":"hello"}],"stream":true}"#,
    );

    println!("=== Non-streaming JSON POST /v1/chat/completions (verified steering_scale=1.0) ===");
    run_bench(
        "direct-upstream",
        &up_addr.to_string(),
        json_payload.clone(),
        1,
        2000,
        false,
        false,
    )
    .await;
    run_bench(
        "warmind-proxy (Rust)",
        &format!("127.0.0.1:{rust_port}"),
        json_payload.clone(),
        1,
        2000,
        false,
        true,
    )
    .await;
    run_bench(
        "scale_proxy.py (Python)",
        &format!("127.0.0.1:{py_port}"),
        json_payload.clone(),
        1,
        2000,
        false,
        true,
    )
    .await;
    run_bench(
        "direct-upstream",
        &up_addr.to_string(),
        json_payload.clone(),
        16,
        3200,
        false,
        false,
    )
    .await;
    run_bench(
        "warmind-proxy (Rust)",
        &format!("127.0.0.1:{rust_port}"),
        json_payload.clone(),
        16,
        3200,
        false,
        true,
    )
    .await;
    run_bench(
        "scale_proxy.py (Python)",
        &format!("127.0.0.1:{py_port}"),
        json_payload.clone(),
        16,
        3200,
        false,
        true,
    )
    .await;

    println!(
        "=== Streaming SSE POST /v1/chat/completions (verified 129 SSE events + steering_scale=1.0) ==="
    );
    run_bench(
        "direct-upstream",
        &up_addr.to_string(),
        sse_payload.clone(),
        1,
        400,
        true,
        false,
    )
    .await;
    run_bench(
        "warmind-proxy (Rust)",
        &format!("127.0.0.1:{rust_port}"),
        sse_payload.clone(),
        1,
        400,
        true,
        true,
    )
    .await;
    run_bench(
        "scale_proxy.py (Python)",
        &format!("127.0.0.1:{py_port}"),
        sse_payload.clone(),
        1,
        400,
        true,
        true,
    )
    .await;
    run_bench(
        "direct-upstream",
        &up_addr.to_string(),
        sse_payload.clone(),
        8,
        800,
        true,
        false,
    )
    .await;
    run_bench(
        "warmind-proxy (Rust)",
        &format!("127.0.0.1:{rust_port}"),
        sse_payload.clone(),
        8,
        800,
        true,
        true,
    )
    .await;
    run_bench(
        "scale_proxy.py (Python)",
        &format!("127.0.0.1:{py_port}"),
        sse_payload.clone(),
        8,
        800,
        true,
        true,
    )
    .await;

    let _ = up_stop.send(());
}
