use std::collections::HashMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use http::header::{CONTENT_LENGTH, CONTENT_TYPE, HOST, HeaderValue};
use http::{Method, Request, Response, StatusCode};
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Empty, Full};
use hyper::body::{Body, Frame, Incoming};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::{TokioExecutor, TokioIo};
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;
use tokio::sync::{Notify, mpsc, oneshot};
use warmind_proxy::{
    DEFAULT_CLIENT_BODY_TIMEOUT, ProxyConfig, parse_upstream, serve_with_shutdown,
};

type TestBody = BoxBody<Bytes, Infallible>;

struct ChannelBody {
    rx: mpsc::Receiver<Bytes>,
}

impl Body for ChannelBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match self.rx.poll_recv(cx) {
            Poll::Ready(Some(chunk)) => Poll::Ready(Some(Ok(Frame::data(chunk)))),
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

async fn spawn_mock_upstream(
    sse_gate: Arc<Notify>,
    accepted_conns: Arc<AtomicUsize>,
) -> (SocketAddr, oneshot::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, mut rx) = oneshot::channel::<()>();

    tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut rx => break,
                accepted = listener.accept() => {
                    let Ok((stream, _)) = accepted else { break };
                    accepted_conns.fetch_add(1, Ordering::Relaxed);
                    let _ = stream.set_nodelay(true);
                    let io = TokioIo::new(stream);
                    let gate = Arc::clone(&sse_gate);
                    tokio::spawn(async move {
                        let svc = service_fn(move |req: Request<Incoming>| {
                            let gate = Arc::clone(&gate);
                            async move {
                                let method = req.method().clone();
                                let uri = req.uri().clone();
                                let path = uri.path().to_string();
                                let query = uri.query().unwrap_or("").to_string();
                                let host = req
                                    .headers()
                                    .get(HOST)
                                    .and_then(|v| v.to_str().ok())
                                    .unwrap_or("")
                                    .to_string();
                                let hop_header_present = req.headers().contains_key("x-custom-hop");

                                if method == Method::HEAD && path == "/v1/models" {
                                    let mut resp = Response::new(Empty::<Bytes>::new().boxed());
                                    resp.headers_mut()
                                        .insert(CONTENT_LENGTH, HeaderValue::from_static("42"));
                                    resp.headers_mut().insert(
                                        CONTENT_TYPE,
                                        HeaderValue::from_static("application/json"),
                                    );
                                    return Ok::<_, Infallible>(resp);
                                }
                                if method == Method::GET && path == "/v1/models" {
                                    let body = json!({
                                        "object": "list",
                                        "query": query,
                                        "host": host,
                                        "hop": hop_header_present,
                                    })
                                    .to_string();
                                    let mut resp = Response::new(Full::new(Bytes::from(body)).boxed());
                                    resp.headers_mut().insert(
                                        CONTENT_TYPE,
                                        HeaderValue::from_static("application/json"),
                                    );
                                    resp.headers_mut().insert(
                                        "connection",
                                        HeaderValue::from_static("X-Upstream-Hop"),
                                    );
                                    resp.headers_mut().insert(
                                        "x-upstream-hop",
                                        HeaderValue::from_static("drop-me"),
                                    );
                                    resp.headers_mut().insert(
                                        "x-keep-resp",
                                        HeaderValue::from_static("stay"),
                                    );
                                    return Ok(resp);
                                }
                                if method == Method::GET && (path == "/health" || path == "/metrics") {
                                    let body = format!("ok:{path}");
                                    let mut resp = Response::new(Full::new(Bytes::from(body)).boxed());
                                    resp.headers_mut().insert(
                                        CONTENT_TYPE,
                                        HeaderValue::from_static("text/plain"),
                                    );
                                    return Ok(resp);
                                }
                                if path == "/slow" {
                                    tokio::time::sleep(Duration::from_millis(600)).await;
                                    return Ok(Response::new(
                                        Full::new(Bytes::from_static(b"slow")).boxed(),
                                    ));
                                }

                                let raw = req.into_body().collect().await.unwrap().to_bytes();
                                let raw_text = String::from_utf8_lossy(&raw).into_owned();
                                let parsed: Value = serde_json::from_slice(&raw)
                                    .unwrap_or_else(|_| json!({"raw": raw_text}));

                                if parsed.get("force_400").and_then(Value::as_bool) == Some(true) {
                                    let mut resp = Response::new(
                                        Full::new(Bytes::from_static(
                                            br#"{"error":"unknown_param"}"#,
                                        ))
                                        .boxed(),
                                    );
                                    *resp.status_mut() = StatusCode::BAD_REQUEST;
                                    resp.headers_mut().insert(
                                        CONTENT_TYPE,
                                        HeaderValue::from_static("application/json"),
                                    );
                                    return Ok(resp);
                                }

                                if parsed.get("stream").and_then(Value::as_bool) == Some(true) {
                                    let (chunk_tx, chunk_rx) = mpsc::channel::<Bytes>(64);
                                    let scale = parsed["core_parameters"]["steering_scale"].clone();
                                    tokio::spawn(async move {
                                        let first =
                                            format!("data: {{\"idx\":0,\"scale\":{scale}}}\n\n");
                                        if chunk_tx.send(Bytes::from(first)).await.is_err() {
                                            return;
                                        }
                                        // Wait until client confirms chunk 0 before emitting 1..50.
                                        gate.notified().await;
                                        for i in 1..50 {
                                            let line = format!(
                                                "data: {{\"idx\":{i},\"scale\":{scale}}}\n\n"
                                            );
                                            if chunk_tx.send(Bytes::from(line)).await.is_err() {
                                                return;
                                            }
                                        }
                                        let _ = chunk_tx
                                            .send(Bytes::from_static(b"data: [DONE]\n\n"))
                                            .await;
                                    });
                                    let mut resp: Response<TestBody> =
                                        Response::new(ChannelBody { rx: chunk_rx }.boxed());
                                    resp.headers_mut().insert(
                                        CONTENT_TYPE,
                                        HeaderValue::from_static("text/event-stream"),
                                    );
                                    resp.headers_mut().insert(
                                        "cache-control",
                                        HeaderValue::from_static("no-cache"),
                                    );
                                    return Ok(resp);
                                }

                                let reply = json!({
                                    "path": path,
                                    "query": query,
                                    "host": host,
                                    "hop": hop_header_present,
                                    "raw_body": raw_text,
                                    "received": parsed,
                                })
                                .to_string();
                                let mut resp = Response::new(Full::new(Bytes::from(reply)).boxed());
                                resp.headers_mut().insert(
                                    CONTENT_TYPE,
                                    HeaderValue::from_static("application/json"),
                                );
                                Ok(resp)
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

async fn spawn_proxy(config: ProxyConfig) -> (SocketAddr, oneshot::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = oneshot::channel::<()>();
    tokio::spawn(async move {
        let _ = serve_with_shutdown(listener, config, async {
            let _ = rx.await;
        })
        .await;
    });
    (addr, tx)
}

fn make_client() -> Client<HttpConnector, BoxBody<Bytes, Infallible>> {
    let mut conn = HttpConnector::new();
    conn.set_nodelay(true);
    Client::builder(TokioExecutor::new()).build(conn)
}

#[tokio::test]
async fn injects_across_all_four_endpoints_and_preserves_overrides_and_json_order() {
    let gate = Arc::new(Notify::new());
    let conns = Arc::new(AtomicUsize::new(0));
    let (up_addr, up_stop) = spawn_mock_upstream(gate, conns).await;

    let mut model_scales = HashMap::new();
    model_scales.insert("stock-alias".to_string(), 0.0);
    model_scales.insert("half-alias".to_string(), 0.5);

    let (proxy_addr, proxy_stop) = spawn_proxy(ProxyConfig {
        upstream: parse_upstream(&up_addr.to_string()).unwrap(),
        default_scale: 1.0,
        model_scales,
        max_body_bytes: 2048,
        upstream_timeout: Duration::from_secs(5),
        client_body_timeout: DEFAULT_CLIENT_BODY_TIMEOUT,
    })
    .await;

    let client = make_client();

    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
    ] {
        let req = Request::builder()
            .method(Method::POST)
            .uri(format!("http://{proxy_addr}{path}"))
            .header(CONTENT_TYPE, "application/json")
            .body(
                Full::new(Bytes::from_static(
                    br#"{"model":"duo","temperature":0.1,"eps":1e-7,"tools":[{"parameters":{"properties":{"zeta":1,"alpha":2}}}]}"#,
                ))
                .boxed(),
            )
            .unwrap();
        let resp = client.request(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["path"], path);
        assert_eq!(body["host"], up_addr.to_string());
        assert_eq!(body["received"]["core_parameters"]["steering_scale"], 1.0);
        let raw_body = body["raw_body"].as_str().unwrap();
        assert!(
            raw_body.find("\"zeta\"").unwrap() < raw_body.find("\"alpha\"").unwrap(),
            "nested schema key order lost on {path}: {raw_body}"
        );
        assert!(raw_body.contains("\"temperature\":0.1"));
        assert!(raw_body.contains("\"eps\":1e-7"));
    }

    // Per-model overrides (both 0.5 and 0.0)
    for (model, expected) in [("half-alias", 0.5), ("stock-alias", 0.0)] {
        let payload = format!(r#"{{"model":"{model}","messages":[]}}"#);
        let req = Request::builder()
            .method(Method::POST)
            .uri(format!("http://{proxy_addr}/v1/chat/completions"))
            .header(CONTENT_TYPE, "application/json")
            .body(Full::new(Bytes::from(payload)).boxed())
            .unwrap();
        let resp = client.request(req).await.unwrap();
        let body: Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(
            body["received"]["core_parameters"]["steering_scale"],
            expected
        );
    }

    // Explicit caller steering_scale: 0.0 overrides default 1.0
    let req = Request::builder()
        .method(Method::POST)
        .uri(format!("http://{proxy_addr}/v1/messages"))
        .header(CONTENT_TYPE, "application/json")
        .body(
            Full::new(Bytes::from_static(
                br#"{"model":"duo","core_parameters":{"steering_scale":0.0}}"#,
            ))
            .boxed(),
        )
        .unwrap();
    let resp = client.request(req).await.unwrap();
    let body: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["received"]["core_parameters"]["steering_scale"], 0.0);

    // Malformed JSON and top-level non-object JSON pass through untouched
    for raw in [b"{not-json".as_slice(), b"[1,2,3]".as_slice()] {
        let req = Request::builder()
            .method(Method::POST)
            .uri(format!("http://{proxy_addr}/v1/chat/completions"))
            .header(CONTENT_TYPE, "application/json")
            .body(Full::new(Bytes::copy_from_slice(raw)).boxed())
            .unwrap();
        let resp = client.request(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value =
            serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
        assert_eq!(body["raw_body"].as_str().unwrap().as_bytes(), raw);
    }

    // Upstream HTTP 400 passthrough
    let req = Request::builder()
        .method(Method::POST)
        .uri(format!("http://{proxy_addr}/v1/chat/completions"))
        .header(CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from_static(br#"{"model":"duo","force_400":true}"#)).boxed())
        .unwrap();
    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_REQUEST);
    let err_bytes = resp.into_body().collect().await.unwrap().to_bytes();
    assert_eq!(&err_bytes[..], br#"{"error":"unknown_param"}"#);

    let _ = proxy_stop.send(());
    let _ = up_stop.send(());
}

#[tokio::test]
async fn streams_sse_incrementally_without_buffering() {
    let gate = Arc::new(Notify::new());
    let conns = Arc::new(AtomicUsize::new(0));
    let (up_addr, up_stop) = spawn_mock_upstream(Arc::clone(&gate), conns).await;
    let (proxy_addr, proxy_stop) = spawn_proxy(ProxyConfig {
        upstream: parse_upstream(&up_addr.to_string()).unwrap(),
        default_scale: 1.0,
        model_scales: HashMap::new(),
        max_body_bytes: 64 * 1024,
        upstream_timeout: Duration::from_secs(5),
        client_body_timeout: DEFAULT_CLIENT_BODY_TIMEOUT,
    })
    .await;

    let client = make_client();
    let req = Request::builder()
        .method(Method::POST)
        .uri(format!("http://{proxy_addr}/v1/chat/completions"))
        .header(CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from_static(br#"{"model":"duo","stream":true}"#)).boxed())
        .unwrap();

    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(
        resp.headers().get(CONTENT_TYPE).unwrap(),
        "text/event-stream"
    );

    let mut body = resp.into_body();
    let first_frame = tokio::time::timeout(Duration::from_secs(2), body.frame())
        .await
        .expect("SSE chunk 0 was buffered instead of streamed immediately")
        .unwrap()
        .unwrap();
    let first_bytes = first_frame.into_data().unwrap();
    let first_text = std::str::from_utf8(&first_bytes).unwrap();
    assert!(
        first_text.contains(r#""idx":0"#) && first_text.contains(r#""scale":1.0"#),
        "unexpected first chunk: {first_text}"
    );

    gate.notify_one();
    let mut full = first_text.to_string();
    while let Some(frame) = body.frame().await {
        let data = frame.unwrap().into_data().unwrap();
        full.push_str(std::str::from_utf8(&data).unwrap());
    }
    for i in 0..50 {
        assert!(
            full.contains(&format!(r#""idx":{i}"#)),
            "missing SSE chunk {i}"
        );
    }
    assert!(full.contains("data: [DONE]\n\n"));

    let _ = proxy_stop.send(());
    let _ = up_stop.send(());
}

#[tokio::test]
async fn transparent_passthrough_keepalive_headers_limits_and_errors() {
    let gate = Arc::new(Notify::new());
    let up_conns = Arc::new(AtomicUsize::new(0));
    let (up_addr, up_stop) = spawn_mock_upstream(gate, Arc::clone(&up_conns)).await;
    let (proxy_addr, proxy_stop) = spawn_proxy(ProxyConfig {
        upstream: parse_upstream(&up_addr.to_string()).unwrap(),
        default_scale: 1.0,
        model_scales: HashMap::new(),
        max_body_bytes: 256,
        upstream_timeout: Duration::from_millis(200),
        client_body_timeout: DEFAULT_CLIENT_BODY_TIMEOUT,
    })
    .await;

    let client = make_client();

    // GET /v1/models verifies query, Host rewriting, request + response hop-by-hop stripping
    let req = Request::builder()
        .method(Method::GET)
        .uri(format!("http://{proxy_addr}/v1/models?limit=5"))
        .header("connection", "x-custom-hop")
        .header("x-custom-hop", "secret-hop")
        .body(Empty::<Bytes>::new().boxed())
        .unwrap();
    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert!(
        !resp.headers().contains_key("x-upstream-hop"),
        "response Connection-nominated hop header must be stripped"
    );
    assert_eq!(resp.headers().get("x-keep-resp").unwrap(), "stay");
    let body: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["query"], "limit=5");
    assert_eq!(body["host"], up_addr.to_string());
    assert_eq!(body["hop"], false);

    // Keep-alive pooling: 5 sequential requests reuse the single upstream TCP connection
    for _ in 0..5 {
        let req = Request::builder()
            .method(Method::GET)
            .uri(format!("http://{proxy_addr}/health"))
            .body(Empty::<Bytes>::new().boxed())
            .unwrap();
        let resp = client.request(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::OK);
        let _ = resp.into_body().collect().await.unwrap();
    }
    assert_eq!(
        up_conns.load(Ordering::Relaxed),
        1,
        "upstream keep-alive pool should reuse 1 TCP connection across sequential requests"
    );

    // HEAD /v1/models preserves Content-Length with empty body
    let req = Request::builder()
        .method(Method::HEAD)
        .uri(format!("http://{proxy_addr}/v1/models"))
        .body(Empty::<Bytes>::new().boxed())
        .unwrap();
    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    assert_eq!(resp.headers().get(CONTENT_LENGTH).unwrap(), "42");
    assert!(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .is_empty()
    );

    // /metrics passthrough
    let req = Request::builder()
        .method(Method::GET)
        .uri(format!("http://{proxy_addr}/metrics"))
        .body(Empty::<Bytes>::new().boxed())
        .unwrap();
    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let text = String::from_utf8(
        resp.into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .to_vec(),
    )
    .unwrap();
    assert_eq!(text, "ok:/metrics");

    // Non-inject POST under max_body_bytes passes body through untouched
    let raw_emb = br#"{"model":"emb","input":"hello world"}"#;
    let req = Request::builder()
        .method(Method::POST)
        .uri(format!("http://{proxy_addr}/v1/embeddings"))
        .header(CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from_static(raw_emb)).boxed())
        .unwrap();
    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["path"], "/v1/embeddings");
    assert_eq!(body["raw_body"].as_str().unwrap().as_bytes(), raw_emb);

    // Oversized Content-Length POST rejected with 413 on BOTH inject and non-inject paths
    for path in ["/v1/chat/completions", "/v1/embeddings"] {
        let huge = vec![b'a'; 512];
        let req = Request::builder()
            .method(Method::POST)
            .uri(format!("http://{proxy_addr}{path}"))
            .header(CONTENT_TYPE, "application/json")
            .body(Full::new(Bytes::from(huge)).boxed())
            .unwrap();
        let resp = client.request(req).await.unwrap();
        assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);
    }

    // Slow upstream returns 504 Gateway Timeout
    let req = Request::builder()
        .method(Method::GET)
        .uri(format!("http://{proxy_addr}/slow"))
        .body(Empty::<Bytes>::new().boxed())
        .unwrap();
    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::GATEWAY_TIMEOUT);

    // Unreachable upstream returns 502 Bad Gateway
    let dead_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let dead_addr = dead_listener.local_addr().unwrap();
    drop(dead_listener);
    let (bad_proxy, bad_stop) = spawn_proxy(ProxyConfig {
        upstream: parse_upstream(&dead_addr.to_string()).unwrap(),
        default_scale: 1.0,
        model_scales: HashMap::new(),
        max_body_bytes: 1024,
        upstream_timeout: Duration::from_secs(2),
        client_body_timeout: DEFAULT_CLIENT_BODY_TIMEOUT,
    })
    .await;
    let req = Request::builder()
        .method(Method::GET)
        .uri(format!("http://{bad_proxy}/health"))
        .body(Empty::<Bytes>::new().boxed())
        .unwrap();
    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::BAD_GATEWAY);

    let _ = bad_stop.send(());
    let _ = proxy_stop.send(());
    let _ = up_stop.send(());
}

#[tokio::test]
async fn chunked_oversized_body_returns_413_and_prefix_path_preserved() {
    let gate = Arc::new(Notify::new());
    let conns = Arc::new(AtomicUsize::new(0));
    let (up_addr, up_stop) = spawn_mock_upstream(gate, conns).await;
    let (proxy_addr, proxy_stop) = spawn_proxy(ProxyConfig {
        upstream: parse_upstream(&format!("http://{up_addr}/api")).unwrap(),
        default_scale: 0.75,
        model_scales: HashMap::new(),
        max_body_bytes: 64,
        upstream_timeout: Duration::from_secs(5),
        client_body_timeout: DEFAULT_CLIENT_BODY_TIMEOUT,
    })
    .await;

    let client = make_client();

    let req = Request::builder()
        .method(Method::POST)
        .uri(format!("http://{proxy_addr}/v1/chat/completions"))
        .header(CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from_static(br#"{"model":"duo"}"#)).boxed())
        .unwrap();
    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let body: Value =
        serde_json::from_slice(&resp.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(body["path"], "/api/v1/chat/completions");
    assert_eq!(body["received"]["core_parameters"]["steering_scale"], 0.75);

    let (tx, rx) = mpsc::channel::<Bytes>(4);
    tokio::spawn(async move {
        let _ = tx.send(Bytes::from(vec![b'x'; 40])).await;
        let _ = tx.send(Bytes::from(vec![b'y'; 40])).await;
    });
    let req = Request::builder()
        .method(Method::POST)
        .uri(format!("http://{proxy_addr}/v1/chat/completions"))
        .header(CONTENT_TYPE, "application/json")
        .body(ChannelBody { rx }.boxed())
        .unwrap();
    let resp = client.request(req).await.unwrap();
    assert_eq!(resp.status(), StatusCode::PAYLOAD_TOO_LARGE);

    let _ = proxy_stop.send(());
    let _ = up_stop.send(());
}

#[tokio::test]
async fn te_plus_cl_rfc9112_framing_both_orders_closes_connection_without_desync() {
    let gate = Arc::new(Notify::new());
    let conns = Arc::new(AtomicUsize::new(0));
    let (up_addr, up_stop) = spawn_mock_upstream(gate, conns).await;
    let (proxy_addr, proxy_stop) = spawn_proxy(ProxyConfig {
        upstream: parse_upstream(&up_addr.to_string()).unwrap(),
        default_scale: 1.0,
        model_scales: HashMap::new(),
        max_body_bytes: 1024,
        upstream_timeout: Duration::from_secs(5),
        client_body_timeout: DEFAULT_CLIENT_BODY_TIMEOUT,
    })
    .await;

    let cases = [
        (
            "CL+TE inject",
            concat!(
                "POST /v1/chat/completions HTTP/1.1\r\n",
                "Host: localhost\r\n",
                "Content-Length: 99\r\n",
                "Transfer-Encoding: chunked\r\n",
                "\r\n",
                "2\r\n",
                "{}\r\n",
                "0\r\n",
                "\r\n"
            ),
            true,
        ),
        (
            "TE+CL inject",
            concat!(
                "POST /v1/chat/completions HTTP/1.1\r\n",
                "Host: localhost\r\n",
                "Transfer-Encoding: chunked\r\n",
                "Content-Length: 99\r\n",
                "\r\n",
                "2\r\n",
                "{}\r\n",
                "0\r\n",
                "\r\n"
            ),
            true,
        ),
        (
            "CL+TE passthrough",
            concat!(
                "POST /v1/passthrough HTTP/1.1\r\n",
                "Host: localhost\r\n",
                "Content-Length: 99\r\n",
                "Transfer-Encoding: chunked\r\n",
                "\r\n",
                "2\r\n",
                "{}\r\n",
                "0\r\n",
                "\r\n"
            ),
            false,
        ),
        (
            "TE+CL passthrough",
            concat!(
                "POST /v1/passthrough HTTP/1.1\r\n",
                "Host: localhost\r\n",
                "Transfer-Encoding: chunked\r\n",
                "Content-Length: 99\r\n",
                "\r\n",
                "2\r\n",
                "{}\r\n",
                "0\r\n",
                "\r\n"
            ),
            false,
        ),
    ];

    for (label, raw_req, expect_inject) in cases {
        let mut stream = tokio::net::TcpStream::connect(proxy_addr).await.unwrap();
        stream.write_all(raw_req.as_bytes()).await.unwrap();
        let mut buf = Vec::new();
        tokio::time::timeout(Duration::from_secs(5), stream.read_to_end(&mut buf))
            .await
            .expect("timed out waiting for TE+CL response close")
            .unwrap();
        let reply = String::from_utf8(buf).unwrap();
        let lower = reply.to_ascii_lowercase();
        assert!(
            reply.starts_with("HTTP/1.1 200"),
            "{label}: expected hyper 1.12 RFC 9112 TE-wins 200, got: {reply:?}"
        );
        assert!(
            lower.contains("connection: close\r\n"),
            "{label}: RFC 9112 requires connection: close, got: {reply:?}"
        );
        if expect_inject {
            assert!(
                reply.contains(r#""steering_scale":1.0"#),
                "{label}: expected injected body, got: {reply:?}"
            );
        } else {
            assert!(
                reply.contains(r#""raw_body":"{}""#),
                "{label}: expected exact chunked body, got: {reply:?}"
            );
        }
    }

    let _ = proxy_stop.send(());
    let _ = up_stop.send(());
}

#[tokio::test]
async fn slow_client_inject_body_returns_408_and_closes() {
    let gate = Arc::new(Notify::new());
    let conns = Arc::new(AtomicUsize::new(0));
    let (up_addr, up_stop) = spawn_mock_upstream(gate, conns).await;
    let (proxy_addr, proxy_stop) = spawn_proxy(ProxyConfig {
        upstream: parse_upstream(&up_addr.to_string()).unwrap(),
        default_scale: 1.0,
        model_scales: HashMap::new(),
        max_body_bytes: 1024,
        upstream_timeout: Duration::from_secs(5),
        client_body_timeout: Duration::from_millis(150),
    })
    .await;

    let mut stream = tokio::net::TcpStream::connect(proxy_addr).await.unwrap();
    // Send headers promising 100 bytes, trickle only 2 bytes, and stall.
    stream
        .write_all(
            concat!(
                "POST /v1/chat/completions HTTP/1.1\r\n",
                "Host: localhost\r\n",
                "Content-Type: application/json\r\n",
                "Content-Length: 100\r\n",
                "\r\n",
                "{\""
            )
            .as_bytes(),
        )
        .await
        .unwrap();

    let mut buf = Vec::new();
    tokio::time::timeout(Duration::from_secs(2), stream.read_to_end(&mut buf))
        .await
        .expect("timed out waiting for 408 response")
        .unwrap();
    let reply = String::from_utf8(buf).unwrap();
    assert!(
        reply.starts_with("HTTP/1.1 408"),
        "expected HTTP 408 Request Timeout for stalled client body, got: {reply:?}"
    );
    assert!(
        reply.to_ascii_lowercase().contains("connection: close\r\n"),
        "expected connection: close on 408, got: {reply:?}"
    );

    let _ = proxy_stop.send(());
    let _ = up_stop.send(());
}
