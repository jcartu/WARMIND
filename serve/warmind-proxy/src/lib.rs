#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::collections::HashMap;
use std::convert::Infallible;
use std::fmt;
use std::future::Future;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http::header::{
    CONNECTION, CONTENT_LENGTH, CONTENT_TYPE, EXPECT, HOST, HeaderName, HeaderValue,
    TRANSFER_ENCODING,
};
use http::{HeaderMap, Method, Request, Response, StatusCode, Uri};
use http_body_util::combinators::BoxBody;
use http_body_util::{BodyExt, Full, Limited};
use hyper::body::Incoming;
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::{TokioExecutor, TokioIo, TokioTimer};
use serde::de::{Deserialize, Deserializer, MapAccess, Visitor};
use serde::ser::{Serialize, SerializeMap, Serializer};
use serde_json::value::RawValue;
use tokio::net::TcpListener;
use tokio::task::JoinSet;

const INJECT_PATHS: [&str; 4] = [
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/responses",
    "/v1/messages",
];

const HOP_BY_HOP_HEADERS: [&str; 10] = [
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "proxy-connection",
    "te",
    "trailer",
    "trailers",
    "transfer-encoding",
    "upgrade",
];

const SHUTDOWN_DRAIN_GRACE: Duration = Duration::from_secs(5);
const CLIENT_HEADER_READ_TIMEOUT: Duration = Duration::from_secs(30);
pub const DEFAULT_CLIENT_BODY_TIMEOUT: Duration = Duration::from_secs(60);

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpstreamTarget {
    pub authority: String,
    pub base_path: String,
}

#[derive(Debug, Clone)]
pub struct ProxyConfig {
    pub upstream: UpstreamTarget,
    pub default_scale: f64,
    pub model_scales: HashMap<String, f64>,
    pub max_body_bytes: usize,
    pub upstream_timeout: Duration,
    pub client_body_timeout: Duration,
}

/// Ordered top-level JSON object borrowing raw value slices directly from the
/// input buffer with O(1) amortized duplicate-key tracking. Avoids nested DOM
/// expansion for large `messages` / `tools` arrays and preserves nested values
/// byte-for-byte.
struct RawObject<'de> {
    entries: Vec<(Cow<'de, str>, &'de RawValue)>,
    index: HashMap<Cow<'de, str>, usize>,
}

impl<'de> Deserialize<'de> for RawObject<'de> {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct RawObjectVisitor;

        impl<'de> Visitor<'de> for RawObjectVisitor {
            type Value = RawObject<'de>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a JSON object")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: MapAccess<'de>,
            {
                let cap = map.size_hint().unwrap_or(8);
                let mut entries: Vec<(Cow<'de, str>, &'de RawValue)> = Vec::with_capacity(cap);
                let mut index: HashMap<Cow<'de, str>, usize> = HashMap::with_capacity(cap);
                while let Some((k, v)) = map.next_entry::<Cow<'de, str>, &'de RawValue>()? {
                    if let Some(&pos) = index.get(&k) {
                        entries[pos].1 = v;
                    } else {
                        let pos = entries.len();
                        index.insert(k.clone(), pos);
                        entries.push((k, v));
                    }
                }
                Ok(RawObject { entries, index })
            }
        }

        deserializer.deserialize_map(RawObjectVisitor)
    }
}

impl Serialize for RawObject<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        let mut map = serializer.serialize_map(Some(self.entries.len()))?;
        for (k, v) in &self.entries {
            map.serialize_entry(k.as_ref(), *v)?;
        }
        map.end()
    }
}

pub fn parse_scale(raw: &str) -> Result<f64, String> {
    let val: f64 = raw
        .trim()
        .parse()
        .map_err(|_| format!("invalid steering scale {raw:?}: expected a number in [0.0, 1.0]"))?;
    if !val.is_finite() || !(0.0..=1.0).contains(&val) {
        return Err(format!(
            "steering scale must be finite and within [0.0, 1.0], got {val}"
        ));
    }
    Ok(val)
}

pub fn parse_model_scale(raw: &str) -> Result<(String, f64), String> {
    let (name, scale_str) = raw
        .rsplit_once('=')
        .ok_or_else(|| format!("invalid --model-scale {raw:?}: expected NAME=VAL"))?;
    let name = name.trim();
    if name.is_empty() {
        return Err(format!(
            "invalid --model-scale {raw:?}: model name must not be empty"
        ));
    }
    let scale = parse_scale(scale_str)?;
    Ok((name.to_string(), scale))
}

pub fn parse_upstream(raw: &str) -> Result<UpstreamTarget, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("upstream address must not be empty".to_string());
    }
    if trimmed.contains('#') {
        return Err(format!("upstream URI must not contain a fragment: {raw:?}"));
    }
    let normalized = if trimmed.contains("://") {
        trimmed.to_string()
    } else {
        format!("http://{trimmed}")
    };
    let uri: Uri = normalized
        .parse()
        .map_err(|e| format!("invalid upstream URI {raw:?}: {e}"))?;
    match uri.scheme_str() {
        Some("http") => {}
        Some(other) => {
            return Err(format!(
                "unsupported upstream scheme {other:?} in {raw:?}: only http:// is supported"
            ));
        }
        None => return Err(format!("missing scheme in upstream URI {raw:?}")),
    }
    if uri.query().is_some() {
        return Err(format!(
            "upstream URI must not contain a query string: {raw:?}"
        ));
    }
    let authority = uri
        .authority()
        .ok_or_else(|| format!("missing host/authority in upstream URI {raw:?}"))?
        .as_str()
        .to_string();
    if authority.contains('@') {
        return Err(format!("upstream URI must not contain userinfo: {raw:?}"));
    }
    if uri.host().is_none_or(str::is_empty) {
        return Err(format!("missing host in upstream URI {raw:?}"));
    }
    let path = uri.path().trim_end_matches('/');
    let base_path = if path == "/" || path.is_empty() {
        String::new()
    } else {
        path.to_string()
    };
    Ok(UpstreamTarget {
        authority,
        base_path,
    })
}

pub fn parse_listen_addr(raw: &str) -> Result<SocketAddr, String> {
    raw.trim().parse::<SocketAddr>().map_err(|e| {
        format!("invalid --listen address {raw:?} (expected IP:PORT or [IPv6]:PORT): {e}")
    })
}

pub fn is_inject_path(path: &str) -> bool {
    INJECT_PATHS.contains(&path)
}

/// Inject `core_parameters.steering_scale` into a JSON object request body when
/// `steering_scale` is not already explicitly provided by the caller.
///
/// Only top-level object keys (and `core_parameters` if present) are parsed,
/// borrowing nested values (`messages`, `tools`, `response_format`, floats,
/// large integers, escapes) directly from the input buffer without building a
/// nested DOM. Invalid UTF-8, non-JSON, non-object JSON, or non-object
/// `core_parameters` values are passed through untouched so the upstream server
/// produces its native validation error.
pub fn inject_steering_scale(
    body: Bytes,
    default_scale: f64,
    model_scales: &HashMap<String, f64>,
) -> (Bytes, bool) {
    if body.is_empty() {
        return (body, false);
    }

    let encoded = {
        let Ok(mut top) = serde_json::from_slice::<RawObject<'_>>(&body) else {
            return (body, false);
        };

        let scale = top
            .index
            .get("model")
            .and_then(|&pos| serde_json::from_str::<String>(top.entries[pos].1.get()).ok())
            .and_then(|model| model_scales.get(&model).copied())
            .unwrap_or(default_scale);

        let Some(scale_num) = serde_json::Number::from_f64(scale) else {
            return (body, false);
        };
        let Ok(scale_raw) = RawValue::from_string(scale_num.to_string()) else {
            return (body, false);
        };
        let Ok(default_cp_raw) =
            RawValue::from_string(format!(r#"{{"steering_scale":{scale_num}}}"#))
        else {
            return (body, false);
        };

        let owned_cp: Box<RawValue>;
        if let Some(&pos) = top.index.get("core_parameters") {
            let trimmed = top.entries[pos].1.get().trim();
            if trimmed == "null" {
                owned_cp = default_cp_raw;
                top.entries[pos].1 = &owned_cp;
            } else if trimmed.starts_with('{') {
                let Ok(mut cp_obj) = serde_json::from_str::<RawObject<'_>>(trimmed) else {
                    return (body, false);
                };
                if cp_obj.index.contains_key("steering_scale") {
                    return (body, false);
                }
                cp_obj
                    .entries
                    .push((Cow::Borrowed("steering_scale"), &scale_raw));
                let Ok(encoded_cp) = serde_json::to_string(&cp_obj) else {
                    return (body, false);
                };
                let Ok(raw_cp) = RawValue::from_string(encoded_cp) else {
                    return (body, false);
                };
                owned_cp = raw_cp;
                top.entries[pos].1 = &owned_cp;
            } else {
                return (body, false);
            }
        } else {
            owned_cp = default_cp_raw;
            top.entries
                .push((Cow::Borrowed("core_parameters"), &owned_cp));
        }

        serde_json::to_vec(&top)
    };

    match encoded {
        Ok(vec) => (Bytes::from(vec), true),
        Err(_) => (body, false),
    }
}

pub fn strip_hop_by_hop_headers(headers: &mut HeaderMap) {
    let mut extra_to_remove: Vec<HeaderName> = Vec::new();
    for val in headers.get_all("connection") {
        if let Ok(text) = val.to_str() {
            for token in text.split(',') {
                let name = token.trim();
                if !name.is_empty()
                    && let Ok(hdr) = HeaderName::from_bytes(name.as_bytes())
                {
                    extra_to_remove.push(hdr);
                }
            }
        }
    }
    for name in HOP_BY_HOP_HEADERS {
        headers.remove(name);
    }
    for name in extra_to_remove {
        headers.remove(name);
    }
}

fn build_upstream_uri(upstream: &UpstreamTarget, req_uri: &Uri) -> Result<Uri, String> {
    let path_and_query = req_uri
        .path_and_query()
        .map(|pq| pq.as_str())
        .ok_or_else(|| format!("unsupported request target {req_uri:?}"))?;
    if !path_and_query.starts_with('/') {
        return Err(format!("unsupported request target {path_and_query:?}"));
    }
    let full = format!(
        "http://{}{}{}",
        upstream.authority, upstream.base_path, path_and_query
    );
    full.parse::<Uri>()
        .map_err(|e| format!("failed to construct upstream URI: {e}"))
}

type ProxyBody = BoxBody<Bytes, hyper::Error>;

fn json_error_response(status: StatusCode, message: &str, close: bool) -> Response<ProxyBody> {
    let payload = serde_json::json!({ "error": message }).to_string();
    let bytes = Bytes::from(payload);
    let len = bytes.len().to_string();
    let mut resp = Response::new(Full::new(bytes).map_err(|never| match never {}).boxed());
    *resp.status_mut() = status;
    resp.headers_mut()
        .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
    if let Ok(v) = HeaderValue::from_str(&len) {
        resp.headers_mut().insert(CONTENT_LENGTH, v);
    }
    if close {
        resp.headers_mut()
            .insert(CONNECTION, HeaderValue::from_static("close"));
    }
    resp
}

fn declared_content_length(headers: &HeaderMap) -> Result<Option<usize>, &'static str> {
    let mut values = headers.get_all(CONTENT_LENGTH).iter();
    let Some(first) = values.next() else {
        return Ok(None);
    };
    if values.next().is_some() {
        return Err("multiple Content-Length headers are not allowed");
    }
    let text = first
        .to_str()
        .map_err(|_| "invalid Content-Length header")?
        .trim();
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err("invalid Content-Length header");
    }
    let parsed = text
        .parse::<usize>()
        .map_err(|_| "Content-Length exceeds address range")?;
    Ok(Some(parsed))
}

struct ProxyState {
    config: ProxyConfig,
    client: Client<HttpConnector, ProxyBody>,
    upstream_host_header: HeaderValue,
}

async fn handle_request(
    state: Arc<ProxyState>,
    req: Request<Incoming>,
) -> Result<Response<ProxyBody>, Infallible> {
    let method = req.method().clone();
    let req_uri = req.uri().clone();

    if method == Method::CONNECT {
        return Ok(json_error_response(
            StatusCode::METHOD_NOT_ALLOWED,
            "CONNECT tunneling is not supported",
            true,
        ));
    }

    let upstream_uri = match build_upstream_uri(&state.config.upstream, &req_uri) {
        Ok(uri) => uri,
        Err(msg) => return Ok(json_error_response(StatusCode::BAD_REQUEST, &msg, false)),
    };

    let mut headers = req.headers().clone();

    // RFC 9112 section 6.3 defense-in-depth: hyper 1.12's HTTP/1.1 parser
    // discards Content-Length whenever Transfer-Encoding is present (in either
    // header order) and forces Connection: close; if both ever remain visible,
    // reject with 400 and close.
    let has_te = headers.contains_key(TRANSFER_ENCODING);
    if has_te && headers.contains_key(CONTENT_LENGTH) {
        return Ok(json_error_response(
            StatusCode::BAD_REQUEST,
            "Transfer-Encoding and Content-Length cannot both be set",
            true,
        ));
    }

    match declared_content_length(&headers) {
        Ok(Some(cl)) if cl > state.config.max_body_bytes => {
            return Ok(json_error_response(
                StatusCode::PAYLOAD_TOO_LARGE,
                &format!(
                    "request body exceeds limit ({} bytes)",
                    state.config.max_body_bytes
                ),
                true,
            ));
        }
        Ok(_) => {}
        Err(msg) => return Ok(json_error_response(StatusCode::BAD_REQUEST, msg, true)),
    }

    let should_inject = method == Method::POST && is_inject_path(req_uri.path());
    strip_hop_by_hop_headers(&mut headers);
    if has_te {
        headers.remove(CONTENT_LENGTH);
    }
    headers.insert(HOST, state.upstream_host_header.clone());

    let out_body: ProxyBody = if should_inject {
        let limited = Limited::new(req.into_body(), state.config.max_body_bytes);
        let raw_bytes =
            match tokio::time::timeout(state.config.client_body_timeout, limited.collect()).await {
                Ok(Ok(collected)) => collected.to_bytes(),
                Ok(Err(err)) => {
                    if err.is::<http_body_util::LengthLimitError>() {
                        return Ok(json_error_response(
                            StatusCode::PAYLOAD_TOO_LARGE,
                            &format!(
                                "request body exceeds limit ({} bytes)",
                                state.config.max_body_bytes
                            ),
                            true,
                        ));
                    }
                    return Ok(json_error_response(
                        StatusCode::BAD_REQUEST,
                        &format!("failed to read request body: {err}"),
                        true,
                    ));
                }
                Err(_) => {
                    return Ok(json_error_response(
                        StatusCode::REQUEST_TIMEOUT,
                        "timed out reading client request body",
                        true,
                    ));
                }
            };
        let (rewritten, _modified) = inject_steering_scale(
            raw_bytes,
            state.config.default_scale,
            &state.config.model_scales,
        );
        headers.remove(EXPECT);
        let len_str = rewritten.len().to_string();
        if let Ok(v) = HeaderValue::from_str(&len_str) {
            headers.insert(CONTENT_LENGTH, v);
        }
        Full::new(rewritten).map_err(|never| match never {}).boxed()
    } else {
        req.into_body().boxed()
    };

    let mut upstream_req = Request::builder().method(method).uri(upstream_uri);
    if let Some(hdrs) = upstream_req.headers_mut() {
        *hdrs = headers;
    }
    let upstream_req = match upstream_req.body(out_body) {
        Ok(r) => r,
        Err(e) => {
            return Ok(json_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("failed to build upstream request: {e}"),
                false,
            ));
        }
    };

    let upstream_resp = match tokio::time::timeout(
        state.config.upstream_timeout,
        state.client.request(upstream_req),
    )
    .await
    {
        Ok(Ok(resp)) => resp,
        Ok(Err(e)) => {
            return Ok(json_error_response(
                StatusCode::BAD_GATEWAY,
                &format!("upstream request failed: {e}"),
                false,
            ));
        }
        Err(_) => {
            return Ok(json_error_response(
                StatusCode::GATEWAY_TIMEOUT,
                "upstream response headers timed out",
                false,
            ));
        }
    };

    let (mut parts, body) = upstream_resp.into_parts();
    strip_hop_by_hop_headers(&mut parts.headers);
    Ok(Response::from_parts(parts, body.boxed()))
}

pub async fn serve_with_shutdown<F>(
    listener: TcpListener,
    config: ProxyConfig,
    shutdown: F,
) -> Result<(), String>
where
    F: Future<Output = ()>,
{
    let upstream_host_header = HeaderValue::from_str(&config.upstream.authority)
        .map_err(|e| format!("invalid upstream Host header: {e}"))?;

    let mut connector = HttpConnector::new();
    connector.set_nodelay(true);
    connector.enforce_http(true);
    connector.set_connect_timeout(Some(config.upstream_timeout.min(Duration::from_secs(30))));

    let client: Client<HttpConnector, ProxyBody> = Client::builder(TokioExecutor::new())
        .pool_timer(TokioTimer::new())
        .pool_idle_timeout(Duration::from_secs(90))
        .pool_max_idle_per_host(64)
        .build(connector);

    let state = Arc::new(ProxyState {
        config,
        client,
        upstream_host_header,
    });

    let mut connections: JoinSet<()> = JoinSet::new();
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    tokio::pin!(shutdown);

    loop {
        while connections.try_join_next().is_some() {}
        tokio::select! {
            _ = &mut shutdown => {
                let _ = shutdown_tx.send(true);
                break;
            }
            accepted = listener.accept() => {
                let (stream, _peer) = match accepted {
                    Ok(pair) => pair,
                    Err(e) => {
                        eprintln!("[warmind-proxy] accept error: {e}");
                        tokio::time::sleep(Duration::from_millis(10)).await;
                        continue;
                    }
                };
                let _ = stream.set_nodelay(true);
                let io = TokioIo::new(stream);
                let conn_state = Arc::clone(&state);
                let mut conn_shutdown = shutdown_rx.clone();
                connections.spawn(async move {
                    let svc = service_fn(move |req| handle_request(Arc::clone(&conn_state), req));
                    let conn = http1::Builder::new()
                        .timer(TokioTimer::new())
                        .header_read_timeout(CLIENT_HEADER_READ_TIMEOUT)
                        .serve_connection(io, svc);
                    tokio::pin!(conn);
                    tokio::select! {
                        res = &mut conn => {
                            if let Err(err) = res && !err.is_incomplete_message() {
                                eprintln!("[warmind-proxy] connection error: {err}");
                            }
                        }
                        _ = conn_shutdown.changed() => {
                            conn.as_mut().graceful_shutdown();
                            if let Err(err) = conn.await && !err.is_incomplete_message() {
                                eprintln!("[warmind-proxy] connection shutdown error: {err}");
                            }
                        }
                    }
                });
            }
        }
    }

    // Stop accepting new TCP connections before draining in-flight streams.
    drop(listener);

    // Drain in-flight connections gracefully up to the bounded grace window.
    let _ = tokio::time::timeout(SHUTDOWN_DRAIN_GRACE, async {
        while connections.join_next().await.is_some() {}
    })
    .await;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn parse_scale_bounds() {
        assert_eq!(parse_scale("0.0").unwrap(), 0.0);
        assert_eq!(parse_scale("0.5").unwrap(), 0.5);
        assert_eq!(parse_scale("1.0").unwrap(), 1.0);
        assert!(parse_scale("-0.01").is_err());
        assert!(parse_scale("1.01").is_err());
        assert!(parse_scale("NaN").is_err());
        assert!(parse_scale("inf").is_err());
        assert!(parse_scale("abc").is_err());
    }

    #[test]
    fn parse_model_scale_validation() {
        assert_eq!(
            parse_model_scale("WARMIND-Qwen4=0.75").unwrap(),
            ("WARMIND-Qwen4".to_string(), 0.75)
        );
        assert!(parse_model_scale("=0.5").is_err());
        assert!(parse_model_scale("no-equals").is_err());
        assert!(parse_model_scale("m=1.5").is_err());
    }

    #[test]
    fn parse_upstream_formats() {
        assert_eq!(
            parse_upstream("127.0.0.1:8000").unwrap(),
            UpstreamTarget {
                authority: "127.0.0.1:8000".to_string(),
                base_path: String::new(),
            }
        );
        assert_eq!(
            parse_upstream("http://127.0.0.1:8000/api/").unwrap(),
            UpstreamTarget {
                authority: "127.0.0.1:8000".to_string(),
                base_path: "/api".to_string(),
            }
        );
        assert_eq!(
            parse_upstream("[::1]:8000").unwrap(),
            UpstreamTarget {
                authority: "[::1]:8000".to_string(),
                base_path: String::new(),
            }
        );
        assert!(parse_upstream("https://127.0.0.1:8000").is_err());
        assert!(parse_upstream("http://user:pass@127.0.0.1:8000").is_err());
        assert!(parse_upstream("http://:8000").is_err());
        assert!(parse_upstream("http://127.0.0.1:8000?a=1").is_err());
        assert!(parse_upstream("http://127.0.0.1:8000#frag").is_err());
        assert!(parse_upstream("").is_err());
    }

    #[test]
    fn inject_preserves_nested_raw_bytes_key_order_floats_magic_keys_and_large_arrays() {
        let overrides = HashMap::new();
        let nested_tools = r#"[{"function":{"parameters":{"properties":{"zeta":{"type":"string","note":"a\/b"},"alpha":{"type":"number"},"magic":{"$serde_json::private::Number":"5"}}}}}]"#;
        let raw_str = format!(
            r#"{{"model":"duo","temperature":0.1,"eps":1e-7,"big":123456789012345678901234567890,"tools":{nested_tools},"messages":[]}}"#
        );
        let (out, changed) = inject_steering_scale(Bytes::from(raw_str), 1.0, &overrides);
        assert!(changed);
        let text = std::str::from_utf8(&out).unwrap();
        assert!(
            text.contains(nested_tools),
            "nested tools JSON must survive byte-for-byte (including order, escapes, magic key): {text}"
        );
        assert!(
            text.contains("\"temperature\":0.1"),
            "float 0.1 mutated: {text}"
        );
        assert!(text.contains("\"eps\":1e-7"), "float 1e-7 mutated: {text}");
        assert!(
            text.contains("\"big\":123456789012345678901234567890"),
            "large integer mutated: {text}"
        );
        assert!(text.contains("\"core_parameters\":{\"steering_scale\":1.0}"));

        // Large 2 MiB dense array of small integers avoids nested DOM expansion
        // and preserves the raw array bytes verbatim.
        let mut big_body = String::with_capacity(2_100_000);
        big_body.push_str(r#"{"model":"duo","arr":["#);
        for i in 0..1_000_000 {
            if i > 0 {
                big_body.push(',');
            }
            big_body.push('1');
        }
        big_body.push_str("]}");
        let orig_len = big_body.len();
        let (out_big, changed_big) = inject_steering_scale(Bytes::from(big_body), 1.0, &overrides);
        assert!(changed_big);
        assert!(out_big.len() > orig_len && out_big.len() < orig_len + 64);
        assert!(out_big.ends_with(br#","core_parameters":{"steering_scale":1.0}}"#));
    }

    #[test]
    fn inject_handles_200k_distinct_top_level_keys_in_linear_time() {
        use std::fmt::Write;
        let overrides = HashMap::new();
        let n = 200_000usize;
        let mut flat = String::with_capacity(n * 12);
        flat.push('{');
        for i in 0..n {
            if i > 0 {
                flat.push(',');
            }
            let _ = write!(&mut flat, "\"k{i}\":{i}");
        }
        // Duplicate of k0 must overwrite k0 in-place with last value winning.
        flat.push_str(",\"k0\":999999}");

        let started = std::time::Instant::now();
        let (out, changed) = inject_steering_scale(Bytes::from(flat), 1.0, &overrides);
        let elapsed = started.elapsed();
        assert!(changed);
        assert!(
            elapsed < Duration::from_secs(2),
            "200k-key top-level parse took too long (expected O(n)): {elapsed:?}"
        );
        let text = std::str::from_utf8(&out).unwrap();
        assert!(text.starts_with("{\"k0\":999999,\"k1\":1,"));
        assert!(text.ends_with(",\"core_parameters\":{\"steering_scale\":1.0}}"));
    }

    #[test]
    fn inject_steering_scale_rules() {
        let mut overrides = HashMap::new();
        overrides.insert("custom-model".to_string(), 0.35);

        let (out, changed) = inject_steering_scale(
            Bytes::from_static(br#"{"model":"base","messages":[]}"#),
            1.0,
            &overrides,
        );
        assert!(changed);
        let parsed: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(parsed["core_parameters"]["steering_scale"], 1.0);

        let (out, changed) = inject_steering_scale(
            Bytes::from_static(br#"{"model":"custom-model","messages":[]}"#),
            1.0,
            &overrides,
        );
        assert!(changed);
        let parsed: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(parsed["core_parameters"]["steering_scale"], 0.35);

        let (out, changed) = inject_steering_scale(
            Bytes::from_static(br#"{"model":"base","core_parameters":null}"#),
            0.8,
            &overrides,
        );
        assert!(changed);
        let parsed: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(parsed["core_parameters"]["steering_scale"], 0.8);

        let (out, changed) = inject_steering_scale(
            Bytes::from_static(br#"{"model":"base","core_parameters":{"other":42}}"#),
            1.0,
            &overrides,
        );
        assert!(changed);
        let parsed: Value = serde_json::from_slice(&out).unwrap();
        assert_eq!(parsed["core_parameters"]["other"], 42);
        assert_eq!(parsed["core_parameters"]["steering_scale"], 1.0);

        let raw = Bytes::from_static(
            br#"{"model":"custom-model","core_parameters":{"steering_scale":0.0}}"#,
        );
        let (out, changed) = inject_steering_scale(raw.clone(), 1.0, &overrides);
        assert!(!changed);
        assert_eq!(out, raw);

        let raw = Bytes::from_static(br#"{"model":"base","core_parameters":[1,2]}"#);
        let (out, changed) = inject_steering_scale(raw.clone(), 1.0, &overrides);
        assert!(!changed);
        assert_eq!(out, raw);

        let raw = Bytes::from_static(b"{not-json");
        let (out, changed) = inject_steering_scale(raw.clone(), 1.0, &overrides);
        assert!(!changed);
        assert_eq!(out, raw);
    }

    #[test]
    fn strip_hop_by_hop_removes_connection_nominated_headers() {
        let mut hdrs = HeaderMap::new();
        hdrs.insert(
            "connection",
            HeaderValue::from_static("keep-alive, X-Custom-Hop"),
        );
        hdrs.insert("x-custom-hop", HeaderValue::from_static("drop-me"));
        hdrs.insert("transfer-encoding", HeaderValue::from_static("chunked"));
        hdrs.insert("x-keep", HeaderValue::from_static("stay"));

        strip_hop_by_hop_headers(&mut hdrs);
        assert!(!hdrs.contains_key("connection"));
        assert!(!hdrs.contains_key("x-custom-hop"));
        assert!(!hdrs.contains_key("transfer-encoding"));
        assert_eq!(hdrs.get("x-keep").unwrap(), "stay");
    }
}
