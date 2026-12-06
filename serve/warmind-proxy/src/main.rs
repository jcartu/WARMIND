#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::time::Duration;

use clap::Parser;
use tokio::net::TcpListener;
use warmind_proxy::{
    DEFAULT_CLIENT_BODY_TIMEOUT, ProxyConfig, parse_listen_addr, parse_model_scale, parse_scale,
    parse_upstream, serve_with_shutdown,
};

#[derive(Debug, Parser)]
#[command(
    name = "warmind-proxy",
    version,
    about = "Low-overhead HTTP/SSE steering_scale reverse proxy for WARMIND DUO cores on Flare"
)]
struct Cli {
    /// Local IP address and port to bind (IP:PORT or [IPv6]:PORT)
    #[arg(long, default_value = "127.0.0.1:8001")]
    listen: String,

    /// Upstream Flare server host:port or http:// URL
    #[arg(long, default_value = "127.0.0.1:8000")]
    upstream: String,

    /// Default steering_scale injected in [0.0, 1.0] when omitted by the caller
    #[arg(long = "scale", alias = "steering-scale", default_value = "1.0")]
    scale: String,

    /// Per-model steering_scale override in NAME=VAL format (repeatable)
    #[arg(long = "model-scale", value_name = "NAME=VAL")]
    model_scales: Vec<String>,

    /// Maximum request body size in bytes for buffered JSON injection endpoints and Content-Length requests (default 64 MiB)
    #[arg(long, default_value_t = 64 * 1024 * 1024)]
    max_body_bytes: usize,

    /// Upstream response header timeout in seconds (default 1800)
    #[arg(long, default_value_t = 1800)]
    timeout_secs: u64,
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = signal(SignalKind::terminate()).ok();
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = async {
                if let Some(ref mut s) = sigterm {
                    s.recv().await;
                } else {
                    std::future::pending::<()>().await;
                }
            } => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[tokio::main]
async fn main() {
    let cli = Cli::parse();

    let listen_addr = match parse_listen_addr(&cli.listen) {
        Ok(addr) => addr,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    let upstream = match parse_upstream(&cli.upstream) {
        Ok(u) => u,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    let default_scale = match parse_scale(&cli.scale) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(2);
        }
    };
    let mut model_scales = HashMap::new();
    for spec in &cli.model_scales {
        match parse_model_scale(spec) {
            Ok((name, val)) => {
                model_scales.insert(name, val);
            }
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(2);
            }
        }
    }
    if cli.max_body_bytes == 0 {
        eprintln!("error: --max-body-bytes must be greater than 0");
        std::process::exit(2);
    }
    if cli.timeout_secs == 0 {
        eprintln!("error: --timeout-secs must be greater than 0");
        std::process::exit(2);
    }

    let listener = match TcpListener::bind(listen_addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: failed to bind {listen_addr}: {e}");
            std::process::exit(1);
        }
    };
    let bound = listener.local_addr().unwrap_or(listen_addr);
    println!(
        "[warmind-proxy] http://{bound} -> http://{}{} (default steering_scale={default_scale}, model_overrides={})",
        upstream.authority,
        upstream.base_path,
        model_scales.len()
    );

    let config = ProxyConfig {
        upstream,
        default_scale,
        model_scales,
        max_body_bytes: cli.max_body_bytes,
        upstream_timeout: Duration::from_secs(cli.timeout_secs),
        client_body_timeout: DEFAULT_CLIENT_BODY_TIMEOUT,
    };

    if let Err(e) = serve_with_shutdown(listener, config, shutdown_signal()).await {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
