mod codec;
mod engine;
mod fusion;
mod ownership;
mod queue;
mod resize;
mod wire;
use axum::{
    Router,
    body::{Body, to_bytes},
    extract::ConnectInfo,
    http::{Request, Response, StatusCode},
};
use pyo3::{prelude::*, types::PyBytes};
use std::{
    net::SocketAddr,
    sync::atomic::{AtomicU64, Ordering::Relaxed},
    time::Duration,
};
static REQUESTS: AtomicU64 = AtomicU64::new(0);
static INSPECTIONS: queue::Queue = queue::Queue::new(8);
const MAX_QUEUE_WAIT: Duration = Duration::from_secs(30);
const MAX: usize = 16 * 1024 * 1024 + 65536;
type Reply = (u16, Vec<(Vec<u8>, Vec<u8>)>, Vec<u8>);

fn error(code: StatusCode, message: &str) -> Response<Body> {
    Response::builder()
        .status(code)
        .header("content-type", "application/json")
        .header("cache-control", "no-store")
        .body(Body::from(
            serde_json::json!({"detail":message}).to_string(),
        ))
        .unwrap()
}

async fn handle(ConnectInfo(peer): ConnectInfo<SocketAddr>, req: Request<Body>) -> Response<Body> {
    REQUESTS.fetch_add(1, Relaxed);
    let (head, body) = req.into_parts();
    if head.method == axum::http::Method::POST
        && (head.headers.contains_key("transfer-encoding")
            || head
                .headers
                .get("content-length")
                .and_then(|v| v.to_str().ok()?.parse::<usize>().ok())
                .is_none_or(|n| n > MAX))
    {
        return error(
            StatusCode::PAYLOAD_TOO_LARGE,
            "Send an image up to 16 MiB with a content length.",
        );
    }
    // Reserve before buffering a large upload, but only line up for the GPU
    // after the body has arrived. Slow clients must not occupy the worker.
    let admission = if queue::is_inspection(&head.method, head.uri.path()) {
        match INSPECTIONS.reserve() {
            Ok(ticket) => Some(ticket),
            Err(busy) => return busy.reject_upload(body).await,
        }
    } else {
        None
    };
    let data = match tokio::time::timeout(Duration::from_secs(45), to_bytes(body, MAX)).await {
        Ok(Ok(v)) => v,
        Ok(Err(_)) => return error(StatusCode::PAYLOAD_TOO_LARGE, "Maximum 16 MiB."),
        Err(_) => return error(StatusCode::REQUEST_TIMEOUT, "Upload timed out"),
    };
    let path = head.uri.path().to_owned();
    let metrics = path == "/metrics";
    let health = path == "/health";
    let turn = match admission {
        Some(ticket) => match ticket.wait(MAX_QUEUE_WAIT).await {
            Ok(turn) => Some(turn),
            Err(busy) => return busy.response(),
        },
        None => None,
    };
    let wait_ms = turn.as_ref().map(|turn| turn.wait.as_millis() as u64);
    let answer = tokio::task::spawn_blocking(move || {
        // A disconnected HTTP caller cannot cancel an already running bridge call.
        // Keep the permit with the work until the bridge has finished.
        let _turn = turn;
        Python::attach(|py| -> PyResult<Reply> {
            let headers: Vec<_> = head
                .headers
                .iter()
                .map(|(k, v)| {
                    (
                        PyBytes::new(py, k.as_str().as_bytes()),
                        PyBytes::new(py, v.as_bytes()),
                    )
                })
                .collect();
            py.import("adapter")?
                .getattr("dispatch")?
                .call1((
                    head.method.as_str(),
                    path,
                    head.uri.query().unwrap_or(""),
                    peer.ip().to_string(),
                    peer.port(),
                    headers,
                    PyBytes::new(py, &data),
                ))?
                .extract()
        })
    })
    .await;
    let (status, headers, mut payload) = match answer {
        Ok(Ok(r)) => r,
        other => {
            if let Ok(Err(e)) = other {
                eprintln!("Inspection bridge error: {e}")
            };
            return error(
                StatusCode::SERVICE_UNAVAILABLE,
                "Inspection service unavailable",
            );
        }
    };
    let mut response = Response::builder().status(status);
    if let Some(ms) = wait_ms {
        response = response.header("x-serein-queue-ms", ms);
    }
    for (k, v) in headers {
        if k != b"content-length" && k != b"transfer-encoding" && k != b"connection" {
            response = response.header(k.as_slice(), v.as_slice());
        }
    }
    if metrics && status == 200 {
        payload.extend(INSPECTIONS.metrics().as_bytes());
        payload.extend(format!("\nserein_rust_requests_total {}\nserein_triton_startup_probes_total {}\nserein_triton_grpc_success_total {}\nserein_triton_grpc_failures_total {}\nserein_triton_grpc_duration_seconds_total {}\n",
            REQUESTS.load(Relaxed),wire::STARTUP_PROBES.load(Relaxed),wire::SUCCESS.load(Relaxed),wire::FAILURE.load(Relaxed),wire::MICROS.load(Relaxed) as f64/1e6).as_bytes());
    }
    if health && status == 200 {
        response = response.header("x-serein-runtime", "rust-triton-grpc");
    }
    response
        .body(Body::from(payload))
        .unwrap_or_else(|_| error(StatusCode::BAD_GATEWAY, "Invalid response"))
}

async fn shutdown() {
    let mut term =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).unwrap();
    tokio::select! {_=tokio::signal::ctrl_c()=>(),_=term.recv()=>()}
}

fn control(action: &str) -> PyResult<()> {
    Python::attach(|py| {
        py.import("adapter")?.getattr(action)?.call0()?;
        Ok(())
    })
}
#[tokio::main(worker_threads = 4)]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args().nth(1).as_deref() == Some("--verify") {
        pyo3::append_to_inittab!(inference);
        let status = Python::attach(|py| -> PyResult<i32> {
            let tools = py.import("verify")?;
            tools.getattr("run")?.call0()?.extract()
        })?;
        std::process::exit(status);
    }
    let server = wire::Triton::connect();
    let mut ready = false;
    for _ in 0..45 {
        if server.startup_ready().await {
            ready = true;
            break;
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
    if !ready {
        return Err("Triton is unavailable".into());
    }
    engine::init(server);
    pyo3::append_to_inittab!(inference);
    tokio::task::spawn_blocking(|| control("start")).await??;
    let addr = std::env::var("SEREIN_LISTEN").unwrap_or_else(|_| "127.0.0.1:18765".to_string());
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    eprintln!("Serein {} on {addr}", env!("CARGO_PKG_VERSION"));
    let app = Router::new().fallback(handle);
    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .with_graceful_shutdown(shutdown())
    .await?;
    tokio::task::spawn_blocking(|| control("stop")).await??;
    Ok(())
}
use engine::inference;
