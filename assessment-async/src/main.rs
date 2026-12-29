use axum::{
    extract::State,
    http::StatusCode,
    routing::{get, post},
    Json, Router,
};
use serde::Deserialize;
use serde_json::{json, Value as V};
use std::{
    collections::HashSet,
    process::Stdio,
    sync::{
        atomic::{AtomicUsize as Counter, Ordering::SeqCst},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};
use tokio::{
    fs,
    io::AsyncWriteExt,
    process::Command,
    time::{sleep, timeout},
};
#[derive(Default)]
struct Gauge {
    active: Counter,
    peak: Counter,
}
struct Hold<'a>(&'a Gauge);
impl Gauge {
    fn enter(&self) -> Hold<'_> {
        let n = self.active.fetch_add(1, SeqCst) + 1;
        self.peak.fetch_max(n, SeqCst);
        Hold(self)
    }
}
impl Drop for Hold<'_> {
    fn drop(&mut self) {
        self.0.active.fetch_sub(1, SeqCst);
    }
}
const CODES: [&str; 9] = [
    "success",
    "archive",
    "provider",
    "validation",
    "storage",
    "duplicate",
    "capacity",
    "timeout",
    "invalid",
];
#[derive(Default)]
struct Metrics {
    jobs: Gauge,
    calls: Gauge,
    results: [Counter; 9],
    ms: Counter,
    total_calls: Counter,
    failed_calls: Counter,
    fallbacks: Counter,
}
struct App {
    http: reqwest::Client,
    active: Mutex<HashSet<String>>,
    metrics: [Metrics; 2],
}
struct Lease<'a>(&'a App, String);
impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.0.active.lock().unwrap().remove(&self.1);
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    inspection: String,
    #[serde(default)]
    view: Option<String>,
    #[serde(default)]
    live: bool,
    #[serde(default)]
    fail_test: bool,
    #[serde(default)]
    token_test: bool,
}
type R = Result<V, usize>;
async fn helper(input: V, code: usize) -> R {
    let mut p = Command::new("python")
        .args(["-B", "bridge.py"])
        .env_remove("OPENAI_API_KEY")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .map_err(|_| code)?;
    p.stdin
        .take()
        .unwrap()
        .write_all(&serde_json::to_vec(&input).unwrap())
        .await
        .map_err(|_| code)?;
    let out = p.wait_with_output().await.map_err(|_| code)?;
    if !out.status.success() {
        return Err(code);
    }
    serde_json::from_slice(&out.stdout).map_err(|_| code)
}
async fn call(app: &App, m: &Metrics, body: &V, key: Option<&str>, fail: bool) -> R {
    let _call = m.calls.enter();
    m.total_calls.fetch_add(1, SeqCst);
    let req = match key {
        Some(k) => app
            .http
            .post("https://api.openai.com/v1/responses")
            .bearer_auth(k),
        None => app.http.post(if fail {
            "http://127.0.0.1:8777/mock-error"
        } else {
            "http://127.0.0.1:8777/mock"
        }),
    };
    let answer = async {
        let response = req
            .json(body)
            .send()
            .await
            .map_err(|e| if e.is_timeout() { 7usize } else { 2 })?
            .error_for_status()
            .map_err(|_| 2usize)?;
        let reply = response.json::<V>().await.map_err(|_| 3usize)?;
        if reply["status"] == "incomplete"
            && reply["incomplete_details"]["reason"] == "max_output_tokens"
        {
            m.failed_calls.fetch_add(1, SeqCst);
        }
        Ok(reply)
    }
    .await;
    if answer.is_err() {
        m.failed_calls.fetch_add(1, SeqCst);
    }
    answer
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MissingQuery {
    inspection: String,
    #[serde(default)]
    preview: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct MissingEdit {
    inspection: String,
    finding_id: String,
    names: Vec<String>,
    expected_names: Vec<String>,
}

async fn missing_read(
    State(app): State<Arc<App>>,
    axum::extract::Query(q): axum::extract::Query<MissingQuery>,
) -> (StatusCode, Json<V>) {
    missing_request(&app, &q.inspection, json!({"preview":q.preview})).await
}

async fn missing_save(
    State(app): State<Arc<App>>,
    Json(q): Json<MissingEdit>,
) -> (StatusCode, Json<V>) {
    missing_request(
        &app,
        &q.inspection,
        json!({"finding_id":q.finding_id,"names":q.names,"expected_names":q.expected_names}),
    )
    .await
}

async fn missing_request(app: &App, id: &str, op: V) -> (StatusCode, Json<V>) {
    let fail = |status, message: &str| (status, Json(json!({"error":message})));
    if !valid_inspection(id) {
        return fail(StatusCode::BAD_REQUEST, "Invalid inspection path");
    }
    let k = format!("live/{id}");
    {
        let mut active = app.active.lock().unwrap();
        if active.contains(&k) {
            return fail(StatusCode::CONFLICT, "Inspection busy");
        }
        if active.len() >= 8 {
            return fail(StatusCode::TOO_MANY_REQUESTS, "Capacity reached");
        }
        active.insert(k.clone());
    }
    let _lease = Lease(app, k);
    match timeout(
        Duration::from_secs(30),
        helper(json!({"inspection":id,"manual":op}), 4),
    )
    .await
    {
        Ok(Ok(mut reply)) => {
            let status = match reply
                .as_object_mut()
                .and_then(|o| o.remove("_status"))
                .and_then(|v| v.as_u64())
            {
                Some(404) => StatusCode::NOT_FOUND,
                Some(409) => StatusCode::CONFLICT,
                Some(422) => StatusCode::UNPROCESSABLE_ENTITY,
                _ => StatusCode::OK,
            };
            (status, Json(reply))
        }
        Ok(Err(_)) => fail(
            StatusCode::BAD_GATEWAY,
            "Archive unavailable. Reload to check saved names.",
        ),
        Err(_) => fail(
            StatusCode::GATEWAY_TIMEOUT,
            "Archive timed out. Reload to check saved names.",
        ),
    }
}

fn valid_inspection(id: &str) -> bool {
    id.len() == 43
        && id.bytes().enumerate().all(|(i, c)| match i {
            4 | 7 | 10 => c == b'/',
            0..=9 => c.is_ascii_digit(),
            _ => c.is_ascii_hexdigit() && !c.is_ascii_uppercase(),
        })
}

async fn run(app: &App, m: &Metrics, input: &Input) -> R {
    let id = &input.inspection;
    if let Some(view) = input.view.as_deref() {
        if !matches!(
            view,
            "front"
                | "rear"
                | "left"
                | "right"
                | "front-left"
                | "front-right"
                | "rear-left"
                | "rear-right"
                | "other"
                | "unknown"
        ) {
            return Err(8);
        }
    }
    if !valid_inspection(id) || input.live && (input.fail_test || input.token_test) {
        return Err(8);
    }
    let mode = if input.live { "live" } else { "test" };
    let k = format!("{mode}/{id}");
    {
        let mut a = app.active.lock().unwrap();
        if a.contains(&k) {
            return Err(5);
        }
        if a.len() >= 8 {
            return Err(6);
        }
        a.insert(k.clone());
    }
    let _lease = Lease(app, k);
    let _job = m.jobs.enter();
    let mut prep = helper(
        json!({"inspection":id,"test":!input.live,"view":input.view}),
        1,
    )
    .await?;
    if input.token_test && !prep["bodies"].is_null() {
        let last = prep["bodies"]
            .as_array_mut()
            .and_then(|b| b.last_mut())
            .ok_or(1usize)?;
        last["fixture"] =
            json!({"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"}});
    }
    let mut report = if prep["bodies"].is_null() {
        prep["report"].take()
    } else {
        let key = if input.live {
            std::env::var("OPENAI_API_KEY").ok()
        } else {
            None
        };
        let token = key.as_deref().map(str::trim).filter(|s| !s.is_empty());
        let mut answers = Vec::new();
        let mut fallback = None;
        if input.live && token.is_none() {
            fallback = Some("credentials");
        } else {
            // Automatic replacements still need a view check, never a scoring call.
            let results = match prep["bodies"].as_array().map(Vec::as_slice) {
                Some([identity]) => vec![call(app, m, identity, token, input.fail_test).await],
                Some([identity, scores]) => {
                    let (a, b) = tokio::join!(
                        call(app, m, identity, token, false),
                        call(app, m, scores, token, input.fail_test)
                    );
                    vec![a, b]
                }
                _ => return Err(1),
            };
            for result in results {
                match result {
                    Ok(reply) => {
                        if reply["status"] == "incomplete"
                            && reply["incomplete_details"]["reason"] == "max_output_tokens"
                        {
                            fallback = Some("token_limit");
                        }
                        answers.push(reply);
                    }
                    Err(2 | 7) => fallback = Some("provider_unavailable"),
                    Err(code) => return Err(code),
                }
            }
        }
        let mut payload = json!({"data":prep["data"],"source":prep["source"],"answers":answers,"live":input.live});
        if let Some(reason) = fallback {
            payload["fallback"] = json!(reason);
        }
        helper(payload, 3).await?
    };
    report["mode"] = json!(mode);
    report["inspection"] = json!(id);
    let uid = fs::read_to_string("/proc/sys/kernel/random/uuid")
        .await
        .map_err(|_| 4usize)?;
    let name = format!("{mode}-{}-{}", &id[11..], uid.trim());
    report["result_id"] = json!(name);
    let temp = format!("/reports/{name}.tmp");
    fs::write(&temp, serde_json::to_vec(&report).unwrap())
        .await
        .map_err(|_| 4usize)?;
    fs::rename(temp, format!("/reports/{name}.json"))
        .await
        .map_err(|_| 4usize)?;
    Ok(report)
}
async fn assess(State(app): State<Arc<App>>, Json(input): Json<Input>) -> (StatusCode, Json<V>) {
    let m = &app.metrics[input.live as usize];
    let start = Instant::now();
    let r = timeout(Duration::from_secs(100), run(&app, m, &input))
        .await
        .unwrap_or(Err(7));
    if r.as_ref().is_ok_and(|v| v["fallback"].is_string()) {
        m.fallbacks.fetch_add(1, SeqCst);
    }
    let code = r.as_ref().err().copied().unwrap_or(0);
    m.results[code].fetch_add(1, SeqCst);
    m.ms.fetch_add(start.elapsed().as_millis() as usize, SeqCst);
    let status = [200, 422, 502, 502, 500, 409, 429, 504, 400][code];
    (
        StatusCode::from_u16(status).unwrap(),
        Json(r.unwrap_or_else(|_| json!({"error":CODES[code],"inspection":input.inspection}))),
    )
}
async fn metrics(State(app): State<Arc<App>>) -> String {
    let mut out = String::new();
    for (mode, m) in ["test", "live"].into_iter().zip(&app.metrics) {
        for (label, c) in CODES.iter().zip(&m.results) {
            out += &format!(
                "assessment_requests_total{{mode=\"{mode}\",result=\"{label}\"}} {}\n",
                c.load(SeqCst)
            );
        }
        for (name, n) in [
            ("in_flight", &m.jobs.active),
            ("peak", &m.jobs.peak),
            ("provider_in_flight", &m.calls.active),
            ("provider_peak", &m.calls.peak),
            ("provider_calls_total", &m.total_calls),
            ("provider_errors_total", &m.failed_calls),
            ("fallback_total", &m.fallbacks),
            ("elapsed_milliseconds_total", &m.ms),
        ] {
            out += &format!("assessment_{name}{{mode=\"{mode}\"}} {}\n", n.load(SeqCst));
        }
    }
    out
}
async fn mock(Json(body): Json<V>) -> Json<V> {
    sleep(Duration::from_millis(1800)).await;
    Json(body["fixture"].clone())
}
#[tokio::main(worker_threads = 4)]
async fn main() {
    let app = Arc::new(App {
        http: reqwest::Client::builder()
            .timeout(Duration::from_secs(75))
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
            .build()
            .unwrap(),
        active: Default::default(),
        metrics: Default::default(),
    });
    let router = Router::new()
        .route("/health", get(|| async { "ready" }))
        .route("/metrics", get(metrics))
        .route("/assess", post(assess))
        .route("/missing-components", get(missing_read).put(missing_save))
        .route(
            "/missing",
            get(|| async { axum::response::Html(include_str!("../missing.html")) }),
        )
        .route("/mock", post(mock))
        .route("/mock-error", post(|| async { StatusCode::BAD_GATEWAY }))
        .layer(axum::extract::DefaultBodyLimit::max(12 * 1024 * 1024))
        .with_state(app);
    axum::serve(
        tokio::net::TcpListener::bind("127.0.0.1:8777")
            .await
            .unwrap(),
        router,
    )
    .with_graceful_shutdown(async {
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
            .unwrap()
            .recv()
            .await;
    })
    .await
    .unwrap();
}
