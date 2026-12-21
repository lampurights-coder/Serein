from prometheus_client import Counter, Gauge, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response
from serein.inference import gpu
from serein.storage import history as storage
import shutil

hist = Histogram(
    "serein_stage_seconds",
    "Per-image stage latency",
    ["endpoint", "stage"],
    buckets=(
        0.001,
        0.003,
        0.005,
        0.01,
        0.025,
        0.05,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.75,
        1,
        2,
        5,
        10,
        20,
        40,
        80,
        120,
    ),
)
images = Counter("serein_images", "Completed inspections", ["endpoint", "review"])
errors = Counter("serein_errors", "Failed requests", ["endpoint", "code"])
tokens = Counter("serein_luna_tokens", "Luna token usage", ["kind"])
cost = Counter("serein_luna_estimated_usd", "Estimated API cost from observed token counts")
unknown = Counter("serein_luna_cost_unknown", "Reviews without returned token usage")
last_cost = Gauge(
    "serein_last_image_api_cost_usd", "Last estimated API charge, NaN when unavailable", ["endpoint"]
)
last = Gauge("serein_last_image_inference_seconds", "Most recent local pipeline time", ["endpoint"])
vram = Gauge("serein_last_peak_vram_bytes", "Peak sampled during last local inference", ["scope"])
energy = Counter(
    "serein_device_joules", "Device energy in local inference windows, includes other GPU clients"
)


def observe(r):
    mode = r["mode"]
    images.labels(mode, r.get("inspection", {}).get("review", "parts")).inc()
    for k, v in r["timings"].items():
        hist.labels(mode, k).observe(v / 1000)
    last.labels(mode).set(r["timings"]["inference_ms"] / 1000)
    for scope in ["device", "process"]:
        n = r["gpu"]["peak_" + scope + "_bytes"]
        if n is not None:
            vram.labels(scope).set(n)
    if r["gpu"]["energy_j"] is not None:
        energy.inc(r["gpu"]["energy_j"])
    u = r["usage"]
    usd = u.get("cost_usd")
    last_cost.labels(mode).set(usd if usd is not None else float("nan"))
    if usd is None:
        unknown.inc()
    else:
        cost.inc(usd)
    for k, v in [
        ("input", u.get("input_tokens", 0) - u.get("cached_tokens", 0)),
        ("cached", u.get("cached_tokens", 0)),
        ("output", u.get("output_tokens", 0)),
    ]:
        tokens.labels(k).inc(v)


gauges = {
    k: Gauge("serein_gpu_" + k, "Live NVML " + k)
    for k in ("device_bytes", "free_bytes", "total_bytes", "process_bytes", "power_w", "util_pct")
}
disk = Gauge("serein_storage_free_bytes", "Free bytes on the Serein data drive")
db = Gauge("serein_sqlite_bytes", "SQLite database file size")


def metrics():
    for k, v in gpu.read().items():
        if k in gauges:
            gauges[k].set(v if v is not None else float("nan"))
    disk.set(shutil.disk_usage(storage.DB.parent).free)
    db.set(storage.DB.stat().st_size)
    return Response(content=generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})


review_events = Counter("serein_comparison_events", "V3 reuse and review outcomes", ["event"])
review_seconds = Histogram(
    "serein_comparison_review_seconds", "V3 provider and queue latency", ["stage"]
)
review_answers = Counter("serein_comparison_answers", "Target review outcomes", ["status"])


def observe_comparison(event, *, queue=None, elapsed=None, accepted=0, missing=0):
    review_events.labels(event).inc()
    if queue is not None:
        review_seconds.labels("queue").observe(queue)
    if elapsed is not None:
        review_seconds.labels("provider").observe(elapsed)
    review_answers.labels("accepted").inc(accepted)
    review_answers.labels("unreviewed").inc(missing)
