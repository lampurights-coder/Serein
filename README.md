# Serein

Open http://192.168.10.10:8765/serein for the inspector and /docs for the API.
This is a private LAN app. The allowed clients are configured in src/serein/api/guard.py.
History is shared by all of those clients. Do not expose it on the internet.

## Working on Serein

The inspection service runs on one private GPU host. The repository includes application
code, configuration, tests and deployment examples. Model weights, TensorRT engines,
GPU export adapters, credentials, user uploads and SQLite history stay on the host.

```text
config/                 Matching thresholds and part names
src/serein/
  app.py                FastAPI application and the single GPU lifecycle
  settings.py           Deployment paths
  inspections.py        Local inspection and report assembly
  api/                  HTTP routes and access checks
  inference/            Vehicle gate, orientation, prompt routing, parts and damage
  matching/             Mask evidence, panel ownership and snapshot compatibility
  rendering/            Colors, grouped findings, intersections and selectable overlays
  review/               Luna, approval, review history and billing
  storage/              SQLite records and repositories
  evaluation/           Offline evaluation and receipt reconciliation
native/                 Rust source and build scripts
web/                    Browser assets
pricing/                Separate price service
deploy/                 systemd and Prometheus configuration
scripts/                Operator utilities
tests/                  Offline tests and opt-in diagnostics
```

### Offline tests

Use a Python 3.12 environment from the repository root.

```sh
python -m pip install -e '.[test]'
python -B -m pytest -q
```

Tests use synthetic cases and temporary databases. See [deployment and rollback](docs/runtime.md)
for the GPU service. The live comparison UI is at [/serein/compare](http://192.168.10.10:8765/serein/compare).

## Endpoints

* POST /car-part runs the gate, rotation, parts SAM and YOLO.
* POST /car-damage adds Swin-L and CarDD SAM damage and produces panel findings.
* POST /vlm-call additionally sends the upright photo and an annotated version to OpenAI Luna.
  There is at most one external model request for an eligible inspection. A skipped or failed review
  keeps the local findings. Check inspection.review for the actual outcome.
* GET /health, /config, /metrics and /monitoring show status, settings, Prometheus text and recent samples.
* GET /inspections, /inspections/{id} and /inspections/{id}/image/{clean|marked|original} read SQLite.
* /fusion and /parts keep the earlier detailed UI and diagnostics. Only the new inspection endpoints
  write Serein history and per-inspection metrics.

Send multipart field file (JPEG, PNG or WebP, up to 16 MiB). Optional damage_conf and parts_conf
default to 0.30. The form also accepts rotation, adaptive and force. Example from this host

    curl -F file=@photo.jpg http://192.168.10.10:8765/car-damage

## Operations

The two systemd user units are enabled with user lingering. Commands on the 3090

    systemctl --user status serein serein-prometheus
    systemctl --user restart serein
    journalctl --user -u serein -n 30
    curl http://127.0.0.1:9090/api/v1/targets

Serein runs one worker. Avoid starting a second instance on the same GPU.
The user-only OpenAI key is read for each review from ~/.config/serein/openai.key (0600).
Set it only on the server. HTTPS checks the remote certificate. Windows is not a dependency.
Keep the original engine directories and helper Python environment available. The active
model artifacts live under models with their old names pointing back via symlinks.
models/manifest.json records the inodes and original paths. Original training weights are untouched.
Data and models use the large HDD. Database data/serein.sqlite3 stores the original bytes, previews
and JSON including usage. There is no automatic deletion of images. Back up using SQLite's backup API.
Uploads pause below 5 GiB free. Prometheus is loopback only with 7 days / 256 MB retention targets.
Settings and launch copies live in deploy/. The Rust JPEG, mask intersection and blend routines
live in native/pixel2.rs. Rebuild with python3 native/build2.py only with the service stopped.
Run tests/native_parity.py in the sam environment with src on PYTHONPATH.
tests/direct_photo.py is a billable diagnostic. Do not run it for routine health checks.

## Measurement

High requires at least 0.30 cross-model mask IoU. Classes can disagree. The server enforces
retention of high regions. The visible fraction uses the pixel union clipped to the part.
It is not physical severity, a repair recommendation or a cost estimate.
Per-image API cost uses standard gpt-6-luna rates (USD per million, 0.10 input, 0.01 cached,
0.50 output) in src/serein/review/luna.py, excluding external credits and local power. Source
https://developers.openai.com/api/docs/pricing
Process and total device peaks are sampled approximately every 10 ms during inference.
Device power includes other workloads. Timing excludes upload, database commit and response transfer.
Individual stages overlap their totals. Prometheus counters reset on service restart.
Use SQLite for durable per-image results and look up unknown charges with the provider.

## Damage comparison pilot

The editable source is in this Serein directory. The existing service remains
the single GPU worker. The comparison uses that worker's existing model paths,
and its database tables live on the same HDD-backed SQLite volume.

Comparison routes are disabled by default. To enable the private comparison at
the next scheduled Serein restart, set `SEREIN_REVIEW_V3=1` and provision
a private `SEREIN_REVIEW_OWNER_KEY` of at least 32 characters in the service's
private environment. Use HTTPS for the default secure cookie. For the existing
restricted HTTP LAN, `SEREIN_REVIEW_HTTP_LAN=1` opts into a cookie without the
Secure attribute. Keep that service limited to the configured private clients.

Luna stays disabled unless `SEREIN_REVIEW_EXTERNAL=1` and the server has an
explicit `SEREIN_REVIEW_APPROVAL` reference. Define the approved evaluation
budget and independent evidence criteria before paid trials. For a bounded pilot,
configure `SEREIN_REVIEW_BUDGET_USD` and an independently verified upper bound
`SEREIN_REVIEW_CALL_BOUND_USD`. Pending and unknown charges reserve that bound.
Billing values remain unconfirmed until exact provider evidence arrives.

Back up SQLite with the SQLite backup API. Stop new review dispatches by
disabling external review at the next scheduled restart. Keep the companion
tables for reconciliation. A dispatched attempt with an uncertain outcome
becomes unreviewed on restart and is never automatically replayed. A deliberate
fresh action has its own billing row. The HDD reserve remains 5 GiB plus
estimated pending write space.
