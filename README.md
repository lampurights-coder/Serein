# Serein

Open the [LAN inspector](http://192.168.10.10:8765/serein/compare) or [assessment dashboard](http://192.168.10.10:18776/).
This is a private LAN app. The allowed clients are configured in src/serein/api/guard.py.
History is shared by all of those clients. Do not expose it on the internet.

## Start and stop Docker on the 3090

Sign in as `talie`. The root [docker-compose.yml](docker-compose.yml) owns all five containers.

```bash
cd /home/talie/arshia/Serein
docker compose up -d
docker compose ps
```

Run `docker compose down` in that directory to stop and remove the five containers. Run `docker compose up -d` to recreate them. These commands preserve the bind-mounted data and local images. For a temporary pause, `docker compose stop` keeps the stopped containers. To wait for all health checks when starting, use `docker compose up -d --wait`.

| Service | Local address | Purpose |
|---|---|---|
| triton | 127.0.0.1:18081 | NVIDIA Triton gRPC with read-only engine mounts |
| api | 127.0.0.1:18765 | Rust API and comparison UI |
| assessment | 127.0.0.1:8777 | Rust assessment service |
| minio | 127.0.0.1:19100 and 19101 | Inspection storage and console |
| prometheus | 127.0.0.1:9090 | Metrics and target health |

Run `docker compose logs --tail 50 api triton` for inference diagnostics. The API waits for the Serein model and MinIO. Assessment waits for MinIO.

Use the existing 3090 images, Python and TensorRT libraries, engine paths and mounted HDD. The manifest requires the private files `~/.config/serein/comparison.env`, `~/.config/serein/minio.env` and `assessment-async/.env`. Keep them outside Git. Use `docker compose config --quiet` to validate without printing resolved secrets. Missing bind sources cause startup to fail so an unmounted disk cannot silently become a new empty archive.

The MinIO archive lives under `/talie-hdd/00/tasks/ardalan/exports/Serein/inspection-archive`. Reports use `~/.local/share/serein-async`, Rust inspection history uses `~/.local/share/serein-triton` and Prometheus uses `data/metrics`. The model files stay in place.

The existing LAN inspector on 8765, assessment viewer on 8776 and LAN proxy on 18776 run under user systemd. They remain running during `docker compose down`, with storage and assessment unavailable until Compose starts again. On this server, `bash ~/serein.sh start` and `bash ~/serein.sh stop` manage Docker and those host services together.

### Run from a second checkout on the same host

Set `SEREIN_RUNTIME_DIR` to the absolute path of the existing installation
to reuse its models, native libraries, tools, assessment settings and
Prometheus data. Leave `SEREIN_HOME` unset to load source, configuration and
web assets from the current checkout. Existing installs can leave both unset.

```bash
export SEREIN_RUNTIME_DIR=/home/talie/arshia/Serein
docker compose config --quiet
docker compose ps
```

Both checkouts address the same five containers. Starting from a second
checkout can recreate them with new source mounts. Rebuild images explicitly
when changing compiled code. The model files and private settings stay on the
host.

## Model weights and MLflow

Connect to the team network to open [MLflow](http://192.168.10.10:5000). Click a model name for the run and its **Artifacts** tab, or click a field name to open the JSON containing the checkpoint location. **MLflow stores references.** The weight files live on the RTX 3090 and require an authorized SSH account. Git access alone does not grant access to the files.

| MLflow run | Checkpoint location in JSON | Checkpoint size | Deployed folder under `models/` |
|---|---|---:|---|
| [SAM 3 parts, epoch 6](http://192.168.10.10:5000/#/experiments/1/runs/08528fddcd9c4561a86ed271c86ead96) | [`weight`](http://192.168.10.10:5000/api/2.0/mlflow-artifacts/artifacts/1/08528fddcd9c4561a86ed271c86ead96/artifacts/model/checkpoint-reference.json) | 10.08 GB | `parts/` and `parts-batch7/` |
| [YOLO26x parts](http://192.168.10.10:5000/#/experiments/1/runs/975dc35761974ac5a0244a05e15bc717) | [`checkpoint_uri`](http://192.168.10.10:5000/api/2.0/mlflow-artifacts/artifacts/1/975dc35761974ac5a0244a05e15bc717/artifacts/best-checkpoint/checkpoint-reference.json) | 142 MB | `yolo/` |
| [SAM 3.1 CarDD damage, epoch 2](http://192.168.10.10:5000/#/experiments/2/runs/520523c610114b2fb18c0ba5ab91049c) | [`checkpoint_path`](http://192.168.10.10:5000/api/2.0/mlflow-artifacts/artifacts/2/520523c610114b2fb18c0ba5ab91049c/artifacts/training/provenance.json) | 10.08 GB | `sam-damage/` ([engine list](http://192.168.10.10:5000/api/2.0/mlflow-artifacts/artifacts/2/520523c610114b2fb18c0ba5ab91049c/artifacts/runtime-reference/checkpoint-reference.json)) |
| [Mask2Former Swin-L damage](http://192.168.10.10:5000/#/experiments/2/runs/f36eeb6bfd874ec2a9cf1641f3505afb) | [`checkpoint_path`](http://192.168.10.10:5000/api/2.0/mlflow-artifacts/artifacts/2/f36eeb6bfd874ec2a9cf1641f3505afb/artifacts/deployment-validation/provenance.json) | 2.59 GB | `swin/` ([engine list](http://192.168.10.10:5000/api/2.0/mlflow-artifacts/artifacts/2/f36eeb6bfd874ec2a9cf1641f3505afb/artifacts/runtime-reference/checkpoint-reference.json)) |
| [RF-DETR Seg 2XL parts](http://192.168.10.10:5000/#/experiments/1/runs/0a8ed84ab07a4a1b932741ce18fb6faf) | [`checkpoint_uri`](http://192.168.10.10:5000/api/2.0/mlflow-artifacts/artifacts/1/0a8ed84ab07a4a1b932741ce18fb6faf/artifacts/best-checkpoint/checkpoint-reference.json) | 154 MB | Evaluation only |

### Download a training checkpoint

1. Open the checkpoint JSON above and copy the value of the linked field. For `checkpoint_uri`, remove the `file://` prefix and keep the leading `/`.
2. From a separate download directory on your machine, use OpenSSH 9+ with your own username and the absolute path from the JSON. Keep the quotes for paths with spaces. Give each model a distinct destination name because several checkpoints are named `best.pt`.

```sh
scp "YOUR_USER@192.168.10.10:/absolute/path/from/MLflow/best.pt" ./sam-parts-best.pt
```

3. Compare the downloaded file with the recorded size or SHA-256 when available. The SAM parts record uses `sha256`. YOLO and RF-DETR use `checkpoint_sha256`.

### Get the deployed TensorRT files

On the existing 3090, reuse the linked `models/` directory. For another compatible deployment, the complete runtime set is about **3.06 GB**. It includes the four active models, the `filters/` files for vehicle verification, rotation and viewpoint, and `manifest.json`. Run this from a new download directory to avoid overwriting an existing deployment.

```sh
scp -r "YOUR_USER@192.168.10.10:/home/talie/arshia/Serein/models" ./serein-runtime
```

The two damage engine lists include per-file sizes and SHA-256 hashes. The parts runs point to training checkpoints. Use the deployed folders for inference. Check the target GPU, TensorRT environment, export adapters and paths in the [runtime guide](docs/runtime.md) before starting the service.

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

The LAN services use user systemd with lingering. Prometheus runs under Compose.

    systemctl --user status serein serein-assessment-ui serein-assessment-lan
    docker compose ps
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
