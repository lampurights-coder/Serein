# Asynchronous Serein assessment

The root docker-compose.yml defines the assessment service and its MinIO dependency. The local run.sh scopes lifecycle commands to assessment. Host networking on Linux reaches the existing local MinIO service. Prometheus scrapes loopback every five seconds. No GPU or main Serein API is required. It has no browser UI. The existing assessment viewer is separate.

Run these commands in the checkout's `assessment-async` directory on the 3090.
The build uses the scoring code and prompt from the same checkout.
For a fresh installation, copy `settings.example` to `.env` and fill in the
private settings. A checkout using `SEREIN_RUNTIME_DIR` reads the existing
`assessment-async/.env` there instead.

    bash build.sh    # rebuild after assessment source changes only
    bash run.sh up -d
    bash run.sh logs --tail 50
    bash run.sh down

Build uses the host Rust toolchain, the local Python image and wheels cached in ~/arshia/assessment-build. Keep ~/.config/serein/minio.env and assessment-async/.env private. Access from Windows via ssh -L 8777:127.0.0.1:8777 -L 9090:127.0.0.1:9090 talie@192.168.10.10.

## Flow

    POST /assess with inspection path
    | validate path, reserve slot and inspection ID
    | read image and masks from MinIO, prepare overlay
    |-- asynchronous identity / merges / missing parts request
    |-- asynchronous count / area / dislocation scoring request
    | join responses for this inspection only
    | validate IDs, reconcile decisions, flag changed targets for review
    | atomic report in ~/.local/share/serein-async
    | return JSON

No automatic retries. Eight active inspections maximum. A duplicate in the same mode returns 409 and excess load returns 429. Provider timeout 75 seconds, request timeout 100 seconds. The caller should keep the connection open. No durable job queue or automatic recovery for interrupted work. No targets means zero calls. Automatic-only inspections use just the identity call when assessment is requested. Python subprocesses reuse mask preparation and decision rules. Tokio and reqwest handle both HTTP calls asynchronously. Results retain provider receipts. Live validated missing component names are saved in the existing damage JSON as missing_parts. Original masks remain intact. Simulations do not write to MinIO.

## Safe test

    curl -sS http://127.0.0.1:8777/health
    curl -sS -H 'Content-Type: application/json' -d '{"inspection":"2026/12/29/0603e63de4994ccab6609c1a165437f4"}' http://127.0.0.1:8777/assess
    /conda/custom/env/sam/bin/python -B test_async.py

Default mode uses real MinIO and simulated HTTP responses with a 1.8 second delay. Ignore simulated recommendations. To authorize two paid OpenAI Luna Low requests include "live":true in the JSON. This sends the original and marked photo to OpenAI twice. No automatic retry. Keep the API restricted to trusted local users.

## Monitoring

GET /metrics. Query Prometheus for health and totals since service start.

    up{job="serein-assessment"}
    assessment_in_flight
    assessment_provider_in_flight
    sum by (mode, result) (assessment_requests_total)
    sum by (mode) (assessment_requests_total{result=~"archive|provider|validation|storage|timeout"})
    assessment_provider_errors_total
    assessment_fallback_total

Test and live counters are separate. Results include valid JSON submissions handled by the endpoint. Malformed HTTP bodies rejected before the handler are excluded.

## Runtime configuration for serein-assessment-async:1.0.0

Create .env from settings.example with permissions 600. The file is mounted read-only at startup.
Set OPENAI_API_KEY for live requests. A blank key selects local fallback in live mode.
FULL_AREA_PERCENT defaults to 20 and accepts values above zero through 100 with up to two decimals.
REPLACE_THRESHOLD defaults to 45 and accepts whole numbers from 0 through 100.
Scored parts above the threshold get replace. Equality means repair. Automatic replacements stay automatic.
After editing, run bash run.sh up -d --force-recreate. No rebuild required.
The separate Python dashboard has its own configuration.

## Manual missing-component editor
Open /missing?inspection=YYYY/MM/DD/inspection_id directly on the container. No provider key or separate UI process is needed for editing.
GET /missing-components?inspection=YYYY/MM/DD/inspection_id returns allowed_missing and findings with finding_id and missing_parts. Add &preview=true for a JPEG preview, original frame dimensions and the opening spans.
PUT /missing-components accepts JSON with inspection, finding_id, names (one or more allowed labels) and expected_names (the last saved array, initially []). A stale update returns 409. Only missing_parts in the finding JSON changes. This action neither creates part masks nor runs inference.

## Camera context and visibility

POST /assess accepts an optional view hint such as "front-right" alongside inspection. Valid values are front, rear, left, right, all four front/rear and left/right combinations joined by a hyphen, other and unknown. The standalone container can operate with MinIO alone. When no hint is available the VLM uses the photo. Never pass labels as commands.

The identity request reviews the green P outlines and vehicle-relative side. The concurrent scoring request estimates how much of each physical part is visible. Its visibility estimate governs the area threshold in recommendations. A partial close-up need not earn 60 area points. For a visual correction compare detected_label with label on the same ID. The original evidence is preserved. Test mode uses simulated answers.
