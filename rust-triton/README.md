# Serein inference candidate for the RTX 3090

This is a two-container test installation on the 3090. It leaves the current API on port 8765 and both assessment applications in place. It needs the Serein checkout, existing engine files, installed libraries and environment files on that host. The images are tagged 1.0.0.

## Start and stop

Run these commands on the 3090 as talie. The Compose project is serein-triton.

```bash
cd /home/talie/arshia/Serein/rust-triton
bash run.sh up
bash run.sh ps
bash run.sh metrics
```

For logs use `bash run.sh logs`. To stop only this pair use `bash run.sh down`. Stopping preserves the separate SQLite data at ~/.local/share/serein-triton. The original server uses its own SQLite history. New uploads through the test dashboard use the configured MinIO service and bucket. Existing inspections remain available on the original dashboard. The candidate does not import the old SQLite database.

From Windows run this in PowerShell if the tunnel is closed. Leave it open while testing.

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18765:127.0.0.1:18765 talie@192.168.10.10
```

Open [Compare](http://127.0.0.1:18765/serein/compare), [API](http://127.0.0.1:18765/docs), [health](http://127.0.0.1:18765/health) or [metrics](http://127.0.0.1:18765/metrics). The API and Triton both listen on loopback by default. The Prometheus job for port 8765 is unchanged, so /monitoring continues to show that job. The candidate exposes its own /metrics on 18765. Raw Triton metrics are on port 18082 on the host.

## Execution path

```mermaid
flowchart LR
  U[Dashboard or client] --> R[Rust Axum API on 18765]
  R --> Q[Bounded FIFO queue for inspections]
  Q --> A[Embedded inspection adapter]
  A --> P[Rust input checks and resampling]
  P --> G[Rust gRPC client]
  G --> T[Triton 26.11 on 18081]
  T --> V[Vehicle check then orientation]
  T --> S[Parts SAM and YOLO]
  T --> D[Damage SAM and Swin-L]
  S --> F[Rust part fusion]
  F --> M[Ownership and inspection policy]
  D --> M
  M --> A
  A --> B[Separate SQLite and configured MinIO]
```

- serein-api runs the Rust HTTP listener, bounded body reader, gRPC transport, orientation and vehicle resampling, mask run coding, SAM selection, SAM and YOLO fusion, direct mask ownership and seam distance calculation. Once the part predictions arrive, Rust starts the damage RPC while CPU part processing runs. Each task has its own response ID, settings and buffers.
- The app still embeds Python via PyO3. The original ASGI routes, rendering, policy orchestration, storage, image decoding and some mask operations still use Python. The Rust binary does not forward to port 8765. This is a partial migration. Replacing the reference application remains open.
- serein-triton is built from nvcr.io/nvidia/tritonserver:26.11-py3. The stock TensorRT runtime failed to deserialize all 15 installed plans on this host. The Triton Python backend loads the existing compatible TensorRT 10.2 bindings and engine files read-only. It runs a single instance to protect fixed buffers. API and GPU communicate with the Triton ModelInfer gRPC method. No new engine files or model weights are built or copied.
- The custom CUDA code in resize.cu runs in the GPU container. The YOLO kernel fuses RGB resizing, letterboxing, normalization and layout conversion. Swin-L uses antialiased filter coefficients, a horizontal pass and a vertical pass with normalization and padding. The build targets sm_86 and disables fused multiply-add to preserve the reference rounding. The SAM paths retain the installed engine bindings.
- The default enables extra CUDA graphs for YOLO and five Swin-L canvas shapes. Run `SEREIN_CUDA_RESIZE=0 bash run.sh up` to use the old preprocessors or `SEREIN_EXTRA_GRAPHS=0 bash run.sh up` to disable the extra captures. A plain `bash run.sh up` restores both defaults. Each change may reload the candidate GPU container. Successful CUDA preprocessing increases serein_cuda_resize_frames for yolo and swin. Warm-up is excluded.
- A failed GPU RPC fails closed. The service polls the GPU before accepting uploads. The client uses 4 s metadata and 30 s prediction deadlines.

## Concurrent inspections

`POST /car-part`, `/car-damage`, `/merge-car-damage-part` and `/v3/inspections` share a Rust queue. Submit one request per photo and wait for its usual response. There is no background job ID or automatic retry. Health, metrics, upload validation and reads of saved inspections bypass the queue.

The API reserves one of eight slots before buffering a photo. Uploads can arrive concurrently. Completed uploads take turns in FIFO order using a Tokio semaphore. Only one inspection enters the embedded adapter at a time, including matching, saving and any archive wait. This keeps the existing GPU and storage guards intact. Each request retains its own input, session and response. Disconnecting while queued releases the slot. Work already started keeps its turn until the adapter returns. Restarting the process clears the in-memory queue.

| Limit | Response |
| --- | --- |
| Eight requests already uploading, waiting or running | HTTP 429 with `Retry-After: 1` |
| More than 30 seconds waiting after upload | HTTP 503 with `Retry-After: 1` |

The response header `X-Serein-Queue-Ms` measures the wait after upload. The API's `/metrics` exposes `serein_inference_admitted`, `serein_inference_active` and `serein_inference_queue_waiting`, plus capacity, starts, accumulated wait time, rejections and timeouts. The limit applies per API process. Keep one API instance for this GPU.

## Checks on this host

Use the local Rust toolchain and saved crates. The build runs offline and checks that both Docker base images are installed. Env files in ~/.config/serein stay outside the build context. The host paths in compose.yaml point to this deployment.

```bash
cd /home/talie/arshia/Serein
/conda/custom/env/sam/bin/python -B -m pytest -v -p no:cacheprovider tests/review/test_photo_matching.py
cd rust-triton
bash run.sh build
```

The build runs Rust tests, deterministic comparisons with the original rules and 161 review checks with native functions installed. Check that both fresh and reopened assignments pass for 004197, 040493 and 016540. Run the next commands individually with the two candidate services stopped to leave GPU headroom. Each benchmark starts an isolated temporary GPU container.

```bash
bash run.sh kernels "$HOME/arshia/triton-build/photos"
bash run.sh graphs "$HOME/arshia/triton-build/photos"
```

checks/bench.py compares fresh HTTP requests on separate empty test databases with MinIO off. checks/compare.py checks the JSON output, findings and source mask digests. checks/smoke.py uses a disposable bucket, a fresh database, a test owner key and optionally Chromium. It requires four distinct first-attempt responses for each inspection route and checks that each result matches the uploaded filename. It briefly stops the candidate API. Run it only on the test deployment.

## Results on 2026-12-29

On 12 real photos and 90 generated arrays, all YOLO and Swin-L input tensors matched the original preprocessors exactly. For 60 paired measurements on the photos including both RGB transfers, median preprocessing was 7.21 ms on the original path and 1.36 ms using the CUDA kernels. The following per-model check used 72 timed runs for each mode after warm-up, rotating the order. Scores and masks matched in every comparison.

| Median in ms | Original | Extra graphs | Extra graphs and custom kernels |
| --- | ---: | ---: | ---: |
| YOLO26x | 7.74 | 7.30 | 6.49 |
| Swin-L | 54.74 | 52.77 | 47.61 |

The HTTP test used serial localhost uploads, two warm-ups, 12 unique photos and fresh local history. Timing includes gRPC and response preparation. MinIO upload and a remote client's network time are excluded. These are whole-system comparisons. They include CPU changes and overlap between stages.

| Median in ms | Reference | Candidate |
| --- | ---: | ---: |
| Car parts | 317.0 | 307.4 |
| Car damage | 539.6 | 511.0 |
| Compare inspection | 1112.9 | 871.4 |

All 470 evidence masks, 216 findings and the compared report fields matched. Each saved report reopened with the same local findings. Peak sampled GPU process memory was 8.50 GiB on the reference and 8.52 GiB on the candidate. Running both services uses additional GPU memory. The timings are a small sample and do not establish speed on other hardware or at high concurrency.
