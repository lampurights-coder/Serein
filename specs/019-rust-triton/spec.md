# Serein Rust and Triton migration

The operator needs the existing inspection API and dashboard with GPU work isolated in NVIDIA Triton 26.11. A client can upload the same image with the same settings, see the same masks and links, and retrieve its original report. The assessment application is out of scope.

1. The application and inference images use version 1.0.0 until the owner changes it. Use two Compose services. Reuse existing MinIO and Prometheus. Keep the current server available while testing.
2. The application target is native Rust. Send inference over gRPC. Only Triton may load engines. Reuse the original files read-only. A runtime incompatibility must be visible and cannot trigger a conversion or silent fallback.
3. Preserve input limits, EXIF handling, MobileCLIP before rotation, viewpoint routing, model confidences, source masks, SAM and YOLO fusion, assignment, exclusions, missing-part subtraction, archive and reopening behavior. Do not retrain, call a VLM or change assessment.
4. Verify real images, invalid uploads, requests in parallel, overload, timeout, readiness, failure and recovery. Track time and GPU memory. Never claim a speedup on performance estimates.
5. Migration is incomplete while Python application logic is needed. No production switch until compatibility, the mandatory assignment tests and the native application requirement pass.
