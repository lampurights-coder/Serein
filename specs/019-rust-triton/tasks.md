# Migration tasks

- [x] T001 Inventory all 15 engines and verify TensorRT compatibility on the 3090.
- [x] T002 Expose the resident engines via Triton 26.11 and verify GPU loading.
- [x] T003 Implement Rust gRPC transport, safe preprocessing and bounded request handling.
- [x] T004 Preserve the dashboard, assignment, MinIO and monitoring contracts.
- [ ] T005 Eliminate remaining Python application dependencies with parity tests.
- [x] T006 Package both services as 1.0.0 with reproducible commands and no copied weights.
- [x] T007 Run the required real photo regression suite on the updated checkout. All 62 tests passed, including new and reopened inspections for 004197.jpg, 040493.jpg and 016540.jpg.
- [x] T008 Verify the candidate with real images and compare latency, output and failures.
- [x] T009 Build and exercise the custom YOLO and Swin-L CUDA kernels, verify tensor equality against the existing preprocessors and expose execution counts.

The candidate is a separate test deployment. T005 covers the embedded application, remaining inference bindings, processing and archive code. Keep the original API in service while this is open.
