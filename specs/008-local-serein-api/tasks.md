# Tasks

- [x] Define and implement the seven documented endpoints.
- [x] Remove retired public endpoints and paid controls from the comparison UI.
- [x] Move Prometheus into Docker and verify its target.
- [x] Run regression tests and verify the supplied inspection, overlay endpoints and a fresh MinIO archive.

Verified seven Swagger paths, 404 for retired endpoints, valid and invalid image check, both JPEG outputs, and a fresh merge whose MinIO archive completed. The supplied inspection kept all 12 findings and seven unchanged image and tile responses. Docker Prometheus returned an up target. The full suite passed 134 tests, including the 12 required photo checks.
