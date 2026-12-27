# Async inspection audit and verification

## Changes on develop
- api/routes.py offloads validation, hashing, cache lookup, reservations, transactional saves, status checks and dashboard reconstruction. Upload reads the report once. Merge reuses the saved record directly.
- storage/repository.py avoids retrieving two unused image blobs for matching.
- integration.py overlaps independent snapshot and baseline work after releasing the GPU. inspections.py offloads free-space checks and api/inspections.py offloads NVML reads.
- storage/archive.py wakes after commit and retains timed retry. Three worker threads encode and upload independent JSON objects per stage. Parts finish before damage and the image is last. Exceptions reach the existing retry path.
- Already off the loop are image decoding for test-image, synchronous FastAPI endpoints, standalone assembly, history persistence and background publishing. Keep resident GPU work serial because it shares execution state. Keep admission limits, validation before inference, transaction boundaries, 250 ms status polling and timeout unchanged. Remaining costs include rendering, mask compression, GPU work and MinIO latency. More simultaneous uploads still can receive HTTP 429.

## RTX 3090 measurements
In-process ASGI with actual models, temporary SQLite and simulated 2 ms per object write. Four photos 013996, 045570, 047807 and 074032, rotations auto and zero. Eight fresh merges and twelve repeats per version. Median fresh 1853.1 to 1070.9 ms, p95 2266 to 1218.1 ms. Cached median 41.5 to 3.6 ms. Reported fresh inference median 423.7 to 424.6 ms. All 20 normalized snapshot and inspection report hashes matched. The 5 ms heartbeat was diagnostic only as benchmark-side report hashing can affect it.

Live HTTP, six cache hits on 074032 per version, median 41.1 to 7.0 ms. One 429 during burst testing. Final fresh 045570 after restart finished with real MinIO in 4.276 s, concurrent health 5.6 ms. No paired fresh production speed claim. All 39 photo tests passed including new and reopened 004197, 040493 and 016540. All 159 review tests passed including the new request-thread test.
