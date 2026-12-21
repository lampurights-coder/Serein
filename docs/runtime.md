# Runtime and rollback

Run the installed user service with one uvicorn worker. Its working directory is
Serein/src and its entry point is main:app. That shim imports serein.app:app.
The separate pricing worker still serves loopback port 8767. The deployed Prometheus
unit can continue to use monitoring/prometheus.yml through the tracked relative link.
The templates in deploy/ are examples for this host. Keep private environment files
and the review owner key outside the checkout.

## Resources

The source deployment resolves SEREIN_ROOT to the checkout by default. It supplies
web/, config/, tools/deps/, models/manifest.json, utils/pixel2.so and data/serein.sqlite3.
Use absolute paths for overrides. Confirm the database points to the original file before
starting an existing deployment. SQLite can create an empty database at a wrong path.

SEREIN_PARTS_API points to the external parts-api export directory. The service uses
routing, layout_rules, small_engine, clip_filter and swin_runtime from this environment.
Its neighboring fusion-int8-scqtxkxi directory provides yolo_runtime. The optimized
directory two levels above parts-api provides the parts car_parts module. The damage
adapter resolves its own damage_engine/car_parts.py directly. SEREIN_FUSION identifies
the original fusion script. Its SHA-256 check remains enabled. Retain the host CUDA,
TensorRT, PyTorch, ONNX Runtime, local toolchain and export layout. A Python package
installation alone runs the offline workflow only.

The active native library is utils/pixel2.so next to libturbojpeg.so.0. Rust sources
and build commands live under native/. Keep the original data, models and tools links.
scripts/settle.py is a one-time artifact migration and must not be part of startup.

## Verification

Run python -B -m pytest -q from the checkout and PYTHONPATH=src python tests/native_parity.py
on the host. After a restart check /health, /metrics, /prices/health, /serein/compare and
history. Use POST /predict/fusion with damage_model=both and luna=false for a local
smoke test without writing inspection history. For an offline replay of comparison
snapshots run PYTHONPATH=src python scripts/replay.py data/serein.sqlite3. Compare the
digest using the same environment and unchanged records.

## Recovery

Check for active inspections and pending review attempts before restarting. Stop the
user service, preserve any uncommitted work, and switch to the pre-refactor revision
c27e398 with git switch --detach c27e398. Restart the same installed unit. Return with
git switch main while stopped. The refactor requires no database migration, model
relocation or changes to the installed systemd units. Keep the data links and native
libraries intact. Never run git clean -x in the GPU checkout.
