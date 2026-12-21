# Serein review tests

Run at `/home/talie/arshia/Serein` using the existing
`/conda/custom/env/sam/bin/python` (Python 3.12.2, SQLite 3.41.2,
FastAPI 0.115.9 and pytest 8.4.2). Use
`python -B -m pytest -q tests/review -p no:cacheprovider` under that environment.

The live entry point is `src/main.py`. Inference runs through
`src/serein/inference/worker.py` and `src/serein/inference/resident_fast.py`. Legacy history uses `src/serein/storage/history.py`.
The Spec Kit files live in the Windows project under `specs/006-review-vehicle-damage`.
