# Serein review tests

Run at `/home/talie/arshia/Serein` using the existing
`/conda/custom/env/sam/bin/python` (Python 3.12.2, SQLite 3.41.2,
FastAPI 0.115.9 and pytest 8.4.2). Use
`python -B -m pytest -q tests/review -p no:cacheprovider` under that environment.

The live entry point is `src/main.py`. Inference runs through
`src/serein/inference/worker.py` and `src/serein/inference/resident_fast.py`. Legacy history uses `src/serein/storage/history.py`.
The Spec Kit files live in the Windows project under `specs/006-review-vehicle-damage`.

## Real-image matching regression

Run `python -B -m pytest -q tests/review/test_photo_matching.py` after changing
part matching, the scratch or dislocation rules, or how saved inspections are
reopened. The normal test suite also runs it.

The fixture records the real masks and the saved report for `040493.jpg`, with
the original photo represented by its SHA-256 digest. The test runs the
post-inference matching used for a new inspection and the repair used when
reopening the old report. Both must assign the two scratches and two paint
damage findings to the left rear quarter panel, keep the broken taillight on
the left tail light, and preserve each damage mask and its intersection with
the assigned part. A failure names the photo, the inspection path, and the
finding that changed. Check the matching rule before updating these expected
results.

The second fixture, `004197.jpg`, covers the front fender and rear quarter
panel conflict. Both inspection paths must assign all four previously
unassigned dents to the left rear quarter panel, preserve existing assignments,
and reproduce the damage, part and intersection masks. Run the full photo
test file after every Serein code or configuration change as required by
`AGENTS.md`.

`016540.jpg` covers a YOLO quarter panel with a conflicting SAM fender label.
The rear door and wheel establish which panel owns the damage. Check both
fresh and reopened reports, verify the wide dent can cross a real door seam,
and leave the unresolved missing-part suggestion without an assigned part.
