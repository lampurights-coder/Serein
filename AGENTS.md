## Serein photo assignment tests

After every Serein code or configuration change, run the following from the
updated Serein checkout on the 3090 (`/home/talie/arshia/Serein`).

```sh
/conda/custom/env/sam/bin/python -B -m pytest -v -p no:cacheprovider tests/review/test_photo_matching.py
```

Before deploying or reporting completion, verify that both `new_inspection`
and `reopened_inspection` pass for `004197.jpg`, `040493.jpg` and `016540.jpg`.
A skipped, missing or failed case blocks release. Fix the regression and rerun the tests.
Keep the real masks and expected assignments intact unless the user explicitly
changes the expected behavior. Report the test result.

## Dent exclusions

Never report a dent on a headlight (including left and right) or a windshield (front or rear). These assignments are false positives, regardless of confidence or model agreement. Suppress only the incompatible link in fresh and reopened reports. Preserve other valid links for the same dent and keep the raw evidence. Do not relabel or move the dent. This rule does not apply to other parts or damage types. See specs/009-dent-part-exclusions/spec.md and tests/review/test_foundation.py.
