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
