# Tasks

- [X] T001 Capture 026501 mask evidence and reproduce the false positive in tests/review/test_photo_matching.py.
- [X] T002 Apply the existing open-bay check to grille links, standalone crops and recovery in src/serein/matching/missing.py.
- [X] T003 Verify new and reopened photo cases, including independent vacancies, then verify the live report.

All three 026501 tests failed on the original code and passed after the fix. The photo suite passed 49 tests, with 210 passing in the broader run. Both live reports retained the front fender dent and the isolated small vacancy. Matching version 39 prevents reuse of the previous standalone report on a new upload.
