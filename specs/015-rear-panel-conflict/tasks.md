# Implementation tasks
- [X] T001 Record real evidence, inspect overlaps and capture a pre-change baseline.
- [X] T002 Add fresh and saved photo coverage and counterexamples. Verify failure before the fix.
- [X] T003 Resolve contradictory parts before matching and support historical reads.
- [X] T004 Verify photo regressions, saved reports and visible layers. Verify the running service.

## Validation on the RTX 3090
The new 059326 regression failed on both paths before the correction. In version 41, the two dent masks and upper scratch select the trunk lid, while the lower scratch selects the independent bumper. The dashboard groups the two dent observations. A visual review found the correct owners and some residual glass and plate pixels in the original trunk mask. Raw part segmentation is unchanged.

- All 57 photo tests and 79 additional matching, rendering, archive and adjacency tests passed.
- Fresh and reopened cases passed for 004197, 040493, 016540, 005165, 014524 and 059326.
- Read-only replay of 276 inspections from 154 distinct inputs changed only the requested record. This checks stability, not general detection accuracy.
- Live upload and saved replay agreed. The new inspection was archived without rewriting existing objects.
