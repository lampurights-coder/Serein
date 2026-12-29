# Tasks
- [X] T001 Capture model predictions and characterize duplicate and nested parts.
- [X] T002 Test ambiguous, true nested and independently supported cases. Implement the resolver.
- [X] T003 Replay both methods on real images. Visually review changes and keep only supported decisions.
- [X] T004 Run required photo and adjacent tests and verify the live result if the change passes.

## Acceptance record

The resolver runs after specialized layout checks and before damage assignment. It compares every compatible pair and treats known parent and child features as legitimate overlaps. For conflicting labels it requires at least 90% containment and 75% mask IoU, matching SAM and YOLO support for the winner, a confidence lead of at least 0.10 and support from physical neighbors or a reliable view. Independent YOLO support for the rival blocks suppression. A weak union can be dropped if two stronger neighboring panels explain at least 85% of it. When a strong parent mask covers at least 97% of another adjacent panel, only trim the overlapping pixels if the view agrees, YOLO supports the remainder at 80% IoU or more and the other safeguards pass. Preserve both original model outputs.

On 286 crushed photos, 11 changed part layouts and 8 changed damage assignments. The number of unassigned rows excluding missing parts fell from 359 to 339. Unassigned scratch rows fell from 46 to 31. The 180 initial examples and 106 additional cases were replayed on identical model captures. The additional cases informed the final revision for 053356, so this is a development comparison. It does not estimate accuracy on unseen data.

All changed layouts were visually inspected. The close-up door in 003714 remains uncertain. On 033070, 16 fender scratch assignments were already present, a dent moved to the fender and two bumper scratches became seam detections. On 053356, the split recovered seven scratch and two paint assignments to the fender. Ambiguous cases such as 059933 still need review.

On the RTX 3090, 60 photo tests passed including new and reopened 004197, 040493 and 016540. Another 97 related tests passed. The live parts endpoint returned the expected part lists for 033070, 064281, 016991 and 053356. Median resolver cost was 6 ms per photo on replay. Historical inspections are unchanged.
