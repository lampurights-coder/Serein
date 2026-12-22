# Serein matching and LAN update

This record covers the changes after the MLflow weights documentation checkpoint
(`32248ff`). The changes run in Serein's existing resident inference and
comparison pipeline on the RTX 3090. They preserve the original model
observations as evidence and improve how the application assigns, labels, and
displays findings.

## Commit history

| Commit | Change |
| --- | --- |
| `2ac3046` | Permit local-only vehicle inspections from the configured LAN networks. |
| `781b81f` | Add isolated LAN guest sessions to the comparison view. |
| `36fc37a` | Suppress dot-sized defects in new and saved comparison reports. |
| `7cde013` | Resolve overlapping outlines of the same bumper and repair compatible saved matches. |
| `9e560bd` | Select the higher-scoring SAM part when two same-label masks overlap, before YOLO fusion. |
| `895146f` | Exclude corroborated front-fender pixels from the front-bumper preview. |
| `320e8d8` | Introduce nearby-part assignment for unassigned scratches at a three-part front seam. |
| `5d10754` | Use rear part evidence to resolve hood versus trunk-lid conflicts for dents. |
| `aaa415a` | Add the vehicle part adjacency graph and use it to resolve conflicting part observations. |
| `a9b5077` | Normalize and merge the overlapping broken-lamp labels on the same taillight. |
| `e758bbd` | Generalize the front-seam rule into the 90% scratch/dislocation rule and group its part links in the UI. |

## LAN inspection access

- The trusted workstation and host keep the existing owner controls. Other
  clients on the configured LAN networks can request local inference and read
  supported comparison views for inspections belonging to their own guest session.
- Guest sessions use signed, expiring cookies and same-origin CSRF checks.
  Inspection ownership is resolved from the session before reading or writing
  its records. Guest uploads use local review mode.
- The legacy LAN landing page opens the resident fusion workflow. Paid review,
  owner inspection history, checkpoint inference, and administrative routes
  continue to require their existing owner or trusted access.
- The changes apply to the configured private LAN. Review the deployment's
  configured allowlist when moving Serein to another network.

## Mask filtering, ownership, and display

### Tiny fragments

The comparison report drops a connected damage component when its mask's
bounding box fits within the pixel limit on both axes. The limit is 10 px at
1024 x 768 and scales with the square root of image area, rounded up. The
check uses the full defect mask so a small intersection with a part cannot
erase a longer defect. Suppression applies across damage labels and records
the reason in the disposition data. Saved reports apply the same projection
while retaining raw observations and surviving finding IDs.

In `051723.jpg`, the filter removed eight small scratch fragments. The
2-pixel mark beside the headlight and the 4- to 11-pixel fragments on the
bumper disappeared. The 636-pixel bumper scratch remained. A real defect
whose entire mask fits inside this limit is also suppressed.

### Bumper masks

- When both contenders identify the same bumper, ownership can resolve to
  that bumper even if the complete masks fail the general duplicate overlap
  check. The matching fallback chooses the largest defect coverage, then
  part confidence, and requires at least 50% coverage. Cross-class conflicts
  still use the existing ambiguity logic.
- Before YOLO fusion, SAM's same-label masks undergo confidence-ordered
  suppression at 50% mask intersection over union (IoU). The 94.2% SAM
  bumper in `051723.jpg` won over the 48.0% prediction. Separate instances
  survive when their outlines do not meet that duplicate threshold.
- When SAM and YOLO agree on the front-fender outline, the comparison Part
  preview can remove fender pixels contained in the bumper outline. The
  same displayed boundary applies to image clicks and the part-specific
  damage view. The display correction leaves the source masks intact.
- The highlighted bumper paint damage in `051723.jpg` had 100% overlap with
  the assigned bumper. The inspector also verified that clicking its
  corroborated fender no longer selects the bumper finding.

### Trunk-lid dents

A dent covered by both a hood and a trunk-lid mask can resolve to the trunk
lid when both contenders cover at least 85% of the dent and their full
masks overlap at least 70% IoU. The rule also requires nearby corroborated
rear bumper and tail light detections and checks for competing front
landmarks. True conflicts without that evidence remain available for review.

In `037037.jpg`, the two previously unassigned dents resolve to the trunk
lid, both at 100% overlap. The fix was verified through the saved-report
projection and a fresh inspection. The separate rear-bumper dent stayed
assigned to the bumper.

## Vehicle adjacency and lamp damage

The graph defines physical neighbor relationships across all 21 SAM part
classes. Automatic correction currently covers overlapping front/rear lamp
labels and supported rear corners. It uses geometry and model agreement
along with the neighboring parts.

- A coincident lamp label is removed when SAM and YOLO corroborate the other
  lamp label and the corresponding bumper is close by.
- The rear quarter panel can be separated from a bumper swallowed by a
  fused quarter-panel outline when a separate SAM quarter mask agrees with
  the remainder. The supported bumper mask remains available independently.
- In a supported rear corner, nearly identical rear-door and quarter-panel
  predictions can resolve to the trunk lid when the panel is inboard of
  the tail light and borders the tail light, bumper, and a separate quarter
  panel.
- When an assigned tail light has matching damage under the `broken headlight`
  and `broken lamp` model labels, report `broken taillight`. Matching still
  uses the physical part ID and damage-mask IoU, so spatially separate marks
  remain separate. Original model labels remain in the evidence.

On `046506.jpg`, the corrected masks show four parts consisting of the
trunk lid, right tail light, right rear quarter panel, and rear bumper.
Swin-L and SAM CarDD had 85.9% damage-mask IoU on that tail light. The new
inspection reports one broken-taillight finding with evidence from both
models.

## Scratch and dislocation assignment

For a detected scratch, divide its intersection with a part by the whole
connected damage mask area. A part covering at least 90% supports keeping
the Scratch label. The usual ownership checks still apply when several
part labels qualify.

Below 90%, report Dislocation and search outwards from the mark for parts.
The search radius is 24 px at 1024 x 768 and scales with image area. A
candidate needs at least 1% of the mark in its search neighborhood.
Coincident same-label masks may collapse to one part. The inference step
retains the original scratch observation and puts the derived dislocation
at medium confidence. A dislocation with no nearby part is unassigned.

- All links from one connected dislocation share one defect ID.
- The default Findings view renders one row with every linked part.
  The part dropdown and individual-links view allow separate inspection.
- The group Damage view shows the original connected mark. The Part view
  combines its linked outlines. Overlap shows only the true intersections,
  which may be zero for an individual part. Clicking the mark in the gap
  can select its group.
- Per-part damage views highlight the portion of the dislocation within
  reach of that panel. Proximity expresses the relationship to the seam.
  It is not a measurement of the actual displacement of each panel.

| Photo | Live verification |
| --- | --- |
| `046506.jpg` | The long mark has a maximum direct part overlap of 1.75%. It is one dislocation linked to the trunk lid, right rear quarter panel, rear bumper, and right tail light. The short bumper mark is still one scratch with 100% direct overlap. |
| `026127.jpg` | The front seam is one dislocation linked to the headlight, front bumper, and front fender. |
| `037037.jpg` | Both unassigned dents resolve to the trunk lid with 100% direct overlap. |
| `051723.jpg` | The tiny dots were suppressed, the bumper paint damage was assigned, and the fender no longer appears in the bumper preview. |

## Compatibility and verification

- The final matching version is 7. The comparison cache key includes the
  matching and parts-rule versions, so submitting a photo under the new
  rules produces an updated report. New classification and model-fusion
  decisions apply on a fresh inspection. Read-time compatibility fixes
  repair supported historical dot, bumper, and trunk cases.
- The verification suite passed 115 tests. The comparison JavaScript
  passed syntax checking. Browser checks confirmed the grouped dislocation
  row, separate part selection, the original scratch, and the Damage,
  Part, and Overlap views on `046506.jpg`.
- These commits publish code, configuration, documentation, and tests.
  The model weights, TensorRT plans, training images, inspection database,
  credentials, and generated customer-photo overlays stay out of Git.
  The cited live checks used local inference.
