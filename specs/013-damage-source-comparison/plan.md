# Plan
- Checkpoint the live develop work before implementing.
- Reuse the archive's confidence-filtered observations, fused part masks, connected-component matcher, IoU agreement, and display grouping.
- Keep two disjoint pixel layers for shared masks and Swin-L-only masks. Use the same mask coordinate frame as the stored upright photo. Highlight both masks even when their labels disagree.
- Add an owner-scoped PNG route and a Model comparison button in the current dashboard. Keep the existing Damage and Overlap views.
- Add focused regression tests and verify the rendered image and live navigation on 026082.jpg.
- Project accepted evidence into source-specific masks in the local report. Version new uploads and project previous inspections on read. Verify actual pixels for 026082.
