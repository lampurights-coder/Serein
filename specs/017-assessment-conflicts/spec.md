# Resolve conflicting panel names before assessment

A reviewer needs one result for a physical panel even when the detectors assign contradictory names to the same region. Within the existing single assessment call, let the VLM keep either detected panel or decline a merge. Never invent a label or side. Keep raw evidence, physical neighbors, missing-part handling and automatic replacement rules intact.

Accept when 031423.jpg can merge P9 into P6, keep F12, count F6/F7 and F8/F9 once each, remove the duplicate score and reopen the same result from MinIO. Invalid IDs, partial overlap, different sides, stale previews and invalid scores must not trigger writes. A sync retry must not call the provider.
