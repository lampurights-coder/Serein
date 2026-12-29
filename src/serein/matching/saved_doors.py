"""Read compatibility for historical snapshots with competing panel masks."""

from serein.matching.assignment import COMPETING_MASKS, DOOR_FAMILIES, DOOR_LABEL_EVIDENCE, FENDER_FAMILIES, assign
from serein.matching.evidence import pack, unpack

from serein.matching.parts import compatible_side, fuse_links, part_family


def repair_saved_doors(snapshot):
    return repair_saved_panels(snapshot, DOOR_FAMILIES, DOOR_LABEL_EVIDENCE)


def repair_saved_panels(snapshot, families, expected_reason):
    """Resolve old unassigned findings from saved SAM and YOLO evidence."""
    local = snapshot["local"]
    reasons = {COMPETING_MASKS}
    if families == FENDER_FAMILIES:
        # Ambiguous SAM/Swin pairing can hide the part conflict in the saved reason.
        reasons.add("Multiple possible source matches")
    unresolved = [
        f
        for f in local["findings"]
        if f["assignment"]["part_id"] is None and f["reason"] in reasons
    ]
    panels = [part for part in local["parts"] if part["name"] in families]
    if not unresolved or {p["name"] for p in panels} != families:
        return set()

    evidence = [e for e in snapshot["evidence"] if e["source_role"].startswith("parts_")]
    by_id = {e["id"]: e for e in evidence}
    masks = snapshot.get("part_masks", {})
    fused = families == FENDER_FAMILIES and all(p["id"] in masks for p in local["parts"])
    reconstructed = []
    summaries = []
    for part in panels:
        candidates = []
        for eid in part["evidence_ids"]:
            observation = by_id.get(eid)
            if observation is None:
                continue
            name, side = part_family(observation["native_class"])
            if name == part["name"] and compatible_side(side, part["side"]):
                candidates.append(observation)
        if not candidates:
            continue
        # The saved fusion keeps SAM's mask for a SAM part. Use its
        # same-label observation when reconstructing the old outline.
        best = max(candidates, key=lambda row: (row["source_role"] == "parts_sam", row["full_score"]))
        label = part["name"]
        if part["side"] in {"left", "right"}:
            label = part["side"] + " " + label
        outline = unpack(best["binary_mask"])
        # Sided quarter panels use the union of linked SAM and YOLO masks.
        if part["name"] == "rear_quarter_panel" and part["side"] in {"left", "right"}:
            for observation in candidates:
                if observation["source_role"] == "parts_yolo":
                    outline |= unpack(observation["binary_mask"])
        if fused:
            outline = unpack(masks[part["id"]])
        reconstructed.append((best["source_role"], label, best["full_score"], outline))
        summaries.append(part)

    if len(reconstructed) < 2:
        return set()
    frame = snapshot["transform"]["working"]
    geometry = fuse_links(reconstructed, evidence, frame)
    panel_masks = [
        (part | {"id": summary["id"]}, raw[3])
        for part, summary, raw in zip(geometry, summaries, reconstructed)
    ]
    # Match fresh inspections against retained panels. A rejected raw
    # proposal can veto a valid owner only in legacy data without fused masks.
    others = ([masks[p["id"]] for p in local["parts"] if p["name"] not in families]
              if fused else [e["binary_mask"] for e in evidence
                             if part_family(e["native_class"])[0] not in families])
    repaired = set()
    for finding in unresolved:
        layers = snapshot["layers"][finding["id"]]
        damage = unpack(layers["damage"])
        if any((unpack(mask) & damage).sum() >= 0.15 * damage.sum() for mask in others):
            continue
        owners = assign(damage, panel_masks, threshold=0.15)
        if len(owners) != 1:
            continue
        part, portion, share, state, reason = owners[0]
        if reason != expected_reason:
            continue
        finding["assignment"].update(
            part_id=part["id"],
            name=part["name"],
            side=part["side"],
            source="local",
            confidence="high",
            share=share,
        )
        finding["ownership_state"] = state
        if finding["reason"] == COMPETING_MASKS:
            finding["reason"] = reason
        layers.update(part=part["mask"], intersection=pack(portion, frame=frame))
        snapshot.get("contested_parts", {}).pop(part["id"], None)
        repaired.add(finding["id"])
    if repaired:
        local["unassigned"] = [fid for fid in local["unassigned"] if fid not in repaired]
    return repaired
