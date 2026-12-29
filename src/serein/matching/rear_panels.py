"""Separate a plate-bearing hatch from a conflicting, oversized rear bumper."""

import numpy as np

from .assignment import assign
from .evidence import pack, unpack
from .parts import part_family
from .findings import part_confidence


def resolve_rear_panels(parts, evidence):
    """Return the original list unless independent masks identify a unique conflict."""
    names = {p["name"] for p in parts}
    if not {"rear_bumper", "trunk_lid", "license_plate"} <= names:
        return parts
    raw = [e for e in evidence if e["source_role"].startswith("parts_")]
    bumpers = [e for e in raw if part_family(e["native_class"])[0] == "rear_bumper"]
    sam = [e for e in bumpers if e["source_role"] == "parts_sam"]
    yolo = [e for e in bumpers if e["source_role"] == "parts_yolo"]
    if len(sam) < 2 or len(yolo) != 1:
        return parts

    # Require agreement on the actual outline. A YOLO bumper nested inside
    # a much larger SAM region is not corroboration of the larger boundary.
    ref = unpack(yolo[0]["binary_mask"])
    supported = []
    for e in sam:
        mask = unpack(e["binary_mask"])
        if np.count_nonzero(mask & ref) >= .70 * np.count_nonzero(mask | ref):
            supported.append(e)
    if len(supported) != 1:
        return parts
    winner = supported[0]
    narrow = unpack(winner["binary_mask"])
    retained = [p for p in parts if p["name"] == "rear_bumper"]
    if not any(winner["id"] in p["evidence_ids"] for p in retained):
        return parts

    def covers(mask, target, fraction):
        return np.count_nonzero(mask & target) >= fraction * np.count_nonzero(target)

    def sam_score(panel):
        return max((e["full_score"] for e in raw if e["source_role"] == "parts_sam"
                    and part_family(e["native_class"])[0] == panel["name"]
                    and e["binary_mask"] == panel["mask"]), default=0)

    plates = [unpack(p["mask"]) for p in parts if p["name"] == "license_plate" and sam_score(p)]
    if len(plates) != 1 or covers(narrow, plates[0], .10):
        return parts
    plate = plates[0]
    lids = [p for p in parts if p["name"] == "trunk_lid"
            and covers(unpack(p["mask"]), plate, .90)]
    if len(lids) != 1 or not sam_score(lids[0]):
        return parts
    lid = unpack(lids[0]["mask"])
    if covers(lid, narrow, .10):
        return parts

    # Historical snapshots may already have folded the small mask into
    # the large one. Retain the saved bumper ID and recover its exact pixels.
    broad = []
    for p in retained:
        if not 0 < sam_score(p) < winner["full_score"]:
            continue
        m = unpack(p["mask"])
        if covers(m, narrow, .90) and covers(m, lid, .60) and covers(m, plate, .90):
            broad.append(p)
    if len(broad) != 1:
        return parts
    bumper = dict(broad[0], mask=winner["binary_mask"], score=winner["full_score"],
                  evidence_ids=[winner["id"], yolo[0]["id"]], corroborated=True,
                  label_corroborated=True, contested_names=[])
    resolved = []
    for p in parts:
        if p is broad[0]:
            resolved.append(bumper)
            continue
        if p["name"] == "rear_bumper" and p["mask"] == winner["binary_mask"]:
            continue
        # A true quarter panel cannot also contain the hatch's plate.
        # Protect a separate outline or a second model's quarter-panel vote.
        if p["name"] == "rear_quarter_panel" and 0 < sam_score(p) < sam_score(lids[0]):
            q = unpack(p["mask"])
            if (covers(lid, q, .95) and covers(q, plate, .90)
                    and not any(e["source_role"] == "parts_yolo" and e["id"] in p["evidence_ids"]
                                and part_family(e["native_class"])[0] == p["name"] for e in raw)):
                continue
        resolved.append(p)
    return resolved


def repair_saved_rear_panels(snapshot):
    """Replay affected owners on a read-only copy. Preserve detection IDs and masks."""
    local, masks = snapshot["local"], snapshot.get("part_masks", {})
    if not masks or any(p["id"] not in masks for p in local["parts"]):
        return set()
    parts = [dict(p, mask=masks[p["id"]]) for p in local["parts"]]
    resolved = resolve_rear_panels(parts, snapshot["evidence"])
    if resolved is parts:
        return set()
    updated = {p["id"]: p["mask"] for p in resolved}
    affected = {pid for pid in masks if masks[pid] != updated.get(pid)}
    if any(affected.intersection(j["part_ids"]) for j in local.get("joints", [])):
        return set()
    panels = [(p, unpack(p["mask"])) for p in resolved]
    changes = {}
    for f in local["findings"]:
        pid = f["assignment"]["part_id"]
        if pid not in affected and pid is not None:
            continue
        if f["damage_type"] not in {"dent", "scratch", "paint damage", "crack"}:
            if pid in affected:
                return set()
            continue
        mark = unpack(snapshot["layers"][f["id"]]["damage"])
        if pid is None and not any(np.any(mark & unpack(masks[k])) for k in affected):
            continue
        owners = assign(mark, panels, damage_type=f["damage_type"])
        owner, hit, share, state, _ = owners[0]
        if (len(owners) != 1 or owner is None or state != "direct"
                or owner["name"] not in {"rear_bumper", "trunk_lid"}):
            if pid in affected:
                return set()
            continue
        changes[f["id"]] = (owner, hit, share, part_confidence(owner, share, state, owners))
    if not changes:
        return set()

    snapshot["part_masks"] = updated
    local["parts"] = [{k: p[k] for k in ("id", "name", "side", "evidence_ids")} for p in resolved]
    for pid in affected:
        snapshot.get("contested_parts", {}).pop(pid, None)
    # Remove only obsolete panel links. The raw observations stay replayable.
    for row in snapshot.get("disposition", []):
        if not affected.intersection(row["links"]):
            continue
        row["links"] = [p["id"] for p in resolved if row["evidence_id"] in p["evidence_ids"]]
        if not row["links"]:
            row.update(state="suppressed", reason="Contradicted by separate hatch and bumper outlines")
    for f in local["findings"]:
        if f["id"] not in changes:
            continue
        owner, hit, share, confidence = changes[f["id"]]
        f["assignment"].update(part_id=owner["id"], name=owner["name"], side=owner["side"],
                               confidence=confidence, share=share, source="local")
        f.update(ownership_state="direct", reason="Separate bumper confirmed by SAM and YOLO")
        snapshot["layers"][f["id"]].update(part=owner["mask"], intersection=pack(hit))
    local["unassigned"] = [fid for fid in local["unassigned"] if fid not in changes]
    return set(changes)
