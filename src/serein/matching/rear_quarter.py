"""Resolve conflicting fender masks using the position of the rear door and wheel."""

import numpy as np
from scipy import ndimage

from serein.matching.assignment import COMPETING_MASKS
from serein.matching.edges import seam_radius
from serein.matching.evidence import pack, unpack
from serein.matching.parts import compatible_side, fuse_links, part_family
from serein.matching.policy import rules

REAR_QUARTER_REASON = "Panel borders the rear door and sits above the rear wheel"
CONTEXT_PARTS = {"front_wheel", "rear_wheel", "rear_door"}
PANEL_LABELS = {"front_fender", "rear_quarter_panel"}


def center(part):
    x, y, width, height = part["mask"]["box"]
    return x + width / 2, y + height / 2


def duplicate_fenders(parts):
    """Return SAM fender IDs that duplicate a YOLO rear quarter panel."""
    fenders = [
        p for p in parts if p["name"] == "front_fender"
        and p.get("source") == "SAM" and not p.get("label_corroborated")
    ]
    if not fenders:
        return {}
    quarters = [
        p for p in parts
        if p["name"] == "rear_quarter_panel" and p.get("source") == "YOLO"
    ]
    if not quarters:
        return {}
    candidates = fenders + quarters + [p for p in parts if p["name"] in CONTEXT_PARTS]
    masks = {p["id"]: unpack(p["mask"]) for p in candidates}
    matches = {}
    for quarter in quarters:
        outline = masks[quarter["id"]]
        area = quarter["mask"]["area"]
        duplicates = []
        for fender in fenders:
            if not compatible_side(quarter["side"], fender["side"]):
                continue
            fender_area = fender["mask"]["area"]
            intersection = np.count_nonzero(outline & masks[fender["id"]])
            union = area + fender_area - intersection
            if intersection >= 0.95 * fender_area and intersection >= 0.75 * union:
                duplicates.append(fender)
        if not duplicates:
            continue

        nearby = ndimage.distance_transform_edt(~outline) <= seam_radius(outline.size)
        contacts = [
            p for p in candidates
            if p["name"] in CONTEXT_PARTS and compatible_side(quarter["side"], p["side"])
            and np.count_nonzero(nearby & masks[p["id"]]) >= 0.02 * p["mask"]["area"]
        ]
        if any(p["name"] == "front_wheel" for p in contacts):
            continue
        qx, qy = center(quarter)
        for wheel in contacts:
            if wheel["name"] != "rear_wheel" or not wheel.get("corroborated"):
                continue
            wx, wy = center(wheel)
            if wy <= qy:
                continue
            for door in contacts:
                if door["name"] != "rear_door" or not door.get("label_corroborated"):
                    continue
                if not compatible_side(door["side"], wheel["side"]):
                    continue
                dx, _ = center(door)
                # In either camera direction the wheel and panel lie on the same
                # side of the door, with enough separation to establish order.
                if (qx - dx) * (wx - dx) > 0 and abs(wx - dx) >= wheel["mask"]["box"][2] / 4:
                    for fender in duplicates:
                        matches.setdefault(fender["id"], set()).add(quarter["id"])
    return {fid: next(iter(ids)) for fid, ids in matches.items() if len(ids) == 1}


def repair_saved_quarter_panel(snapshot):
    """Apply the same geometry check to historical masks without changing detection IDs."""
    local, layers = snapshot["local"], snapshot["layers"]
    panel_names = {p["name"] for p in local["parts"]}
    if not (PANEL_LABELS | {"rear_wheel", "rear_door"}) <= panel_names:
        return set(), set()
    evidence = [e for e in snapshot["evidence"] if e["source_role"].startswith("parts_")]
    by_id = {e["id"]: e for e in evidence}
    known = {
        f["assignment"]["part_id"]: layers[f["id"]]["part"]
        for f in local["findings"]
        if f["assignment"]["part_id"] and layers[f["id"]]["part"]
    }
    frame = snapshot["transform"]["working"]
    reconstructed, ids = [], []
    for part in local["parts"]:
        if part["name"] not in PANEL_LABELS | CONTEXT_PARTS:
            continue
        same_label = [
            by_id[eid] for eid in part["evidence_ids"] if eid in by_id
            and part_family(by_id[eid]["native_class"])[0] == part["name"]
            and compatible_side(part["side"], part_family(by_id[eid]["native_class"])[1])
        ]
        if not same_label:
            continue
        best = max(same_label, key=lambda e: (e["source_role"] == "parts_sam", e["full_score"]))
        source = "SAM" if best["source_role"] == "parts_sam" else "YOLO"
        label = part["name"]
        if part["side"] in {"left", "right"}:
            label = part["side"] + " " + label
        outline = unpack(known.get(part["id"]) or best["binary_mask"])
        reconstructed.append((source, label, best["full_score"], outline))
        ids.append(part["id"])
    parts = fuse_links(reconstructed, evidence, frame)
    for part, pid in zip(parts, ids):
        part["id"] = pid
    aliases = duplicate_fenders(parts)
    if not aliases:
        return set(), set()
    by_part = {p["id"]: p for p in parts}
    masks = {pid: row[3] for pid, row in zip(ids, reconstructed)}
    third_masks = [
        unpack(e["binary_mask"]) for e in evidence
        if part_family(e["native_class"])[0] not in PANEL_LABELS
    ]
    repaired = set()
    for finding in local["findings"]:
        assignment = finding["assignment"]
        if assignment["part_id"] or finding["damage_type"] == "missing part":
            continue
        if finding["reason"] not in (COMPETING_MASKS, "Multiple possible source matches"):
            continue
        layer = layers[finding["id"]]
        damage = unpack(layer["damage"])
        area = np.count_nonzero(damage)
        if any(np.count_nonzero(damage & mask) >= rules.minimum_part_share * area for mask in third_masks):
            continue
        eligible = {
            quarter for fender, quarter in aliases.items()
            if np.count_nonzero(damage & masks[quarter]) >= 0.85 * area
            and np.count_nonzero(damage & masks[fender]) >= rules.minimum_part_share * area
        }
        if len(eligible) != 1:
            continue
        pid = eligible.pop()
        part = by_part[pid]
        overlap = damage & masks[pid]
        assignment.update(
            part_id=pid, name=part["name"], side=part["side"],
            share=float(overlap.sum() / area), source="local", confidence="medium",
        )
        layer.update(part=part["mask"], intersection=pack(overlap, frame=frame))
        finding["ownership_state"] = "direct"
        if finding["reason"] == COMPETING_MASKS:
            finding["reason"] = REAR_QUARTER_REASON
        repaired.add(finding["id"])
    if repaired:
        local["unassigned"] = [fid for fid in local["unassigned"] if fid not in repaired]

    # When the saved report links both labels to one seam, keep the real panel's link.
    seam_links = {
        (f["defect_id"], f["assignment"]["part_id"])
        for f in local["findings"] if f["ownership_state"] == "edge_supported"
    }
    duplicates = {
        f["id"] for f in local["findings"]
        if f["ownership_state"] == "edge_supported" and f["assignment"]["part_id"] in aliases
        and (f["defect_id"], aliases[f["assignment"]["part_id"]]) in seam_links
    }
    return repaired, duplicates
