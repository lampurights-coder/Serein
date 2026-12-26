"""Resolve a front bumper mislabeled as rear when both masks trace the same part."""

from collections import defaultdict

import numpy as np
from scipy import ndimage

from serein.matching.assignment import COMPETING_MASKS
from serein.matching.edges import seam_radius
from serein.matching.evidence import pack, unpack
from serein.matching.parts import part_family
from serein.matching.policy import rules

FRONT_PANEL_REASON = "The headlight and grille identify the front bumper"
FRONT_LABELS = {"front_bumper", "rear_bumper", "headlight", "grille", "tail_light", "trunk_lid"}


def duplicate_front_panels(parts):
    by_name = defaultdict(list)
    for part in parts:
        if part["name"] in FRONT_LABELS:
            by_name[part["name"]].append(part)
    if any(not by_name[label] for label in ("front_bumper", "rear_bumper", "headlight", "grille")):
        return {}
    masks = {p["id"]: unpack(p["mask"]) for group in by_name.values() for p in group}
    candidates = defaultdict(set)
    for front in by_name["front_bumper"]:
        mask = masks[front["id"]]
        duplicates = []
        for rear in by_name["rear_bumper"]:
            other = masks[rear["id"]]
            if np.count_nonzero(mask & other) >= 0.95 * np.count_nonzero(mask | other):
                duplicates.append(rear)
        if not duplicates:
            continue

        nearby = ndimage.distance_transform_edt(~mask) <= seam_radius(mask.size)

        def has_contact(part):
            outline = masks[part["id"]]
            return np.count_nonzero(nearby & outline) >= 0.03 * part["mask"]["area"]

        if not any(p["score"] >= 0.75 and has_contact(p) for p in by_name["headlight"]):
            continue
        if any(p["score"] >= 0.55 and has_contact(p) for p in by_name["tail_light"]):
            continue
        grilles = [p for p in by_name["grille"] if p["score"] >= 0.75 and has_contact(p)]
        if not grilles:
            continue
        for rear in duplicates:
            candidates[rear["id"]].add(front["id"])
        # Some reports also have a weak trunk-lid label drawn on the same grille.
        for grille in grilles:
            for trunk in by_name["trunk_lid"]:
                a, b = masks[grille["id"]], masks[trunk["id"]]
                if trunk["score"] <= 0.50 and np.count_nonzero(a & b) >= 0.85 * np.count_nonzero(a | b):
                    candidates[trunk["id"]].add(grille["id"])
    return {alias: next(iter(owners)) for alias, owners in candidates.items() if len(owners) == 1}


def repair_saved_front_panels(snapshot):
    local, layers = snapshot["local"], snapshot["layers"]
    if not {"front_bumper", "rear_bumper", "headlight", "grille"} <= {p["name"] for p in local["parts"]}:
        return set(), set()

    evidence = {row["id"]: row for row in snapshot["evidence"] if row["source_role"].startswith("parts_")}
    known = {
        f["assignment"]["part_id"]: layers[f["id"]]["part"]
        for f in local["findings"] if f["assignment"]["part_id"] and layers[f["id"]]["part"]
    }
    parts = []
    for part in local["parts"]:
        if part["name"] not in FRONT_LABELS:
            continue
        observations = [
            evidence[eid] for eid in part["evidence_ids"] if eid in evidence
            and part_family(evidence[eid]["native_class"])[0] == part["name"]
        ]
        if not observations:
            continue
        best = max(observations, key=lambda row: row["full_score"])
        parts.append(part | {"score": best["full_score"], "mask": known.get(part["id"], best["binary_mask"])})
    aliases = duplicate_front_panels(parts)
    if not aliases:
        return set(), set()

    by_id = {p["id"]: p for p in parts}
    bumpers = {owner for owner in aliases.values() if by_id[owner]["name"] == "front_bumper"}
    masks = {p["id"]: unpack(p["mask"]) for p in parts if p["id"] in aliases or p["id"] in bumpers}
    other_masks = [
        unpack(row["binary_mask"]) for row in evidence.values()
        if part_family(row["native_class"])[0] not in {"front_bumper", "rear_bumper"}
    ]
    repaired = set()
    for finding in local["findings"]:
        assignment = finding["assignment"]
        if assignment["part_id"] or finding["damage_type"] not in {"dent", "paint damage"}:
            continue
        if finding["reason"] not in {COMPETING_MASKS, "Multiple possible source matches"}:
            continue
        layer = layers[finding["id"]]
        mark = unpack(layer["damage"])
        area = np.count_nonzero(mark)
        if any(np.count_nonzero(mark & mask) >= rules.minimum_part_share * area for mask in other_masks):
            continue
        candidates = [
            pid for pid in bumpers if np.count_nonzero(mark & masks[pid]) >= 0.85 * area
            and any(
                target == pid and np.count_nonzero(mark & masks[alias]) >= rules.minimum_part_share * area
                for alias, target in aliases.items()
            )
        ]
        if len(candidates) != 1:
            continue
        pid = candidates[0]
        part = by_id[pid]
        overlap = mark & masks[pid]
        assignment.update(part_id=pid, name=part["name"], side=part["side"],
                          share=float(overlap.sum() / area), source="local", confidence="high")
        layer.update(part=part["mask"], intersection=pack(overlap))
        finding.update(ownership_state="direct", reason=FRONT_PANEL_REASON)
        repaired.add(finding["id"])
    local["unassigned"] = [fid for fid in local["unassigned"] if fid not in repaired]

    seam_parts = {
        (f["defect_id"], f["assignment"]["part_id"])
        for f in local["findings"] if f["ownership_state"] == "edge_supported"
    }
    redundant_seams = {
        f["id"] for f in local["findings"]
        if f["ownership_state"] == "edge_supported" and f["assignment"]["part_id"] in aliases
        and (f["defect_id"], aliases[f["assignment"]["part_id"]]) in seam_parts
    }
    return repaired, redundant_seams
