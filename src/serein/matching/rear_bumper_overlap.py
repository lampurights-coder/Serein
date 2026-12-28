"""Recover damage ownership when a rear bumper mask spills onto the quarter panel."""

import numpy as np
from scipy.ndimage import binary_dilation

from serein.matching.assignment import COMPETING_MASKS
from serein.matching.evidence import pack, unpack
from serein.matching.parts import compatible_side, part_family
from serein.matching.policy import rules

REASON = "Matched to separate panel outlines after resolving rear bumper overlap"


def repair_rear_bumper_overlap(snapshot):
    local, layers = snapshot["local"], snapshot["layers"]
    unresolved = [f for f in local["findings"] if not f["assignment"]["part_id"]
                  and f["damage_type"] in {"dent", "paint damage"}
                  and f["reason"] in {COMPETING_MASKS, "Multiple possible source matches"}]
    masks = snapshot.get("part_masks", {})
    if not unresolved or not masks:
        return set()
    evidence = {e["id"]: e for e in snapshot["evidence"] if e["source_role"].startswith("parts_")}
    parts = [(p, unpack(masks[p["id"]])) for p in local["parts"] if p["id"] in masks]
    corrected = []
    for quarter, q in parts:
        if quarter["name"] != "rear_quarter_panel":
            continue
        if not {"parts_sam", "parts_yolo"} <= {
            evidence[eid]["source_role"] for eid in quarter["evidence_ids"]
            if eid in evidence and part_family(evidence[eid]["native_class"])[0] == quarter["name"]
        }:
            continue
        for bumper, broad in parts:
            if bumper["name"] != "rear_bumper" or (broad & q).sum() < .90 * q.sum():
                continue
            for eid in bumper["evidence_ids"]:
                row = evidence.get(eid)
                if not row or row["source_role"] != "parts_yolo" or part_family(row["native_class"])[0] != "rear_bumper":
                    continue
                narrow = unpack(row["binary_mask"])
                if (broad & narrow).sum() >= .85 * narrow.sum() and (q & narrow).sum() <= .05 * narrow.sum():
                    corrected.append((quarter, q, bumper, broad, narrow))
    if len(corrected) != 1:
        return set()
    quarter, quarter_mask, bumper, broad, narrow = corrected[0]

    # The rear door meets the quarter panel. Respect the original label unless
    # the rear-door detection independently matches that same adjacent outline.
    changed = set()
    for part, outline in parts:
        if part["name"] != "front_door":
            continue
        if not (binary_dilation(outline, iterations=3) & quarter_mask).any():
            continue
        rear = []
        for eid in part["evidence_ids"]:
            row = evidence.get(eid)
            if not row or row["source_role"] != "parts_yolo" or row["full_score"] < .85:
                continue
            name, side = part_family(row["native_class"])
            if name != "rear_door" or not compatible_side(side, quarter["side"]):
                continue
            model_mask = unpack(row["binary_mask"])
            if (model_mask & outline).sum() >= .85 * (model_mask | outline).sum():
                rear.append(side)
        if len(rear) != 1 or any(p["name"] == "rear_door" and p["side"] == rear[0] for p, _ in parts):
            continue
        part.update(name="rear_door", side=rear[0])
        for finding in local["findings"]:
            if finding["assignment"]["part_id"] == part["id"]:
                finding["assignment"].update(name="rear_door", side=rear[0])
                changed.add(finding["id"])

    additions = {}
    resolved = set()
    for finding in unresolved:
        fid = finding["id"]
        layer = layers[fid]
        damage = unpack(layer["damage"])
        area = int(damage.sum())
        if not area or (damage & quarter_mask).sum() < .50 * area or (damage & broad).sum() < .50 * area:
            continue
        overlaps = []
        for part, outline in parts:
            if part["id"] == bumper["id"]:
                outline = narrow
            hit = damage & outline
            if hit.sum() >= rules.minimum_part_share * area:
                overlaps.append((part, outline, hit))
        if not overlaps or any(p["id"] not in {quarter["id"], bumper["id"]}
                               and p["name"] not in {"front_door", "rear_door"} for p, _, _ in overlaps):
            continue
        counts = np.sum([hit for _, _, hit in overlaps], axis=0)
        owners = [row for row in overlaps if (row[2] & (counts == 1)).sum() >= rules.minimum_part_share * area]
        if not any(p["id"] == quarter["id"] for p, _, _ in owners):
            continue
        owners.sort(key=lambda row: row[0]["id"] != quarter["id"])
        links = []
        for index, (part, outline, hit) in enumerate(owners):
            key = fid if index == 0 else f"{fid}-{part['id']}"
            row = dict(finding, id=key, ownership_state="direct", reason=REASON)
            row["assignment"] = dict(part_id=part["id"], name=part["name"], side=part["side"],
                                     source="local", confidence="medium", share=int(hit.sum()) / area)
            layers[key] = dict(layer, part=pack(outline), intersection=pack(hit))
            links.append(row)
            changed.add(key)
        additions[fid] = links
        resolved.add(fid)
    if additions:
        local["findings"] = [row for f in local["findings"] for row in additions.get(f["id"], [f])]
        local["unassigned"] = [fid for fid in local["unassigned"] if fid not in resolved]
        for observation in snapshot["disposition"]:
            observation["links"] = [row["id"] for fid in observation["links"]
                                    for row in additions.get(fid, [{"id":fid}])]
    return changed
