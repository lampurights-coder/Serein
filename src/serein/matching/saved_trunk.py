"""Resolve saved dents where the same panel was labeled hood and trunk lid."""

import numpy as np

from serein.matching.assignment import (
    COMPETING_MASKS,
    FRONT_CONTEXT,
    REAR_CONTEXT,
    TRUNK_LABEL_EVIDENCE,
    assign,
)
from serein.matching.evidence import pack, unpack
from serein.matching.parts import part_family


def repair_saved_trunk(snapshot):
    local, layers = snapshot["local"], snapshot["layers"]
    dents = [
        f for f in local["findings"]
        if f["damage_type"] == "dent"
        and f["assignment"]["part_id"] is None
        and f["reason"] == COMPETING_MASKS
    ]
    known = {
        f["assignment"]["part_id"]: layers[f["id"]]["part"]
        for f in local["findings"]
        if f["assignment"]["part_id"] and layers[f["id"]]["part"]
    }
    trunks = {p["id"] for p in local["parts"] if p["name"] == "trunk_lid" and p["id"] in known}
    if not dents or not trunks:
        return set()

    observations = {
        e["id"]: e for e in snapshot["evidence"] if e["source_role"].startswith("parts_")
    }
    masks = {}
    parts = []
    for part in local["parts"]:
        sources = []
        for eid in part["evidence_ids"]:
            e = observations.get(eid)
            if e is not None and part_family(e["native_class"])[0] == part["name"]:
                if eid not in masks:
                    masks[eid] = unpack(e["binary_mask"])
                sources.append((e["source_role"], masks[eid]))
        if part["id"] in known:
            outline = unpack(known[part["id"]])
        elif sources:
            # Include all supported outlines to avoid overlooking a competing part.
            outline = np.logical_or.reduce([mask for _, mask in sources])
        else:
            continue
        node = part.copy()
        if part["name"] in REAR_CONTEXT | FRONT_CONTEXT:
            corroboration = {
                role for role, mask in sources
                if np.count_nonzero(outline & mask) >= 0.50 * np.count_nonzero(outline | mask)
            }
            node["label_corroborated"] = {"parts_sam", "parts_yolo"} <= corroboration
        parts.append((node, outline))

    repaired = set()
    for finding in dents:
        layer = layers[finding["id"]]
        owners = assign(unpack(layer["damage"]), parts, damage_type="dent")
        if len(owners) != 1:
            continue
        part, portion, share, _, reason = owners[0]
        if reason != TRUNK_LABEL_EVIDENCE or part["id"] not in trunks:
            continue
        layer.update(part=known[part["id"]], intersection=pack(portion))
        finding["assignment"].update(
            part_id=part["id"], name=part["name"], side=part["side"],
            share=share, source="local", confidence="high",
        )
        finding.update(reason=TRUNK_LABEL_EVIDENCE, ownership_state="direct")
        repaired.add(finding["id"])
    if repaired:
        local["unassigned"] = [fid for fid in local["unassigned"] if fid not in repaired]
    return repaired
