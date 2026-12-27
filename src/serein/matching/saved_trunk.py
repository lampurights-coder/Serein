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


def consolidate_trunks(snapshot):
    """Fold nested trunk fragments into the full lid without changing raw evidence."""
    local, layers = snapshot["local"], snapshot["layers"]
    masks = snapshot.get("part_masks", {})
    lids = [p for p in local["parts"] if p["name"] == "trunk_lid" and p["id"] in masks]
    if len(lids) < 2:
        return set()
    lid = max(lids, key=lambda p: masks[p["id"]]["area"])
    pid = lid["id"]
    outline = unpack(masks[pid])
    fragments = {
        p["id"] for p in lids if p is not lid
        and np.count_nonzero(outline & unpack(masks[p["id"]])) >= 0.95 * masks[p["id"]]["area"]
    }
    if not fragments:
        return set()
    return fold_fragments(snapshot, lid, fragments, repair_paint=True)


def consolidate_fragments(snapshot):
    """Coalesce repeated masks, never different parts just because their names match."""
    local = snapshot["local"]
    masks = snapshot.get("part_masks", {})
    changed = set()
    parts = sorted((p for p in local["parts"] if p["id"] in masks),
                   key=lambda p: -masks[p["id"]]["area"])
    for i, main in enumerate(parts):
        pid = main["id"]
        if pid not in masks or main["name"] == "trunk_lid":
            continue
        fragments = set()
        for other in parts[i+1:]:
            oid = other["id"]
            if oid not in masks or main["name"] != other["name"] or main["side"] != other["side"]:
                continue
            shared = set(main["evidence_ids"]).intersection(other["evidence_ids"])
            required = 0.60 if shared else 0.90
            outline = unpack(masks[pid])
            if np.count_nonzero(outline & unpack(masks[oid])) < required * masks[oid]["area"]:
                continue
            # Preserve any independent defect which the larger outline cannot explain.
            if any(f["assignment"]["part_id"] == oid and f["ownership_state"] != "edge_supported"
                   and not np.any(unpack(snapshot["layers"][f["id"]]["damage"]) & outline)
                   for f in local["findings"]):
                continue
            fragments.add(oid)
        if fragments:
            changed.update(fold_fragments(snapshot, main, fragments))
    return changed


def fold_fragments(snapshot, main, fragments, *, repair_paint=False):
    local, layers = snapshot["local"], snapshot["layers"]
    masks = snapshot["part_masks"]
    pid = main["id"]
    outline = unpack(masks[pid])
    main["evidence_ids"] = sorted({eid for p in local["parts"] if p is main or p["id"] in fragments
                                   for eid in p["evidence_ids"]})
    local["parts"] = [p for p in local["parts"] if p["id"] not in fragments]
    for key in fragments:
        masks.pop(key)
        snapshot.get("contested_parts", {}).pop(key, None)
    for joint in local.get("joints", []):
        for field in ("part_ids", "displaced_ids"):
            joint[field] = [pid if key in fragments else key for key in joint[field]]
    existing = {f["defect_id"]: f["id"] for f in local["findings"] if f["assignment"]["part_id"] == pid}
    redirects = dict.fromkeys(fragments, pid)
    changed = set()
    for finding in local["findings"]:
        owner = finding["assignment"]["part_id"]
        fid, defect = finding["id"], finding["defect_id"]
        paint = (repair_paint and owner is None and finding["damage_type"] == "paint damage"
                 and finding.get("reason") == COMPETING_MASKS)
        if owner not in fragments and not paint:
            continue
        layer = layers[fid]
        mark = unpack(layer["damage"])
        hit = mark & outline
        share = float(hit.sum() / max(1, mark.sum()))
        if paint:
            # A plate can sit inside the lid. Require near-total coverage and
            # independent paint pixels outside the plate. Never override a competing panel.
            if share < 0.95:
                continue
            others = {p["name"] for p in local["parts"] if p["id"] != pid and p["id"] in masks
                      and unpack(masks[p["id"]])[mark].mean() >= 0.15}
            if others - {"license_plate"}:
                continue
            if any(unpack(masks[p["id"]])[mark].mean() > 0.85 for p in local["parts"]
                   if p["name"] == "license_plate" and p["id"] in masks):
                continue
        if defect in existing:
            redirects[fid] = existing[defect]
            del layers[fid]
            continue
        existing[defect] = fid
        layer.update(part=masks[pid], intersection=pack(hit) if hit.any() else None)
        finding["assignment"].update(part_id=pid, name=main["name"], side=main["side"],
                                     share=share, source="local", confidence="medium")
        if paint:
            finding.update(reason="Paint contained by the full trunk lid", ownership_state="direct")
        changed.add(fid)
    for item in snapshot["disposition"]:
        item["links"] = list(dict.fromkeys(redirects.get(k, k) for k in item["links"]))
    local["unassigned"] = [fid for fid in local["unassigned"] if fid not in changed]
    return changed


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
