"""Keep original missing-part suggestions and conservative interpretation hints."""


import numpy as np
from scipy import ndimage

from .assignment import BUMPERS, DENT_EXCLUSIONS
from .evidence import pack, unpack
from .policy import rules
from .parts import is_front_windshield, part_family

BUMPER_GAP = "Rear bumper visible below its expected mounting position"


def separated_edges(image, exposed, bumper, missing):
    """Test for two facing brightness edges across a wide horizontal span."""
    height, width = exposed.shape
    cols = np.flatnonzero(exposed.any(0) & bumper.any(0) & missing.any(0))
    if len(cols) < .30 * width:
        return False
    upper = height - 1 - exposed[::-1].argmax(0)[cols]
    lower = bumper.argmax(0)[cols]
    radius = max(2, round(height * .01))
    gradient = ndimage.gaussian_filter(np.asarray(image.convert("L"), dtype=np.float32),
                                       sigma=max(1, height / 768), order=(1, 0))
    offsets = np.arange(-radius, radius + 1)[:, None]
    dark = -gradient[(upper + offsets).clip(0, height - 1), cols]
    light = gradient[(lower + offsets).clip(0, height - 1), cols]
    gap = lower + light.argmax(0) - upper - dark.argmax(0)
    valid = (dark.max(0) > 6) & (light.max(0) > 6) & (gap > radius)
    return valid.mean() >= .20 and np.ptp(cols[valid]) >= .25 * width


def refine_bumper_gap(image, parts, findings, layers, disposition):
    """Only an edge-supported vacancy can override a weak trunk prediction."""
    candidates = [f for f in findings if f["damage_type"] == "missing part"
                  and f["assignment"]["name"] == "trunk_lid"]
    if len(candidates) != 1:
        return
    mark = candidates[0]
    old = mark["assignment"]["part_id"]
    panel = next(p for p in parts if p["id"] == old)
    bumpers = [p for p in parts if p["name"] == "rear_bumper" and p["label_corroborated"]]
    if panel["label_corroborated"] or len(bumpers) != 1:
        return
    bumper = bumpers[0]
    vacancy = unpack(layers[mark["id"]]["damage"])
    exposed = unpack(panel["mask"])
    cover = unpack(bumper["mask"])
    if (vacancy[exposed].mean() < .8 or exposed[vacancy].mean() < .8
            or cover[vacancy].mean() > .15 or not separated_edges(image, exposed, cover, vacancy)):
        return

    # Only the vacant surface loses its damage links. Keep damage on real adjacent panels.
    target = bumper["id"]
    linked = {f["defect_id"] for f in findings if f["assignment"]["part_id"] == target}
    rejected = set()
    for row in findings:
        if row["assignment"]["part_id"] != old:
            continue
        fid = row["id"]
        layer = layers[fid]
        damage = unpack(layer["damage"])
        if row["damage_type"] not in {"missing part", "dislocation"}:
            if vacancy[damage].mean() >= .8:
                rejected.add(fid)
            continue
        if row["defect_id"] in linked:
            rejected.add(fid)
            continue
        overlap = damage & cover
        row["assignment"].update(part_id=target, name=bumper["name"], side=bumper["side"],
                                 confidence="medium", share=float(cover[damage].mean()))
        row.update(ownership_state="edge_supported", reason=BUMPER_GAP)
        layer.update(part=bumper["mask"], intersection=pack(overlap) if overlap.any() else None)
    findings[:] = [f for f in findings if f["id"] not in rejected]
    for fid in rejected:
        del layers[fid]
    for item in disposition:
        if rejected.intersection(item["links"]):
            item["links"] = [fid for fid in item["links"] if fid not in rejected]
            if not item["links"]:
                item.update(state="suppressed", reason="Surface absent at bumper mounting position")
    if not any(f["assignment"]["part_id"] == old for f in findings):
        parts.remove(panel)


def assessments(findings, layers):
    result = []
    for finding in findings:
        if finding["damage_type"] != "missing part":
            continue
        packed = layers[finding["id"]]["damage"]
        x, y, w, h = packed["box"]
        fw, fh = packed["frame"]
        clipped = x == 0 or y == 0 or x + w == fw or y + h == fh
        displaced = finding.get("reason") == BUMPER_GAP
        result.append(
            dict(
                finding_id=finding["id"],
                evidence_ids=finding["evidence_ids"],
                expected_part=finding["assignment"]["name"],
                pre_check_hints=(["touches_frame"] if clipped else []) + (["bumper_gap"] if displaced else []),
                final_state="indeterminate",
                reason=BUMPER_GAP if displaced else "Removal requires positive visual evidence",
            )
        )
    return result


def raised_hood(panel, glass):
    """An upright hood reaches across or above the glass, not just its lower seam."""
    y, x = np.nonzero(panel)
    if not y.size or np.ptp(x) < .15 * panel.shape[1]:
        return False
    for window in glass:
        gy, gx = np.nonzero(window)
        if not gy.size or y.mean() > gy.mean() + .10 * np.ptp(gy):
            continue
        if min(x.max(), gx.max()) - max(x.min(), gx.min()) < .25 * np.ptp(x):
            continue
        radius = max(2, round(.016 * panel.shape[0]))
        near = ndimage.maximum_filter(panel, size=2 * radius + 1)
        if np.count_nonzero(near & window) >= .03 * min(y.size, gy.size):
            return True
    return False


def exposed_bay(region, hood):
    """Only a broad vacancy just below the raised panel, not a small missing component."""
    if region.mean() < .10:
        return False
    y, x = np.nonzero(region)
    hy, hx = np.nonzero(hood)
    return (np.ptp(x) >= .35 * region.shape[1]
            and y.mean() > hy.mean() and y.min() <= hy.max() + .06 * region.shape[0]
            and min(x.max(), hx.max()) - max(x.min(), hx.min()) >= .35 * np.ptp(hx))


def hood_report_items(items, parts):
    """Apply the hood guard to the standalone damage report, retaining other links."""
    hoods = [m for _, name, _, m in parts if part_family(name)[0] == "hood"]
    visible_bumpers = {part_family(name)[0] for _, name, _, m in parts if m.any()} & BUMPERS
    glass = [m for _, name, _, m in parts if is_front_windshield(name)]
    raised = [h for h in hoods if raised_hood(h, glass)]
    for row, crop in items:
        missing = row["damage"] == "missing part"
        if missing and any(part_family(link["part"])[0] in visible_bumpers
                           and link.get("fraction", 0) >= rules.minimum_part_share for link in row["parts"]):
            continue
        if row["damage"] == "dent" and row["parts"]:
            links = [link for link in row["parts"] if part_family(link["part"])[0] not in DENT_EXCLUSIONS]
            if not links:
                continue
            row = dict(row, parts=links)
        if not missing and not (raised and row["damage"] == "dent"):
            yield row, crop
            continue
        if missing and raised and (not row["parts"] or any(
                part_family(link["part"])[0] in {"hood", "grille"} for link in row["parts"])):
            x, y, w, h = row["box_xywh"]
            if not row["parts"] and not any(np.any(mask[y:y+h, x:x+w] & crop) for _, _, _, mask in parts):
                continue
            # A grille link can cover the open bay. Check the mask before keeping any links.
            region = np.zeros_like(raised[0], dtype=bool)
            region[y:y+h, x:x+w] = crop
            if any(exposed_bay(region, panel) for panel in raised):
                continue
        links = [link for link in row["parts"] if part_family(link["part"])[0] != "hood"]
        if links:
            yield dict(row, parts=links), crop
        elif not row["parts"]:
            yield row, crop


def visible_hood_conflicts(snapshot):
    """A visible hood cannot be missing. Handle broad open-bay duplicates separately."""
    parts = snapshot["local"]["parts"]
    hoods = [p for p in parts if p["name"] == "hood"]
    if not hoods:
        return set()
    missing = [f for f in snapshot["local"]["findings"] if f["damage_type"] == "missing part"]
    rejected = {f["id"] for f in missing if f["assignment"]["name"] == "hood"}
    masks = snapshot.get("part_masks", {})
    # A grille prediction can span the engine bay. Check all links to that
    # component together, but preserve independent missing lamps and other parts.
    grille_defects = {f.get("defect_id") or f["id"] for f in missing
                      if f["assignment"]["name"] == "grille"}
    regions = {f["id"]: unpack(snapshot["layers"][f["id"]]["damage"]) for f in missing
               if f["assignment"]["part_id"] is None or (f.get("defect_id") or f["id"]) in grille_defects}
    unknown = {f["id"]: regions[f["id"]] for f in missing if f["assignment"]["part_id"] is None}
    dents = [f for f in snapshot["local"]["findings"] if f["damage_type"] == "dent"
             and f["assignment"]["name"] == "hood"]
    if not masks or not (regions or dents):
        return rejected
    # Require a broad detection covering the hood and reaching the windshield.
    # A separate small missing component inside the engine bay must survive.
    glass = [unpack(masks[p["id"]]) for p in parts
             if is_front_windshield(p["name"]) and p["id"] in masks]
    for hood in hoods:
        if hood["id"] not in masks:
            continue
        panel = unpack(masks[hood["id"]])
        if raised_hood(panel, glass):
            rejected.update(f["id"] for f in dents if f["assignment"]["part_id"] == hood["id"])
            rejected.update(fid for fid, region in regions.items() if exposed_bay(region, panel))
        for fid, region in unknown.items():
            if (region.mean() < .10 or region[panel].mean() < .80
                    or not any(region[g].mean() >= .25 for g in glass)):
                continue
            rejected.add(fid)
            for key, peer in unknown.items():
                if peer.sum() >= .50 * region.sum() and region[peer].mean() >= .90:
                    rejected.add(key)
    return rejected


def vacancy_remainders(snapshot, hood_conflict):
    """Keep full damage masks. Only Swin-L vacancies lose overlapping pixels."""
    local, layers = snapshot["local"], snapshot["layers"]
    evidence = {e["id"]: e for e in snapshot["evidence"]}
    if not any(e["source_role"] == "swin" and e["native_class"] == "missing part"
               for e in evidence.values()):
        return {}
    vacancies = {f["id"]: f for f in local["findings"] if f["damage_type"] == "missing part"}
    occupied = np.zeros(tuple(reversed(snapshot["transform"]["working"])), dtype=bool)
    for fid, layer in layers.items():
        if fid not in vacancies:
            occupied |= unpack(layer["damage"])

    # Include the same eligible SAM geometry used by Model comparison, even
    # when a later panel compatibility rule suppressed that damage link.
    decisions = {}
    for d in snapshot["disposition"]:
        if (d.get("reason") or "").startswith(("Tiny isolated fragment", "Below scratch confidence")):
            continue
        decisions.setdefault(d["evidence_id"], []).append(d)
    candidates = []
    for eid, entries in decisions.items():
        row = evidence.get(eid)
        if not row or row["source_role"] not in {"damage_sam", "swin"}:
            continue
        labels, _ = ndimage.label(unpack(row["binary_mask"]), np.ones((3, 3), bool))
        for d in entries:
            component = labels == d["component_index"]
            if row["native_class"] != "missing part":
                if row["source_role"] == "damage_sam" or d["state"] == "linked":
                    occupied |= component
            elif row["source_role"] == "swin" and d.get("reason") == hood_conflict:
                candidates.append((d, component))

    # Preserve independent finding IDs even when two vacancies touch.
    removed = {}
    for fid in vacancies:
        remainder = unpack(layers[fid]["damage"]) & ~occupied
        if remainder.any():
            layers[fid]["damage"] = pack(remainder)
            occupied |= remainder
        else:
            removed[fid] = "Vacancy entirely covered by other damage"
    if not candidates:
        return removed

    # A visible hood cannot be missing. Recover only broad proposals
    # with independent panel support outside the hood, as mask-only rows.
    hood, other = np.zeros_like(occupied), np.zeros_like(occupied)
    panels, glass = [], []
    for part in local["parts"]:
        packed = snapshot.get("part_masks", {}).get(part["id"])
        if packed:
            mask = unpack(packed)
            if part["name"] == "hood":
                panels.append(mask)
                hood |= mask
            else:
                other |= mask
                if is_front_windshield(part["name"]):
                    glass.append(mask)
    # A raised hood sits above its bay. Other masks inside the bay cannot
    # justify restoring it, even when the original links have been removed.
    raised = [panel for panel in panels if raised_hood(panel, glass)]
    outside = other & ~hood & ~occupied
    candidates = [(d, mask) for d, mask in candidates if (mask & outside).any()
                  and not any(exposed_bay(mask, panel) for panel in raised)
                  and (mask & outside).sum() >= rules.minimum_part_share * (mask & ~occupied).sum()]
    if not candidates:
        return removed
    # Group recovered proposals before subtraction so a cut cannot create
    # multiple findings from one connected vacancy.
    union = np.logical_or.reduce([mask for _, mask in candidates])
    regions, count = ndimage.label(union, np.ones((3, 3), bool))
    next_id = max((int(k[1:]) for k in layers if k.startswith("F") and k[1:].isdigit()), default=0)
    for index in range(1, count + 1):
        remainder = (regions == index) & ~occupied
        if not remainder.any():
            continue
        refs = [d for d, mask in candidates if (remainder & mask).any()]
        key = f"F{next_id + index}"
        finding = dict(id=key, defect_id=key, damage_type="missing part", agreement="swin_only",
                       assignment=dict(part_id=None, name=None, side="unknown", source="unassigned",
                                       confidence="unknown", share=None),
                       damage_confidence="medium", joint_id=None, review="proposed",
                       evidence_ids=sorted({d["evidence_id"] for d in refs}),
                       reason="Missing part mask only", ownership_state="uncertain_vehicle")
        local["findings"].append(finding)
        local["unassigned"].append(key)
        layers[key] = dict(damage=pack(remainder), part=None, intersection=None)
        for d in refs:
            d.update(links=[key], state="linked", reason="Swin-L missing part after damage subtraction")
    return removed
