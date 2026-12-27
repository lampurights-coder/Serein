"""Keep original missing-part suggestions and conservative interpretation hints."""


import numpy as np
from scipy import ndimage

from .evidence import pack, unpack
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
    if not hoods:
        yield from items
        return
    glass = [m for _, name, _, m in parts if is_front_windshield(name)]
    raised = [h for h in hoods if raised_hood(h, glass)]
    for row, crop in items:
        missing = row["damage"] == "missing part"
        if not missing and not (raised and row["damage"] == "dent"):
            yield row, crop
            continue
        links = [link for link in row["parts"] if part_family(link["part"])[0] != "hood"]
        if links:
            yield dict(row, parts=links), crop
        elif not row["parts"]:
            if missing and raised:
                x, y, w, h = row["box_xywh"]
                # Apply the dashboard's off-vehicle guard to background seen around the lid.
                if not any(np.any(mask[y:y+h, x:x+w] & crop) for _, _, _, mask in parts):
                    continue
                region = np.zeros_like(raised[0], dtype=bool)
                region[y:y+h, x:x+w] = crop
                if any(exposed_bay(region, panel) for panel in raised):
                    continue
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
    unknown = {f["id"]: unpack(snapshot["layers"][f["id"]]["damage"])
               for f in missing if f["assignment"]["part_id"] is None}
    dents = [f for f in snapshot["local"]["findings"] if f["damage_type"] == "dent"
             and f["assignment"]["name"] == "hood"]
    if not masks or not (unknown or dents):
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
            rejected.update(fid for fid, region in unknown.items() if exposed_bay(region, panel))
        for fid, region in unknown.items():
            if (region.mean() < .10 or region[panel].mean() < .80
                    or not any(region[g].mean() >= .25 for g in glass)):
                continue
            rejected.add(fid)
            for key, peer in unknown.items():
                if peer.sum() >= .50 * region.sum() and region[peer].mean() >= .90:
                    rejected.add(key)
    return rejected
