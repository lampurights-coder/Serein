from .policy import rules
from .saved_doors import repair_saved_doors, repair_saved_panels
from .saved_trunk import consolidate_fragments, consolidate_trunks, repair_saved_trunk
from dataclasses import asdict
import io
import json
from math import ceil, sqrt

import numpy as np
from PIL import Image
from scipy import ndimage

from serein.matching.assignment import (
    WHEEL_PARTS, WINDSHIELD_PARTS, DENT_EXCLUSIONS, BUMPERS, COMPETING_MASKS, BUMPER_OWNER, REAR_PANEL_FAMILIES, REAR_PANEL_EVIDENCE,
    FENDER_FAMILIES, FENDER_EVIDENCE,
)
from serein.matching.edges import seam_radius
from serein.matching.evidence import observations, pack, unpack
from serein.matching.findings import build_findings, resolve_panel_scratches
from serein.matching.geometry import Transform
from serein.matching.front_panels import FRONT_PANEL_REASON, duplicate_front_panels, repair_saved_front_panels
from serein.matching.headlight_seams import WEAK_HEADLIGHT_LINK, weak_headlight_links
from serein.matching.joints import proposals
from serein.matching.missing import assessments, raised_hood, refine_bumper_gap, visible_hood_conflicts, vacancy_remainders

from serein.matching.parts import fuse_links, part_family, is_front_windshield, agreement_family
from serein.matching.rear_bumper_overlap import repair_rear_bumper_overlap
from serein.matching.rear_panels import resolve_rear_panels, repair_saved_rear_panels
from serein.matching.rear_quarter import REAR_QUARTER_REASON, duplicate_fenders, repair_saved_quarter_panel


def build(image, capture, original, angle, family=None, damage_threshold=None):
    """Build immutable review evidence from the outputs of one local pass."""
    raw_parts, fused, damage = capture
    evidence = []
    for role, items in raw_parts.items():
        evidence.extend(
            observations(
                role, [(name, score, mask, (0, 0)) for _, name, score, mask in items], image.size
            )
        )
    for role, items in damage.items():
        evidence.extend(
            observations(
                role,
                [
                    (r["damage"], r.get("_review_score", r["score"]), mask, r["box_xywh"][:2])
                    for r, mask in items
                ],
                image.size,
            )
        )
    parts = fuse_links(fused, evidence, image.size, family)
    parts = resolve_rear_panels(parts, evidence)
    duplicate_ids = duplicate_fenders(parts) | duplicate_front_panels(parts)
    findings, layers, disposition = build_findings(evidence, parts, duplicate_parts=duplicate_ids, damage_threshold=damage_threshold)
    refine_bumper_gap(image, parts, findings, layers, disposition)
    for row in evidence:
        if row["source_role"].startswith("parts_"):
            links = [p["id"] for p in parts if row["id"] in p["evidence_ids"]]
            disposition.append(
                dict(
                    evidence_id=row["id"],
                    component_index=0,
                    links=links,
                    state="linked" if links else "suppressed",
                    reason="Existing parts fusion retained"
                    if links
                    else "Not retained by existing parts fusion",
                )
            )
    with Image.open(io.BytesIO(original), formats=("PNG", "JPEG", "WEBP")) as src:
        exif = src.getexif().get(274, 1)
        transform = Transform(src.size, image.size, exif if exif in range(1, 9) else 1, angle)
    protected = {p["id"] for p in parts if p.get("label_corroborated")}
    local = dict(
        parts=[{k: p[k] for k in ("id", "name", "side", "evidence_ids")} for p in parts],
        findings=findings,
        joints=proposals([p for p in parts if p["id"] not in duplicate_ids]),
        notes=[],
        review_queue=[],
        exclusions=[d for d in disposition if d["state"] == "outside_vehicle"],
        unassigned=[r["id"] for r in findings if r["assignment"]["part_id"] is None],
    )
    upright = io.BytesIO()
    image.save(upright, format="PNG")
    snapshot = dict(
        local=local,
        part_masks={p["id"]: p["mask"] for p in parts},
        layers=layers,
        evidence=evidence,
        disposition=disposition,
        transform=asdict(transform),
        missing=assessments(findings, layers),
        contested_parts={
            p["id"]: p["contested_names"]
            for p in parts
            if p["contested_names"] and p["id"] not in protected
        },
        matching_version=rules.version,
    )
    suppress_dots(snapshot)
    resolve_lamps(snapshot)
    resolve_nested_surface_marks(snapshot)
    resolve_bumper_cracks(snapshot)
    filter_incompatible_parts(snapshot, parts)
    normalize_parts(snapshot)
    repair_rear_bumper_overlap(snapshot)
    return snapshot, upright.getvalue()


def retain_findings(report, layers):
    """Keep local and saved comparison references aligned without renumbering."""
    report["findings"] = [f for f in report["findings"] if f["id"] in layers]
    for key in ("unassigned", "review_queue", "notes"):
        report[key] = [fid for fid in report[key] if fid in layers]


def suppress_dots(snapshot):
    # Measure the whole defect, never its potentially tiny overlap with one panel.
    layers = snapshot["layers"]
    width, height = snapshot["transform"]["working"]
    limit = ceil(10 * sqrt(width * height / (1024 * 768)))
    dots = {
        fid: layer["damage"]["area"]
        for fid, layer in layers.items()
        if max(layer["damage"]["box"][2:]) <= limit
    }
    # A single dent prediction may also contain disconnected flecks. Use its
    # original area, never the smaller portion assigned to an individual part.
    source_sizes = {row["id"]: row["pixel_count"] for row in snapshot.get("evidence", [])}
    for finding in snapshot["local"]["findings"]:
        if finding["damage_type"] != "dent" or finding.get("agreement") == "both":
            continue
        fid = finding["id"]
        damage = layers[fid]["damage"]
        area = damage["area"]
        span = max(damage["box"][2:])
        fragment = any(source_sizes.get(eid, 0) >= area * 100 for eid in finding.get("evidence_ids", []))
        if fragment and area <= (2 * limit) ** 2 and span <= 2.5 * limit:
            dots[fid] = area
    if not dots:
        return
    for fid in dots:
        del layers[fid]
    retain_findings(snapshot["local"], layers)
    snapshot["missing"] = [m for m in snapshot["missing"] if m["finding_id"] not in dots]
    for item in snapshot["disposition"]:
        if item["links"] and item["links"][0] in dots:
            item.update(
                state="suppressed", reason="Dot-sized damage component",
                pixel_count=dots[item["links"][0]], links=[],
            )


def repair_saved_bumpers(snapshot):
    """Reuse a known fused bumper outline. Never infer an instance ID from raw mask order."""
    local, layers = snapshot["local"], snapshot["layers"]
    parts = local["parts"]
    names = [p["name"] for p in parts if p["name"] in BUMPERS]
    if len(names) == len(set(names)):
        return set()
    known = {
        f["assignment"]["part_id"]: layers[f["id"]]["part"]
        for f in local["findings"] if f["assignment"]["part_id"]
    }
    evidence = {e["id"]: e["binary_mask"] for e in snapshot["evidence"]}
    repaired = set()
    for f in local["findings"]:
        if f["assignment"]["part_id"] or f["reason"] != COMPETING_MASKS:
            continue
        layer = layers[f["id"]]
        damage = unpack(layer["damage"])
        area = layer["damage"]["area"]
        hits = []
        for part in parts:
            # For unsaved outlines, any competing source is enough to veto a repair.
            masks = [known[part["id"]]] if part["id"] in known else [
                evidence[eid] for eid in part["evidence_ids"]
            ]
            share = max((int((damage & unpack(m)).sum()) / area for m in masks), default=0)
            if share >= rules.minimum_part_share:
                hits.append((part, share))
        if len(hits) < 2 or len({p["name"] for p, _ in hits}) != 1:
            continue
        candidates = [(p, s) for p, s in hits if p["id"] in known and p["name"] in BUMPERS]
        if not candidates:
            continue
        part, share = max(candidates, key=lambda row: row[1])
        if share < 0.5:
            continue
        mask = known[part["id"]]
        layer.update(part=mask, intersection=pack(damage & unpack(mask)))
        f["assignment"].update(part_id=part["id"], name=part["name"], side=part["side"],
                               share=share, source="local", confidence="high" if share >= .75 else "medium")
        f.update(reason=BUMPER_OWNER, ownership_state="direct")
        repaired.add(f["id"])
    if repaired:
        local["unassigned"] = [i for i in local["unassigned"] if i not in repaired]
        snapshot["missing"] = assessments(local["findings"], layers)
    return repaired


def recover_suppressed_dents(snapshot):
    """Replay only legacy dent components lost to the lamp/glass veto, in memory."""
    pending = {(d["evidence_id"], d["component_index"]): d for d in snapshot["disposition"]
               if d["state"] == "suppressed" and d.get("reason") == DENT_CONFLICT and not d["links"]}
    masks = snapshot.get("part_masks", {})
    if not pending or not masks:
        return set()
    local, layers = snapshot["local"], snapshot["layers"]
    parts = [dict(p, mask=masks[p["id"]]) for p in local["parts"] if p["id"] in masks]
    ids = {eid for eid, _ in pending}
    evidence = [e for e in snapshot["evidence"] if e["id"] in ids and e["native_class"] == "dent"]
    rows, rebuilt, decisions = build_findings(evidence, parts)
    restored = set()
    for row in rows:
        key, owner = row["id"], row["assignment"]
        if (not owner["name"] or incompatible_dent(row) or (owner["share"] or 0) <= .5
                or row["ownership_state"] != "direct"):
            continue
        sources = [(d["evidence_id"], d["component_index"]) for d in decisions if key in d["links"]]
        if not sources or not all(source in pending for source in sources):
            continue
        # Keep existing finding IDs and the IDs allocated by vacancy replay stable.
        fid = key + "-dent-" + owner["part_id"]
        row.update(id=fid, defect_id="recovered-" + row["defect_id"])
        layers[fid] = rebuilt[key]
        local["findings"].append(row)
        for source in sources:
            pending[source].update(state="linked", links=[fid], reason="Recovered dent on visible panel")
        restored.add(fid)
    return restored


def read_snapshot(snapshot_json):
    snapshot = json.loads(snapshot_json)
    restored = recover_suppressed_dents(snapshot) if snapshot.get("matching_version", 0) < 38 else set()
    suppress_dots(snapshot)
    changed = set() if snapshot.get("matching_version", 0) >= 3 else repair_saved_doors(snapshot)
    changed.update(restored)
    if snapshot.get("matching_version") == 42:
        # Saved v42 inspections have the two real intersections but the old seam label.
        changed.update(resolve_panel_scratches(
            snapshot["local"]["findings"], snapshot["layers"], snapshot["evidence"], 0.30
        ))
    changed.update(repair_saved_bumpers(snapshot))
    if snapshot.get("matching_version", 0) < 5:
        changed.update(repair_saved_trunk(snapshot))
    if snapshot.get("matching_version", 0) < 12:
        changed.update(repair_saved_panels(snapshot, REAR_PANEL_FAMILIES, REAR_PANEL_EVIDENCE))
    if snapshot.get("matching_version", 0) < 40:
        changed.update(repair_saved_panels(snapshot, FENDER_FAMILIES, FENDER_EVIDENCE))
    obsolete_links = {}
    if snapshot.get("matching_version", 0) < 14:
        repaired, rear_links = repair_saved_quarter_panel(snapshot)
        obsolete_links.update(dict.fromkeys(rear_links, REAR_QUARTER_REASON))
        changed.update(repaired)
    if snapshot.get("matching_version", 0) < 16:
        repaired, front_links = repair_saved_front_panels(snapshot)
        changed.update(repaired)
        obsolete_links.update(dict.fromkeys(front_links, FRONT_PANEL_REASON))
    changed.update(resolve_lamps(snapshot))
    changed.update(resolve_nested_surface_marks(snapshot))
    changed.update(resolve_bumper_cracks(snapshot))
    filter_incompatible_parts(snapshot, obsolete_links=obsolete_links)
    changed.update(normalize_parts(snapshot))
    if snapshot.get('matching_version', 0) < 41:
        changed.update(repair_saved_rear_panels(snapshot))
    changed.update(repair_rear_bumper_overlap(snapshot))
    changed.update(mask_only_vacancies(snapshot))
    return snapshot, changed & snapshot["layers"].keys()


def normalize_parts(snapshot):
    changed = consolidate_trunks(snapshot)
    changed.update(consolidate_fragments(snapshot))
    if len(snapshot["local"]["findings"]) != len(snapshot["layers"]):
        retain_findings(snapshot["local"], snapshot["layers"])
        snapshot["missing"] = [m for m in snapshot["missing"] if m["finding_id"] in snapshot["layers"]]
    return changed


GLASS_PARTS = {
    "front_windshield", "rear_windshield", "windshield", "windscreen",
    "front_side_window", "rear_side_window", "side_window", "quarter_window",
    "window", "door_glass", "glass", "sunroof", "mirror_glass",
}
LIGHT_DAMAGE_PARTS = {
    "broken headlight": {"headlight"},
    "broken taillight": {"tail_light"},
    "broken lamp": {"headlight", "tail_light", "fog_lamp", "fog_light",
                    "turn_signal", "indicator", "brake_light", "reverse_light", "lamp"},
}
DAMAGE_PARTS = {**LIGHT_DAMAGE_PARTS, "broken glass": GLASS_PARTS}
UNPAINTED_PARTS = WHEEL_PARTS | WINDSHIELD_PARTS | {
    "wheel_rim", "headlight", "headlamp", "head_light", "head_lamp",
    "front_windshield_glass", "rear_windshield_glass", "back_windshield_glass",
}


DENT_CONFLICT = "Dent on a headlight or windshield is a false positive"


def incompatible_dent(finding):
    name = finding["assignment"]["name"]
    return finding["damage_type"] == "dent" and bool(name) and part_family(name)[0] in DENT_EXCLUSIONS


def paint_damage_on_unpainted_part(finding):
    name = finding["assignment"]["name"]
    return (
        finding["damage_type"] == "paint damage"
        and name is not None
        and part_family(name)[0] in UNPAINTED_PARTS
    )


HOOD_CONFLICT = "Visible hood contradicts missing hood or open engine bay detection"
OUTSIDE_VEHICLE = "Damage has zero overlap with the detected vehicle area"


def resolve_bumper_cracks(snapshot):
    """Resolve only duplicate front/rear bumper outlines with one corroborated label."""
    local = snapshot["local"]
    masks = snapshot.get("part_masks", {})
    pending = [f for f in local["findings"] if f["damage_type"] == "crack"
               and not f["assignment"]["part_id"] and f.get("reason") == COMPETING_MASKS]
    if not pending or not masks:
        return set()
    evidence = {e["id"]: e for e in snapshot["evidence"] if e["source_role"].startswith("parts_")}
    repaired = set()
    for f in pending:
        layer = snapshot["layers"][f["id"]]
        damage = unpack(layer["damage"])
        hits = []
        for part in local["parts"]:
            if part["id"] not in masks:
                continue
            outline = unpack(masks[part["id"]])
            share = np.count_nonzero(damage & outline) / layer["damage"]["area"]
            if share >= rules.minimum_part_share:
                hits.append((part, outline, share))
        if len(hits) != 2 or {p["name"] for p, _, _ in hits} != BUMPERS:
            continue
        a, b = (outline for _, outline, _ in hits)
        if min(h[2] for h in hits) < .90 or np.count_nonzero(a & b) < .85 * np.count_nonzero(a | b):
            continue
        supported = []
        for part, outline, share in hits:
            sources = set()
            for eid in part["evidence_ids"]:
                row = evidence.get(eid)
                if not row or part_family(row["native_class"])[0] != part["name"]:
                    continue
                raw = unpack(row["binary_mask"])
                if np.count_nonzero(raw & outline) >= .50 * np.count_nonzero(raw | outline):
                    sources.add(row["source_role"])
            if {"parts_sam", "parts_yolo"} <= sources:
                supported.append((part, outline, share))
        if len(supported) != 1:
            continue
        owner, outline, share = supported[0]
        f["assignment"].update(part_id=owner["id"], name=owner["name"], side=owner["side"],
                               share=share, source="local", confidence="high")
        f.update(ownership_state="direct", reason="SAM and YOLO agree on the bumper label")
        layer.update(part=masks[owner["id"]], intersection=pack(damage & outline))
        repaired.add(f["id"])
    local["unassigned"] = [fid for fid in local["unassigned"] if fid not in repaired]
    return repaired


def resolve_nested_surface_marks(snapshot):
    """Break a bumper/fender tie only when both SAM outlines claim the same surface."""
    local = snapshot["local"]
    pending = [f for f in local["findings"] if f["damage_type"] in {"paint damage", "scratch"}
               and not f["assignment"]["part_id"] and f.get("reason") == COMPETING_MASKS]
    masks = snapshot.get("part_masks", {})
    if not pending or not masks:
        return set()
    sam = {e["id"]: e for e in snapshot["evidence"] if e["source_role"] == "parts_sam"}
    panels = [(p, unpack(masks[p["id"]])) for p in local["parts"] if p["id"] in masks]
    repaired = set()
    for finding in pending:
        layer = snapshot["layers"][finding["id"]]
        damage = unpack(layer["damage"])
        hits = []
        for panel, outline in panels:
            share = int(np.count_nonzero(damage & outline)) / layer["damage"]["area"]
            if share < rules.minimum_part_share:
                continue
            # Evidence links can include other labels. Use only this exact SAM prediction.
            score = max((sam[e]["full_score"] for e in panel["evidence_ids"] if e in sam
                         and part_family(sam[e]["native_class"])[0] == panel["name"]
                         and sam[e]["binary_mask"] == masks[panel["id"]]), default=None)
            hits.append((score, share, panel, outline))
        if len(hits) != 2 or {h[2]["name"] for h in hits} != {"front_bumper", "front_fender"}:
            continue
        if any(score is None or share < .70 for score, share, _, _ in hits):
            continue
        (score, share, owner, mask), (second, _, _, other) = sorted(hits, key=lambda h: -h[0])
        if score - second < .20 or np.count_nonzero(mask & other) < .90 * min(mask.sum(), other.sum()):
            continue
        if finding["damage_type"] == "scratch":
            # The 80% seam decision still comes first. Only break a tie if
            # a separate, stronger bumper confirms the fender is not bumper.
            if owner["name"] != "front_fender" or min(h[1] for h in hits) < .80:
                continue
            bumper = next(h[2] for h in hits if h[2]["name"] == "front_bumper")
            alternatives = [e for e in sam.values()
                            if part_family(e["native_class"])[0] == "front_bumper"
                            and e["full_score"] >= second + .20
                            and e["id"] in bumper["evidence_ids"]]
            if len(alternatives) != 1:
                continue
            narrow = unpack(alternatives[0]["binary_mask"])
            if (np.any(narrow & damage) or np.count_nonzero(narrow & mask) > .05 * narrow.sum()
                    or np.count_nonzero(narrow & other) < .90 * narrow.sum()):
                continue
        finding["assignment"].update(part_id=owner["id"], name=owner["name"], side=owner["side"],
                                     share=share, source="local", confidence="medium")
        finding.update(ownership_state="direct", reason="Stronger SAM prediction on nested bumper and fender masks")
        layer.update(part=masks[owner["id"]], intersection=pack(damage & mask))
        repaired.add(finding["id"])
    local["unassigned"] = [fid for fid in local["unassigned"] if fid not in repaired]
    return repaired


def resolve_lamps(snapshot):
    """Allow only a compatible lamp to win a conflict with a body panel."""
    local = snapshot["local"]
    repaired = set()
    for finding in local["findings"]:
        allowed = LIGHT_DAMAGE_PARTS.get(finding["damage_type"])
        assignment = finding["assignment"]
        if not allowed or assignment["part_id"]:
            continue
        layer = snapshot["layers"][finding["id"]]
        damage = unpack(layer["damage"])
        best = None
        for part in local["parts"]:
            if part_family(part["name"])[0] not in allowed:
                continue
            mask = snapshot.get("part_masks", {}).get(part["id"])
            if not mask:
                continue
            overlap = damage & unpack(mask)
            share = int(overlap.sum()) / layer["damage"]["area"]
            if share >= rules.minimum_part_share and (best is None or share > best[0]):
                best = share, part, mask, overlap
        if best is None:
            continue
        share, part, mask, overlap = best
        assignment.update(part_id=part["id"], name=part["name"], side=part["side"],
                          source="local", confidence="medium", share=share)
        finding.update(ownership_state="direct", reason="Strongest compatible lamp overlap")
        layer.update(part=mask, intersection=pack(overlap))
        repaired.add(finding["id"])
    if repaired:
        local["unassigned"] = [fid for fid in local["unassigned"] if fid not in repaired]
    return repaired


def vehicle_coverage(outlines):
    """Estimate vehicle coverage and fill gaps between detected panels."""
    coverage = None
    for masks in outlines.values():
        for packed in masks:
            mask = unpack(packed)
            if coverage is None:
                coverage = mask
            else:
                coverage |= mask
    if coverage is None:
        return None
    size = 2 * seam_radius(coverage.size) + 1
    closed = ndimage.minimum_filter(ndimage.maximum_filter(coverage, size=size), size=size)
    return ndimage.binary_fill_holes(coverage | closed)


def unsupported_windshield(finding):
    # "both" requires matching damage type, owners and agreement_iou in agreement_pairs.
    return (finding.get("agreement") != "both"
            and is_front_windshield(finding["assignment"]["name"]))


def filter_incompatible_parts(snapshot, parts=None, *, obsolete_links=()):
    """Remove off-car damage and incompatible part links, retaining the raw evidence."""
    local, layers = snapshot["local"], snapshot["layers"]
    if not any(f["damage_type"] in DAMAGE_PARTS or f["damage_type"] in {"dislocation", "paint damage", "missing part"}
               or (f["damage_type"] == "dent" and f["assignment"]["name"] == "hood")
               or unsupported_windshield(f) or incompatible_dent(f) or not layers[f["id"]].get("intersection") for f in local["findings"]):
        return
    parts = local["parts"] if parts is None else parts
    outlines = {p["id"]: [p["mask"]] for p in parts if p.get("mask")}
    for finding in local["findings"]:
        pid = finding["assignment"]["part_id"]
        layer = layers.get(finding["id"], {})
        if pid and layer.get("part"):
            outlines.setdefault(pid, [layer["part"]])
    raw_masks = {
        e["id"]: e["binary_mask"] for e in snapshot["evidence"]
        if e["source_role"].startswith("parts_")
    }
    for part in parts:
        if part["id"] not in outlines:
            outlines[part["id"]] = [raw_masks[eid] for eid in part["evidence_ids"] if eid in raw_masks]
    vehicle = None
    if any(not layers[f["id"]].get("intersection") for f in local["findings"]):
        vehicle = vehicle_coverage(outlines)

    removed = dict(obsolete_links)
    # Reject the whole vacancy before stripping owner IDs. A second link
    # to the same component must not bring the identical mask back.
    bumpers = {p["id"] for p in parts if p["name"] in BUMPERS and outlines.get(p["id"])}
    bumper_defects = {
        f.get("defect_id") or f["id"] for f in local["findings"]
        if f["damage_type"] == "missing part" and f["assignment"]["part_id"] in bumpers
        and f["assignment"]["name"] in BUMPERS
    }
    hood_conflicts = visible_hood_conflicts(snapshot)
    for f in local["findings"]:
        if f["damage_type"] == "missing part" and (f.get("defect_id") or f["id"]) in bumper_defects:
            removed[f["id"]] = "Visible bumper contradicts missing bumper"
        elif f["id"] in hood_conflicts:
            removed[f["id"]] = ("Dent on raised hood" if f["damage_type"] == "dent"
                                else HOOD_CONFLICT)
    removed.update(dict.fromkeys(weak_headlight_links(snapshot, parts), WEAK_HEADLIGHT_LINK))
    for finding in local["findings"]:
        fid, damage_type = finding["id"], finding["damage_type"]
        layer = layers[fid]
        if vehicle is not None and not layer.get("intersection"):
            if not np.any(vehicle & unpack(layer["damage"])):
                removed[fid] = OUTSIDE_VEHICLE
                continue
        name = finding["assignment"]["name"]
        family = part_family(name)[0] if name else None
        if damage_type == "broken lamp" and family is None:
            removed[fid] = "No compatible lamp with sufficient mask overlap"
            continue
        if damage_type == "dislocation" and family in WHEEL_PARTS:
            removed[fid] = "Wheel and tire masks cannot own dislocation findings"
            continue
        # Nearby seam evidence can implicate a hood or fender without moving the glass.
        # An explicit dislocation with direct ownership can still belong to a windshield.
        if (damage_type == "dislocation" and family in WINDSHIELD_PARTS
                and finding.get("ownership_state") != "direct"):
            removed[fid] = "Windshield dislocation requires direct evidence on the windshield"
            continue
        if incompatible_dent(finding):
            removed[fid] = DENT_CONFLICT
            continue
        if unsupported_windshield(finding):
            removed[fid] = "Front windshield damage requires SAM and Swin-L agreement"
            continue
        allowed = DAMAGE_PARTS.get(damage_type)
        paint_damage = damage_type == "paint damage"
        if not allowed and not paint_damage:
            continue
        if family is not None:
            if paint_damage_on_unpainted_part(finding):
                removed[fid] = "Paint damage is incompatible with the assigned part"
            elif allowed is not None and family not in allowed:
                removed[fid] = "Damage label incompatible with the assigned part"
            continue
        # An ambiguous assignment can still clearly sit on a bumper or plate.
        # Preserve unassigned findings when the available masks leave ownership uncertain.
        damage = unpack(layers[fid]["damage"])
        area = int(damage.sum())
        support = {True: 0.0, False: 0.0}
        for part in parts:
            masks = outlines[part["id"]]
            candidate = part_family(part["name"])[0]
            compatible = candidate not in UNPAINTED_PARTS if paint_damage else candidate in allowed
            if area:
                share = max((int((damage & unpack(m)).sum()) / area for m in masks), default=0)
                support[compatible] = max(support[compatible], share)
        if support[False] >= 0.5 and support[True] < rules.minimum_part_share:
            removed[fid] = (
                "Paint damage falls on unpainted parts without enough overlap with a painted panel"
                if paint_damage else "Damage falls on an incompatible part without support from the required part"
            )

    remove_links(snapshot, removed)


def mask_only_vacancies(snapshot):
    # Keep ownership internally for hood and off-car checks. An empty space
    # identifies no component, even when it overlaps a detected lamp or panel.
    local = snapshot["local"]
    changed = set()
    seen = set()
    duplicates = {}
    for finding in local["findings"]:
        if finding["damage_type"] != "missing part":
            continue
        fid = finding["id"]
        defect = finding.get("defect_id") or fid
        if defect in seen:
            duplicates[fid] = "Same vacancy already displayed"
            continue
        seen.add(defect)
        finding["assignment"].update(part_id=None, name=None, side="unknown", source="unassigned",
                                     confidence="unknown", share=None)
        finding.update(ownership_state="uncertain_vehicle", reason="Missing part mask only")
        snapshot["layers"][fid].update(part=None, intersection=None)
        if fid not in local["unassigned"]:
            local["unassigned"].append(fid)
        changed.add(fid)
    remove_links(snapshot, duplicates)
    if seen:
        snapshot["missing"] = assessments(local["findings"], snapshot["layers"])
    return changed



def provisional_owners(snapshot):
    """Last report step only. Preserve raw ownership and all existing multi-part links."""
    local = snapshot["local"]
    pending = [f for f in local["findings"] if not f["assignment"]["part_id"]
               and f["damage_type"] != "missing part"]
    if not pending:
        return set()
    masks = snapshot.get("part_masks", {})
    parts = {p["id"]: p for p in local["parts"] if p["id"] in masks}
    if not parts:
        return set()
    outlines = {pid: unpack(masks[pid]) for pid in parts}
    evidence = {e["id"]: e for e in snapshot["evidence"] if e["source_role"].startswith("parts_")}
    support = {}
    for pid, part in parts.items():
        rows = [evidence[eid] for eid in part["evidence_ids"] if eid in evidence
                and part_family(evidence[eid]["native_class"])[0] == part["name"]]
        support[pid] = (len({e["source_role"] for e in rows}),
                        max((e["full_score"] for e in rows), default=0))
    glass = [outlines[k] for k, p in parts.items() if is_front_windshield(p["name"])]
    raised = {k for k,p in parts.items() if p["name"] == "hood" and raised_hood(outlines[k], glass)}
    changed = set()
    for f in pending:
        fid, kind = f["id"], f["damage_type"]
        layer = snapshot["layers"][fid]
        damage = unpack(layer["damage"])
        x, y, w, h = layer["damage"]["box"]
        crop = np.s_[y:y+h, x:x+w]
        marked = damage[crop]
        radius = seam_radius(damage.size)
        near = np.s_[max(0, y-radius):y+h+radius, max(0, x-radius):x+w+radius]
        distance = None
        ranked = []
        for pid, p in parts.items():
            name = p["name"]
            if kind in DAMAGE_PARTS and name not in DAMAGE_PARTS[kind]:
                continue
            if kind == "flat tire" and name not in WHEEL_PARTS:
                continue
            if kind == "dent" and (name in DENT_EXCLUSIONS or pid in raised):
                continue
            if kind == "paint damage" and name in UNPAINTED_PARTS:
                continue
            if kind == "dislocation" and name in WHEEL_PARTS | WINDSHIELD_PARTS:
                continue
            if agreement_family(name) and f.get("agreement") != "both":
                continue
            hits = int(np.count_nonzero(marked & outlines[pid][crop]))
            gap = 0.0
            if not hits:
                nearby = outlines[pid][near]
                if not nearby.any():
                    continue
                if distance is None:
                    distance = ndimage.distance_transform_edt(~damage[near])
                gap = float(distance[nearby].min())
                if gap > radius:
                    continue
            # Direct coverage wins. At a segmentation gap take the nearest valid edge.
            ranked.append((hits, -gap, *support[pid], -masks[pid]["area"], pid))
        if not ranked:
            continue
        ranked.sort(reverse=True)
        hits, *_, pid = ranked[0]
        winner = parts[pid]
        f["assignment"].update(part_id=pid, name=winner["name"], side=winner["side"],
                               confidence="low", source="local", share=hits/layer["damage"]["area"])
        f.update(ownership_state="provisional", reason=("Provisional part from mask overlap" if hits else "Provisional part from nearby edge"),
                 candidate_part_ids=[r[-1] for r in ranked])
        layer.update(part=masks[pid], intersection=pack(damage & outlines[pid]) if hits else None)
        changed.add(fid)
    local["unassigned"] = [fid for fid in local["unassigned"] if fid not in changed]
    return changed


def read_report(snapshot_json):
    """Keep original assignment evidence for replay, filter each reported owner separately."""
    snapshot, changed = read_snapshot(snapshot_json)
    removed = {
        f["id"]: "Light or front windshield damage requires SAM and Swin-L agreement"
        for f in snapshot["local"]["findings"]
        if f.get("agreement") != "both" and agreement_family(f["assignment"]["name"])
    }
    remove_links(snapshot, removed)
    rejected = vacancy_remainders(snapshot, HOOD_CONFLICT)
    remove_links(snapshot, rejected)
    changed.update(provisional_owners(snapshot))
    snapshot["missing"] = assessments(snapshot["local"]["findings"], snapshot["layers"])
    return snapshot, changed & snapshot["layers"].keys()


def remove_links(snapshot, removed):
    if not removed:
        return
    local, layers = snapshot["local"], snapshot["layers"]
    for fid in removed:
        del layers[fid]
    retain_findings(local, layers)
    snapshot["missing"] = [row for row in snapshot["missing"] if row["finding_id"] not in removed]
    for row in snapshot["disposition"]:
        rejected = [fid for fid in row["links"] if fid in removed]
        if rejected:
            row["links"] = [fid for fid in row["links"] if fid not in removed]
            if not row["links"]:
                reason = removed[rejected[0]]
                row.update(state="outside_vehicle" if reason == OUTSIDE_VEHICLE else "suppressed", reason=reason)
    local["exclusions"] = [row for row in snapshot["disposition"] if row["state"] == "outside_vehicle"]
