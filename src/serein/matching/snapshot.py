from .policy import rules
from .saved_doors import repair_saved_doors as repair_saved_doors
from .saved_trunk import repair_saved_trunk
from dataclasses import asdict
import io
import json
from math import ceil, sqrt

from PIL import Image

from serein.matching.assignment import BUMPERS, COMPETING_MASKS, BUMPER_OWNER
from serein.matching.evidence import observations, pack, unpack
from serein.matching.findings import build_findings
from serein.matching.geometry import Transform
from serein.matching.joints import proposals
from serein.matching.missing import assessments

from serein.matching.parts import fuse_links, part_family


def build(image, capture, original, angle, family=None):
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
    findings, layers, disposition = build_findings(evidence, parts)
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
        joints=proposals(parts),
        notes=[],
        review_queue=[],
        exclusions=[d for d in disposition if d["state"] == "outside_vehicle"],
        unassigned=[r["id"] for r in findings if r["assignment"]["part_id"] is None],
    )
    upright = io.BytesIO()
    image.save(upright, format="PNG")
    snapshot = dict(
        local=local,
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
    filter_incompatible_parts(snapshot, parts)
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


def read_snapshot(snapshot_json):
    snapshot = json.loads(snapshot_json)
    suppress_dots(snapshot)
    changed = set() if snapshot.get("matching_version", 0) >= 3 else repair_saved_doors(snapshot)
    changed.update(repair_saved_bumpers(snapshot))
    if snapshot.get("matching_version", 0) < 5:
        changed.update(repair_saved_trunk(snapshot))
    filter_incompatible_parts(snapshot)
    return snapshot, changed & snapshot["layers"].keys()

WHEEL_PARTS = {"wheel", "front_wheel", "rear_wheel", "tire", "tyre", "front_tire", "rear_tire", "front_tyre", "rear_tyre", "rim"}
WINDSHIELD_PARTS = {
    "front_windshield", "rear_windshield", "back_windshield", "windshield",
    "front_windscreen", "rear_windscreen", "windscreen",
}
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


def filter_incompatible_parts(snapshot, parts=None):
    """Remove anatomically incompatible links while retaining the raw evidence."""
    local, layers = snapshot["local"], snapshot["layers"]
    if not any(f["damage_type"] in DAMAGE_PARTS or f["damage_type"] == "dislocation"
               for f in local["findings"]):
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
    removed = {}
    for finding in local["findings"]:
        fid, damage_type = finding["id"], finding["damage_type"]
        name = finding["assignment"]["name"]
        family = part_family(name)[0] if name else None
        if damage_type == "dislocation" and family in WHEEL_PARTS:
            removed[fid] = "Wheel and tire masks cannot own dislocation findings"
            continue
        # Nearby seam evidence can implicate a hood or fender without moving the glass.
        # An explicit dislocation with direct ownership can still belong to a windshield.
        if (damage_type == "dislocation" and family in WINDSHIELD_PARTS
                and finding.get("ownership_state") != "direct"):
            removed[fid] = "Windshield dislocation requires direct evidence on the windshield"
            continue
        allowed = DAMAGE_PARTS.get(damage_type)
        if not allowed:
            continue
        if family is not None:
            if family not in allowed:
                removed[fid] = "Damage label incompatible with the assigned part"
            continue
        # An ambiguous assignment can still clearly sit on a bumper or plate.
        # Preserve unassigned findings when the available masks leave ownership uncertain.
        damage = unpack(layers[fid]["damage"])
        area = int(damage.sum())
        support = {True: 0.0, False: 0.0}
        for part in parts:
            masks = outlines.get(part["id"])
            if masks is None:
                masks = [raw_masks[eid] for eid in part["evidence_ids"] if eid in raw_masks]
            compatible = part_family(part["name"])[0] in allowed
            if area:
                share = max((int((damage & unpack(m)).sum()) / area for m in masks), default=0)
                support[compatible] = max(support[compatible], share)
        if support[False] >= 0.5 and support[True] < rules.minimum_part_share:
            removed[fid] = "Damage falls on an incompatible part without support from the required part"

    if not removed:
        return
    for fid in removed:
        del layers[fid]
    retain_findings(local, layers)
    snapshot["missing"] = [row for row in snapshot["missing"] if row["finding_id"] not in removed]
    for row in snapshot["disposition"]:
        rejected = [fid for fid in row["links"] if fid in removed]
        if rejected:
            row["links"] = [fid for fid in row["links"] if fid not in removed]
            if not row["links"]:
                row.update(state="suppressed", reason=removed[rejected[0]])
