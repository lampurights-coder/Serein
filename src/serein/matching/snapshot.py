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

from serein.matching.parts import fuse_links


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
    return snapshot, changed
