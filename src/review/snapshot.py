from dataclasses import asdict
import io
import json

from PIL import Image

from .assignment import COMPETING_MASKS, DOOR_FAMILIES, DOOR_LABEL_EVIDENCE, assign
from .evidence import observations, pack, unpack
from .findings import build_findings
from .geometry import Transform
from .joints import proposals
from .missing import assessments

from .parts import compatible_side, fuse_links, part_family


def build(image, capture, original, angle, family=None):
    """Build immutable review evidence from the outputs of one local pass."""
    raw_parts, fused, damage = capture
    evidence = []
    for role, items in raw_parts.items():
        evidence.extend(observations(role,[(name,score,mask,(0,0)) for _,name,score,mask in items],image.size))
    for role, items in damage.items():
        evidence.extend(observations(role,[(r["damage"],r.get("_review_score",r["score"]),mask,r["box_xywh"][:2])
                                            for r,mask in items],image.size))
    parts = fuse_links(fused,evidence,image.size,family)
    findings, layers, disposition = build_findings(evidence,parts)
    for row in evidence:
        if row["source_role"].startswith("parts_"):
            links = [p["id"] for p in parts if row["id"] in p["evidence_ids"]]
            disposition.append(dict(evidence_id=row["id"],component_index=0,links=links,
                                    state="linked" if links else "suppressed",
                                    reason="Existing parts fusion retained" if links else "Not retained by existing parts fusion"))
    with Image.open(io.BytesIO(original),formats=("PNG","JPEG","WEBP")) as src:
        exif = src.getexif().get(274,1)
        transform = Transform(src.size,image.size,exif if exif in range(1,9) else 1,angle)
    protected = {p["id"] for p in parts if p.get("label_corroborated")}
    local = dict(parts=[{k:p[k] for k in ("id","name","side","evidence_ids")} for p in parts],
                 findings=findings,joints=proposals(parts),notes=[],review_queue=[],
                 exclusions=[d for d in disposition if d["state"] == "outside_vehicle"],
                 unassigned=[r["id"] for r in findings if r["assignment"]["part_id"] is None])
    upright = io.BytesIO()
    image.save(upright,format="PNG")
    return dict(local=local,layers=layers,evidence=evidence,disposition=disposition,
                transform=asdict(transform),missing=assessments(findings,layers),
                contested_parts={p["id"]:p["contested_names"] for p in parts if p["contested_names"] and p["id"] not in protected}, matching_version=4), upright.getvalue()

def repair_saved_doors(snapshot):
    """Resolve old unassigned findings from saved SAM and YOLO evidence."""
    local = snapshot["local"]
    unresolved = [f for f in local["findings"]
                  if f["assignment"]["part_id"] is None and f["reason"]==COMPETING_MASKS]
    doors = [part for part in local["parts"] if part["name"] in DOOR_FAMILIES]
    if not unresolved or {p["name"] for p in doors}!=DOOR_FAMILIES:
        return set()

    evidence = [e for e in snapshot["evidence"] if e["source_role"].startswith("parts_")]
    by_id = {e["id"]:e for e in evidence}
    reconstructed = []
    summaries = []
    for part in doors:
        candidates = []
        for eid in part["evidence_ids"]:
            observation = by_id.get(eid)
            if observation is None:
                continue
            name,side = part_family(observation["native_class"])
            if name==part["name"] and compatible_side(side,part["side"]):
                candidates.append(observation)
        if not candidates:
            continue
        # The saved fusion keeps SAM's mask for a SAM part. Use its
        # same-label observation when reconstructing the old outline.
        best = max(candidates,key=lambda row:(row["source_role"]=="parts_sam",row["full_score"]))
        label = part["name"]
        if part["side"] in {"left","right"}:
            label = part["side"] + " " + label
        reconstructed.append((best["source_role"],label,best["full_score"],unpack(best["binary_mask"])))
        summaries.append(part)

    if len(reconstructed)<2:
        return set()
    frame = snapshot["transform"]["working"]
    geometry = fuse_links(reconstructed,evidence,frame)
    door_masks = [(part | {"id":summary["id"]},raw[3])
                  for part,summary,raw in zip(geometry,summaries,reconstructed)]
    repaired = set()
    for finding in unresolved:
        layers = snapshot["layers"][finding["id"]]
        damage = unpack(layers["damage"])
        # Old reports only saved raw observations. Do not ignore a third
        # competing panel (for example glass nested in both door masks).
        if any(part_family(e["native_class"])[0] not in DOOR_FAMILIES and
               (unpack(e["binary_mask"]) & damage).sum() >= .15*damage.sum()
               for e in evidence):
            continue
        owners = assign(damage,door_masks)
        if len(owners)!=1:
            continue
        part,portion,share,state,reason = owners[0]
        if reason!=DOOR_LABEL_EVIDENCE:
            continue
        finding["assignment"].update(part_id=part["id"],name=part["name"],side=part["side"],
                                     source="local",confidence="high",share=share)
        finding.update(ownership_state=state,reason=reason)
        layers.update(part=part["mask"],intersection=pack(portion,frame=frame))
        snapshot.get("contested_parts",{}).pop(part["id"],None)
        repaired.add(finding["id"])
    if repaired:
        local["unassigned"] = [fid for fid in local["unassigned"] if fid not in repaired]
    return repaired


def read_snapshot(snapshot_json):
    snapshot = json.loads(snapshot_json)
    changed = set() if snapshot.get("matching_version",0)>=3 else repair_saved_doors(snapshot)
    return snapshot,changed
