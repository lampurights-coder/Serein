"""Read compatibility for historical snapshots with competing door masks."""
from serein.matching.assignment import COMPETING_MASKS, DOOR_FAMILIES, DOOR_LABEL_EVIDENCE, assign
from serein.matching.evidence import observations, pack, unpack
from serein.matching.findings import build_findings
from serein.matching.geometry import Transform
from serein.matching.joints import proposals
from serein.matching.missing import assessments

from serein.matching.parts import compatible_side, fuse_links, part_family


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
        owners = assign(damage,door_masks,threshold=.15)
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
