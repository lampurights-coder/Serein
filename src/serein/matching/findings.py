from collections import defaultdict

import numpy as np
from scipy import ndimage
from scipy.optimize import linear_sum_assignment

from serein.matching.assignment import BUMPERS, DENT_EXCLUSIONS, DENT_CENTER_OWNER, DOOR_FAMILIES, assign
from serein.matching.evidence import pack, unpack
from serein.matching.parts import compatible_side, part_family

from .policy import labels as taxonomy, rules


def normalized(label, owners):
    label = taxonomy.damage_aliases.get(label.casefold(), label.casefold())
    if label in {"broken lamp", "broken headlight"} and owners:
        families = {part_family(part["name"])[0] for part in owners}
        if families == {"tail_light"}:
            return "broken taillight"
        if families == {"headlight"}:
            return "broken headlight"
    return label


def agreement_pairs(observations):
    """Pair same-type, same-panel components at maximum total IoU."""
    buckets = defaultdict(lambda: [[], []])
    for i, row in enumerate(observations):
        key = row["label"], tuple(ai[0]["id"] if ai[0] else None for ai in row["assignments"])
        buckets[key][0 if row["source_role"] == "damage_sam" else 1].append(i)
    pairs, ambiguous = {}, set()
    for left, right in buckets.values():
        if not left or not right:
            continue
        scores = np.zeros((len(left), len(right)), dtype=float)
        for r, i in enumerate(left):
            for c, j in enumerate(right):
                a, b = observations[i]["mask"], observations[j]["mask"]
                intersection = int((a & b).sum())
                if intersection:
                    iou = intersection / (int(a.sum()) + int(b.sum()) - intersection)
                    if iou >= rules.agreement_iou:
                        scores[r, c] = iou
        for r, c in zip(*linear_sum_assignment(scores, maximize=True)):
            if scores[r, c] and (
                np.count_nonzero(scores[r, :]) > 1 or np.count_nonzero(scores[:, c]) > 1
            ):
                ambiguous.add(left[r])
                ambiguous.add(right[c])
            elif scores[r, c]:
                pairs[left[r]] = right[c]
    return pairs, ambiguous


def consolidate(components):
    """Group near-identical same-model observations before cross-model pairing."""
    groups = defaultdict(list)
    kept = []
    for row in sorted(components, key=lambda item: -item["score"]):
        owners = tuple(a[0]["id"] if a[0] else None for a in row["assignments"])
        candidates = groups[row["source_role"], row["label"], owners]
        area = int(row["mask"].sum())
        for other in candidates:
            if min(area, other["area"]) < 0.80 * max(area, other["area"]):
                continue
            hit = np.count_nonzero(row["mask"] & other["mask"])
            if hit >= 0.80 * (area + other["area"] - hit):
                other["duplicates"].append(row)
                break
        else:
            row.update(area=area, duplicates=[])
            candidates.append(row)
            kept.append(row)
    return sorted(kept, key=lambda item: item["order"])


def part_confidence(part, share, state, owners):
    if not part:
        return "unknown"
    if state != "direct" or share < 0.5 or len(owners) > 1:
        return "medium"
    if part.get("contested_names") and not part.get("label_corroborated"):
        return "medium"
    if share < 0.75 and not part.get("label_corroborated"):
        return "medium"
    return "high"


def dent_panels(panels):
    """Remove duplicate outlines before counting exclusive pixels on each side of a seam."""
    supported = [(p, m) for p, m in panels if p.get("label_corroborated")]
    excluded = set()
    for part, mask in panels:
        if part.get("label_corroborated"):
            continue
        name = part["name"]
        if name in DOOR_FAMILIES:
            for other, outline in supported:
                if {name, other["name"]} != DOOR_FAMILIES:
                    continue
                if not compatible_side(part["side"], other["side"]):
                    continue
                if np.count_nonzero(mask & outline) >= rules.duplicate_door_iou * np.count_nonzero(mask | outline):
                    excluded.add(part["id"])
        elif name in BUMPERS:
            # A broad bumper prediction can swallow a whole adjacent body panel.
            # Require independent agreement on both smaller outlines.
            neighbor = "rear_quarter_panel" if name == "rear_bumper" else "front_fender"
            covered = {
                other["name"] for other, outline in supported
                if other["name"] in {name, neighbor}
                and np.count_nonzero(mask & outline) >= 0.90 * np.count_nonzero(outline)
            }
            if covered == {name, neighbor}:
                excluded.add(part["id"])
    return [(part, mask) for part, mask in panels if part["id"] not in excluded]


def build_findings(evidence, parts, *, threshold=rules.minimum_part_share, duplicate_parts=(), damage_threshold=None):
    components = []
    suppressed = []
    part_masks = [(p, unpack(p["mask"])) for p in parts]
    physical_panels = [(p, m) for p, m in part_masks if p["id"] not in duplicate_parts]
    dent_masks = dent_panels(physical_panels)
    # A missing-part mask can cover empty space beside a visible quarter panel.
    # Preserve its original ownership checks until the absent component is identified.
    compatible = [(p, m) for p, m in dent_masks if p["name"] not in DENT_EXCLUSIONS]
    excluded = [m for p, m in dent_masks if p["name"] in DENT_EXCLUSIONS]

    def masks_for(label, mask):
        if label.casefold() == "dent":
            # A small lamp inside a wider body mask can win on centroid alone.
            # Use the same candidates for model pairing and final ownership.
            # Keep glass-only hits in the normal rejection path, never snap
            # them to a nearby panel on the strength of a sliver.
            area = np.count_nonzero(mask)
            if (any(np.count_nonzero(mask & m) >= threshold * area for m in excluded)
                    and any(np.count_nonzero(mask & m) > .5 * area for _, m in compatible)):
                return compatible
            return dent_masks
        return part_masks if label.casefold() == "missing part" else physical_panels

    # Compare connected components before panel ownership. Being inside
    # a large mask is not independent support for a second tiny defect.
    candidates = []
    for row in evidence:
        if row["source_role"] not in {"damage_sam", "swin"}:
            continue
        mask = unpack(row["binary_mask"])
        labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=bool))
        sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
        largest = int(sizes.max()) if count else 0
        limit = max(1, round(12 * mask.size / (1024 * 768)))
        for index in range(1, count + 1):
            area = int(sizes[index - 1])
            tiny = (
                count > 1
                and area <= limit
                and area * 100 <= largest
                and "scratch" not in row["native_class"].casefold()
            )
            candidates.append((row, index, labels == index, area, tiny))
    for row, index, component, area, tiny in candidates:
        if tiny and not any(
            peer["source_role"] != row["source_role"]
            and min(area, size) >= 0.30 * max(area, size)
            and (1 + rules.agreement_iou) * np.count_nonzero(component & region)
            >= rules.agreement_iou * (area + size)
            for peer, _, region, size, _ in candidates
        ):
            suppressed.append(
                dict(
                    evidence_id=row["id"],
                    component_index=index,
                    links=[],
                    state="suppressed",
                    reason="Tiny isolated fragment of a larger detection",
                    pixel_count=area,
                )
            )
            continue
        owners = assign(component, masks_for(row["native_class"], component), threshold)
        label = normalized(row["native_class"], [a[0] for a in owners if a[0]])
        components.append(
            dict(
                order=len(components),
                score=row.get("full_score", 0),
                evidence_id=row["id"],
                source_role=row["source_role"],
                component_index=index,
                mask=component,
                label=label,
                assignments=owners,
            )
        )
    components = consolidate(components)
    pairs, ambiguous = agreement_pairs(components)
    disposition, findings, layers = suppressed, [], {}
    for i, row in enumerate(components):
        if i in pairs.values():
            continue
        members = [row, components[pairs[i]]] if i in pairs else [row]
        mask = np.logical_or.reduce([m["mask"] for m in members])
        origin = f"D{i+1}"
        ids = []
        originals = [source for m in members for source in [m, *m["duplicates"]]]
        source_ids = sorted({m["evidence_id"] for m in originals})
        agreement = (
            "both"
            if len(members) == 2
            else ("sam_only" if row["source_role"] == "damage_sam" else "swin_only")
        )
        frame = (mask.shape[1], mask.shape[0])
        owners = assign(mask, masks_for(row["label"], mask), threshold, damage_type=row["label"])
        if (damage_threshold is not None and row["label"] == "scratch"
                and all(m["score"] < damage_threshold for m in members)
                and owners[0][3] != "seam_supported"):
            for member in originals:
                disposition.append(dict(evidence_id=member["evidence_id"],
                    component_index=member["component_index"], links=[], state="suppressed",
                    reason="Below scratch confidence without a supported seam", pixel_count=int(member["mask"].sum())))
            continue
        for part, portion, share, state, reason in owners:
            fid = f"F{len(findings)+1}"
            ids.append(fid)
            assignment = {
                "part_id": part["id"] if part else None,
                "name": part["name"] if part else None,
                "side": part["side"] if part else "unknown",
                "source": "local" if part else "unassigned",
                "confidence": (
                    "medium" if reason == DENT_CENTER_OWNER else part_confidence(part, share, state, owners)
                ),
                "share": share,
            }
            inferred_dislocation = state in {"seam_supported", "seam_unresolved"}
            findings.append(
                dict(
                    id=fid,
                    defect_id=origin,
                    evidence_ids=source_ids,
                    damage_type="dislocation" if inferred_dislocation else row["label"],
                    agreement=agreement,
                    assignment=assignment,
                    damage_confidence="high" if agreement == "both" and not inferred_dislocation else "medium",
                    joint_id=None,
                    review="proposed",
                    reason=("Multiple possible source matches" if i in ambiguous else reason),
                    ownership_state=(
                        "edge_supported" if state == "seam_supported"
                        else "uncertain_vehicle" if state == "seam_unresolved"
                        else state
                    ),
                )
            )
            layers[fid] = {
                "damage": pack(mask, frame=frame),
                "part": part["mask"] if part else None,
                "intersection": pack(portion, frame=frame) if part and portion.any() else None,
            }
        for member in originals:
            disposition.append(
                dict(
                    evidence_id=member["evidence_id"],
                    component_index=member["component_index"],
                    links=ids,
                    state="linked",
                    reason="Connected damage observation",
                )
            )
    resolve_panel_scratches(findings, layers, evidence, damage_threshold)
    return findings, layers, disposition


# A scratch crossing a seam needs substantial independent support on both
# panels. Keep proximity-only links, weak seam detections and native
# dislocations on their existing path.
BODY_PANELS = BUMPERS | DOOR_FAMILIES | {
    "front_fender", "rear_quarter_panel", "hood", "trunk_lid", "roof", "rocker_panel",
}


def resolve_panel_scratches(findings, layers, evidence, damage_threshold):
    """Reclassify one connected scratch without splitting its mask or defect ID."""
    by_defect = defaultdict(list)
    for row in findings:
        if row.get("damage_type") == "dislocation" and row.get("ownership_state") == "edge_supported":
            by_defect[row["defect_id"]].append(row)
    changed = set()
    sources = {e["id"]: e for e in evidence}
    for rows in by_defect.values():
        if len(rows) != 2:
            continue
        panels = {part_family(r["assignment"]["name"])[0] for r in rows}
        if len(panels) != 2 or not panels <= BODY_PANELS:
            continue
        observations = [sources.get(eid) for eid in rows[0]["evidence_ids"]]
        if not observations or any(not e or normalized(e["native_class"], []) != "scratch" for e in observations):
            continue
        if damage_threshold is not None and max(e["full_score"] for e in observations) < damage_threshold:
            continue
        first, second = (layers[r["id"]] for r in rows)
        a, b = first["intersection"], second["intersection"]
        area = first["damage"]["area"]
        if not a or not b or not area or first["damage"] != second["damage"]:
            continue
        shared = int(np.count_nonzero(unpack(a) & unpack(b)))
        # Count shared pixels just once and never as support for a second owner.
        if min(a["area"], b["area"]) - shared < 0.25 * area:
            continue
        if a["area"] + b["area"] - shared <= 0.80 * area:
            continue
        for row in rows:
            row.update(damage_type="scratch", ownership_state="direct",
                       damage_confidence="high" if row["agreement"] == "both" else "medium",
                       reason="Two panels cover more than 80% of this scratch")
            changed.add(row["id"])
    return changed
