import numpy as np
from .policy import rules

from serein.matching.edges import front_seam_owners, supported_edge
from serein.matching.parts import compatible_side

BUMPERS = {"front_bumper", "rear_bumper"}
BUMPER_OWNER = "Overlapping masks identify the same bumper"
DOOR_FAMILIES = {"front_door", "rear_door"}
DOOR_LABEL_EVIDENCE = "SAM and YOLO agree on the door label"
COMPETING_MASKS = "Competing part masks overlap this damage"


def duplicate_door_owner(overlaps, part_masks):
    """Choose a door only when two near-identical outlines compete and its label is corroborated."""
    if len(overlaps) != 2 or {part.get("name") for part, _, _ in overlaps} != DOOR_FAMILIES:
        return None
    if any(share < rules.duplicate_door_share for _, _, share in overlaps):
        return None
    first, second = (row[0] for row in overlaps)
    if not compatible_side(first["side"], second["side"]):
        return None
    supported = [row for row in overlaps if row[0].get("label_corroborated")]
    if len(supported) != 1:
        return None
    a, b = (part_masks[part["id"]] for part in (first, second))
    if np.count_nonzero(a & b) < rules.duplicate_door_iou * np.count_nonzero(a | b):
        return None
    return supported[0]


def direct_portions(mask, parts, threshold=rules.minimum_part_share):
    """Use the full area of this connected defect as the denominator."""
    area = int(mask.sum())
    if not area:
        return [], "empty component"
    overlaps = []
    for part, part_mask in parts:
        pixels = mask & part_mask
        share = int(pixels.sum()) / area
        if share >= threshold:
            overlaps.append((part, pixels, share))
    if not overlaps:
        return [], "No sufficiently supported part overlap"
    if len(overlaps) == 1:
        return overlaps, None
    # Collapse duplicate instances of the same panel for ownership only.
    # Never use a coincident defect alone as proof of duplicate outlines.
    outlines = {p["id"]: m for p, m in parts}
    unique = []
    for row in sorted(
        overlaps,
        key=lambda r: (bool(r[0].get("label_corroborated")), r[2], r[0].get("score", 0)),
        reverse=True,
    ):
        p = row[0]
        for q, _, _ in unique:
            if not p.get("name") or p["name"] != q.get("name") or p.get("side") != q.get("side"):
                continue
            a, b = outlines[p["id"]], outlines[q["id"]]
            if np.count_nonzero(a & b) >= 0.90 * np.count_nonzero(a | b):
                break
        else:
            unique.append(row)
    keep = {p["id"] for p, _, _ in unique}
    overlaps = [row for row in overlaps if row[0]["id"] in keep]
    if len(overlaps) == 1:
        return overlaps, None
    counts = np.zeros(mask.shape, dtype=np.uint16)
    for _, pixels, _ in overlaps:
        counts += pixels
    direct = [
        (part, pixels, share)
        for part, pixels, share in overlaps
        if np.count_nonzero(pixels & (counts == 1)) / area >= threshold
    ]
    if len(direct) == 1:
        # Nested masks are common at bumper and lamp boundaries. A contender
        # without enough pixels of its own does not establish a second owner.
        return direct, None
    if not direct:
        # One vehicle has one bumper at each end, even when its outlines differ.
        names = {part.get("name") for part, _, _ in overlaps}
        if len(names) == 1 and names <= BUMPERS:
            best = max(overlaps, key=lambda row: (row[2], row[0].get("score", 0)))
            if best[2] >= 0.5:
                return [best], BUMPER_OWNER
        door = duplicate_door_owner(overlaps, {part["id"]: outline for part, outline in parts})
        if door:
            return [door], DOOR_LABEL_EVIDENCE
    # A narrow shared border need not erase the exclusive evidence on both
    # panels. Preserve true intersections, including the shared pixels.
    shared = np.count_nonzero(counts > 1) / area
    if not direct or shared > 0.12 or (shared and len(direct) != len(overlaps)):
        return [], COMPETING_MASKS
    # Two conflicting labels on almost the same outline are not a seam.
    if len(direct) > 1 and any(
        np.count_nonzero(outlines[p["id"]] & outlines[q["id"]])
        >= rules.duplicate_door_iou * np.count_nonzero(outlines[p["id"]] | outlines[q["id"]])
        for index, (p, _, _) in enumerate(direct)
        for q, _, _ in direct[index + 1 :]
    ):
        return [], COMPETING_MASKS
    return direct, None


def assign(mask, parts, threshold=rules.minimum_part_share, *, verified_background=None, damage_type=None):
    direct, reason = direct_portions(mask, parts, threshold)
    if direct:
        return [(part, portion, share, "direct", reason) for part, portion, share in direct]
    if reason == "No sufficiently supported part overlap":
        edge = supported_edge(mask, parts)
        if edge is not None:
            part, pixels, share = edge
            return [
                (
                    part,
                    pixels,
                    share,
                    "edge_supported",
                    "Continuous mark at locally supported panel edge",
                )
            ]
        if damage_type == "scratch" and not verified_background:
            seam = front_seam_owners(mask, parts)
            if seam:
                return [
                    (part, pixels, share, "edge_supported", "Nearby panel at shared scratch boundary")
                    for part, pixels, share in seam
                ]
        if verified_background:
            return [(None, mask, None, "outside_vehicle", verified_background)]
    # A failed overlap alone cannot establish that the damage is outside the car.
    return [(None, mask, None, "uncertain_vehicle", reason)]
