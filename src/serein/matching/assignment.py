import numpy as np
from scipy import ndimage
from .policy import rules

from serein.matching.edges import seam_owners, supported_edge
from serein.matching.parts import compatible_side

WHEEL_PARTS = {"wheel", "front_wheel", "rear_wheel", "tire", "tyre", "front_tire", "rear_tire", "front_tyre", "rear_tyre", "rim"}
WINDSHIELD_PARTS = {
    "front_windshield", "rear_windshield", "back_windshield", "windshield",
    "front_windscreen", "rear_windscreen", "windscreen",
}
DENT_EXCLUSIONS = WINDSHIELD_PARTS | {
    "headlight", "headlamp", "head_light", "head_lamp",
    "front_windshield_glass", "rear_windshield_glass", "back_windshield_glass",
}
BUMPERS = {"front_bumper", "rear_bumper"}
BUMPER_OWNER = "Overlapping masks identify the same bumper"
DOOR_FAMILIES = {"front_door", "rear_door"}
DOOR_LABEL_EVIDENCE = "SAM and YOLO agree on the door label"
FENDER_FAMILIES = {"front_fender", "rear_quarter_panel"}
FENDER_EVIDENCE = "SAM and YOLO agree on the panel above the wheel"
REAR_PANEL_FAMILIES = {"rear_quarter_panel", "trunk_lid"}
REAR_PANEL_EVIDENCE = "SAM and YOLO agree on the rear panel label"
TRUNK_LABEL_EVIDENCE = "Nearby rear bumper and tail light identify the trunk lid"
REAR_CONTEXT = {"rear_bumper", "tail_light"}
FRONT_CONTEXT = {"front_bumper", "headlight"}
COMPETING_MASKS = "Competing part masks overlap this damage"
DENT_CENTER_OWNER = "Nearest part center among overlapping masks"


def duplicate_panel_owner(overlaps, part_masks):
    """Choose a panel only when two near-identical outlines compete and its label is corroborated."""
    if len(overlaps) != 2:
        return None
    names = {part.get("name") for part, _, _ in overlaps}
    if names == DOOR_FAMILIES:
        minimum_share, minimum_iou, reason = rules.duplicate_door_share, rules.duplicate_door_iou, DOOR_LABEL_EVIDENCE
    elif names == FENDER_FAMILIES:
        minimum_share, minimum_iou, reason = 0.70, 0.85, FENDER_EVIDENCE
    elif names == REAR_PANEL_FAMILIES:
        minimum_share, minimum_iou, reason = 0.85, 0.85, REAR_PANEL_EVIDENCE
    else:
        return None
    if any(share < minimum_share for _, _, share in overlaps):
        return None
    first, second = (row[0] for row in overlaps)
    if not compatible_side(first["side"], second["side"]):
        return None
    supported = [row for row in overlaps if row[0].get("label_corroborated")]
    if len(supported) != 1:
        return None
    if names == FENDER_FAMILIES and supported[0][2] < 0.85:
        return None
    a, b = (part_masks[part["id"]] for part in (first, second))
    common = np.count_nonzero(a & b)
    union = np.count_nonzero(a | b)
    if common < minimum_iou * union:
        # A fused panel may extend above SAM's outline. Require containment
        # of the disputed mask and agreement on the larger panel's identity.
        winner = supported[0][0]["id"]
        disputed = b if winner == first["id"] else a
        if (names != FENDER_FAMILIES or common < 0.75 * union
                or common < 0.95 * np.count_nonzero(disputed)):
            return None
    return [supported[0]], reason


def rear_trunk_owner(overlaps, parts, outlines):
    if len(overlaps) != 2 or {p.get("name") for p, _, _ in overlaps} != {"hood", "trunk_lid"}:
        return None
    if min(share for _, _, share in overlaps) < 0.85:
        return None
    trunk = next(row for row in overlaps if row[0]["name"] == "trunk_lid")
    a, b = (outlines[p["id"]] for p, _, _ in overlaps)
    if np.count_nonzero(a & b) < 0.70 * np.count_nonzero(a | b):
        return None

    # Two nearby, independently corroborated rear parts identify this end of the car.
    trunk_mask = outlines[trunk[0]["id"]]
    radius = max(2, round(0.025 * np.hypot(*trunk_mask.shape)))
    near_trunk = ndimage.distance_transform_edt(~trunk_mask) <= radius
    nearby = {
        part["name"]
        for part, outline in parts
        if part.get("label_corroborated")
        and part.get("name") in (REAR_CONTEXT | FRONT_CONTEXT)
        and np.count_nonzero(near_trunk & outline) >= max(1, 0.01 * np.count_nonzero(outline))
    }
    if REAR_CONTEXT <= nearby and not FRONT_CONTEXT.intersection(nearby):
        return trunk
    return None


def nearest_dent_owner(mask, overlaps, outlines):
    dent_y, dent_x = ndimage.center_of_mass(mask)
    distances = []
    for part, _, _ in overlaps:
        part_y, part_x = ndimage.center_of_mass(outlines[part["id"]])
        distances.append((dent_y - part_y) ** 2 + (dent_x - part_x) ** 2)
    closest = np.flatnonzero(np.isclose(distances, min(distances), rtol=1e-9, atol=1e-9))
    return overlaps[int(closest[0])] if len(closest) == 1 else None


def direct_portions(mask, parts, threshold=rules.minimum_part_share, *, damage_type=None):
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
        duplicate = duplicate_panel_owner(overlaps, outlines)
        if duplicate:
            return duplicate
        if damage_type == "dent":
            trunk = rear_trunk_owner(overlaps, parts, outlines)
            if trunk:
                return [trunk], TRUNK_LABEL_EVIDENCE
            # These labels describe conflicting front and rear identities for the
            # same surface. Keep the existing corroboration requirement.
            if not (FENDER_FAMILIES <= names or {"hood", "trunk_lid"} <= names):
                closest = nearest_dent_owner(mask, overlaps, outlines)
                if closest is not None:
                    return [closest], DENT_CENTER_OWNER
    # A narrow shared border need not erase the exclusive evidence on both
    # panels. Preserve true intersections, including the shared pixels.
    shared = np.count_nonzero(counts > 1) / area
    # Two panels can share a strip along a dent while each still owns
    # more of its intersection exclusively than it shares with the other.
    crossing_dent = (
        damage_type == "dent" and len(direct) == len(overlaps) == 2
        and direct[0][0].get("name") != direct[1][0].get("name")
        and all(share > 2 * shared for _, _, share in direct)
    )
    if not direct or (shared > 0.12 and not crossing_dent) or (shared and len(direct) != len(overlaps)):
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


def scratch_owners(mask, parts, verified_background):
    # Measure against the whole connected scratch before looking for neighbors.
    matches, reason = direct_portions(mask, parts, threshold=0.80)
    if matches:
        return [(part, overlap, share, "direct", reason) for part, overlap, share in matches]
    if reason in {"empty component", COMPETING_MASKS}:
        return [(None, mask, None, "uncertain_vehicle", reason)]
    if verified_background:
        return [(None, mask, None, "outside_vehicle", verified_background)]
    neighbors = seam_owners(mask, parts)
    if neighbors:
        return [
            (part, overlap, share, "seam_supported", "Linked by proximity to the dislocation")
            for part, overlap, share in neighbors
        ]
    return [(None, mask, None, "seam_unresolved", "Below 80% overlap. No nearby part detected")]


def assign(mask, parts, threshold=rules.minimum_part_share, *, verified_background=None, damage_type=None):
    if damage_type == "scratch":
        return scratch_owners(mask, parts, verified_background)
    direct, reason = direct_portions(mask, parts, threshold, damage_type=damage_type)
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
        if verified_background:
            return [(None, mask, None, "outside_vehicle", verified_background)]
    # A failed overlap alone cannot establish that the damage is outside the car.
    return [(None, mask, None, "uncertain_vehicle", reason)]
