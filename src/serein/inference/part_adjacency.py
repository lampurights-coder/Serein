"""Correct model labels when nearby part masks agree with vehicle geometry."""

import numpy as np
from scipy.ndimage import maximum_filter

from serein.matching.parts import part_family


# Physical neighbors for the SAM parts vocabulary, with left/right implicit.
ADJACENCY = {
    "hood": {"front_fender", "grille", "headlight", "front_windshield"},
    "front_bumper": {"grille", "headlight", "front_fender", "license_plate"},
    "front_fender": {"headlight", "front_wheel", "front_door"},
    "front_door": {"rear_door", "front_side_window", "side_mirror", "rocker_panel"},
    "rear_door": {"rear_quarter_panel", "rear_side_window", "rocker_panel"},
    "rear_side_window": {"rear_quarter_panel", "roof"},
    "front_side_window": {"roof"},
    "roof": {"front_windshield", "rear_windshield"},
    "rear_windshield": {"trunk_lid"},
    "trunk_lid": {"rear_quarter_panel", "tail_light", "rear_bumper", "license_plate"},
    "rear_quarter_panel": {"rear_wheel", "tail_light", "rear_bumper"},
    "rear_bumper": {"tail_light", "license_plate"},
}


def _iou(first, second):
    return np.count_nonzero(first & second) / max(1, np.count_nonzero(first | second))


def _coverage(mask, covering):
    return np.count_nonzero(mask & covering) / max(1, np.count_nonzero(mask))


def _family(item):
    return part_family(item[1])[0]


def correct_part_layout(fused, sam, yolo, viewpoint):
    """Return updated masks plus the evidence for each correction."""
    if not fused:
        return fused, []
    result = list(fused)
    names = [_family(item) for item in fused]
    slots = {}
    for index, family in enumerate(names):
        slots.setdefault(family, []).append(index)
    radius = max(2, round(0.025 * np.hypot(*fused[0][3].shape)))
    expanded = {}
    corrections = []

    def neighbor(family, mask, anchor):
        other = names[anchor]
        if other not in ADJACENCY.get(family, ()) and family not in ADJACENCY.get(other, ()):
            return False
        reference = result[anchor][3]
        if _iou(mask, reference) > 0.15:
            return False
        if anchor not in expanded:
            expanded[anchor] = maximum_filter(reference, size=2 * radius + 1)
        contact = np.count_nonzero(mask & expanded[anchor] & ~reference)
        return contact >= max(1, 0.005 * min(np.count_nonzero(mask), np.count_nonzero(reference)))

    def log(index, label, *evidence):
        corrections.append(dict(
            instance=index, original=fused[index][1], label=label, evidence=list(evidence),
        ))

    # Coincident front and rear lamp labels. Require two-model agreement and a matching bumper.
    anchored = {}
    for lamp, bumper in (("tail_light", "rear_bumper"), ("headlight", "front_bumper")):
        raw_sam = [item for item in sam if _family(item) == lamp and item[2] >= 0.75]
        raw_yolo = [item for item in yolo if _family(item) == lamp]
        for index in slots.get(lamp, ()):
            mask = result[index][3]
            if not all(
                any(_iou(mask, item[3]) >= 0.80 for item in group) for group in (raw_sam, raw_yolo)
            ):
                continue
            nearby = [
                k for k in slots.get(bumper, ())
                if result[k][2] >= 0.75 and neighbor(lamp, mask, k)
            ]
            if len(nearby) == 1:
                anchored[index] = nearby[0]

    for index, bumper in anchored.items():
        rival = "headlight" if names[index] == "tail_light" else "tail_light"
        for other in slots.get(rival, ()):
            if other not in anchored and result[other] is not None and _iou(
                result[index][3], result[other][3]
            ) >= 0.92:
                log(other, result[index][1], "Same lamp outline", "SAM and YOLO agree on the lamp",
                    "Near " + result[bumper][1])
                result[other] = None

    rear = [
        (index, bumper) for index, bumper in anchored.items()
        if names[index] == "tail_light"
    ]
    if not (len(rear) == 1 and (viewpoint.get("view") or "").startswith("rear")
            and viewpoint.get("score", 0) >= 0.70):
        return [item for item in result if item is not None], corrections

    lamp, bumper = rear[0]
    bumper_mask = result[bumper][3]
    lamp_mask = result[lamp][3]
    # A union can swallow a whole adjacent bumper. Separate it only when a second
    # quarter-panel outline agrees with the portion that remains.
    quarter_candidates = []
    for quarter in slots.get("rear_quarter_panel", ()):
        source, label, score, mask = result[quarter]
        if source != "SAM+YOLO" or _coverage(bumper_mask, mask) < 0.90:
            continue
        separate = mask & ~bumper_mask & ~lamp_mask
        peers = [
            k for k in slots["rear_quarter_panel"] if k != quarter
            and result[k][2] >= 0.50 and _iou(result[k][3], separate) >= 0.80
        ]
        if peers and neighbor("rear_quarter_panel", separate, lamp) and neighbor(
            "rear_quarter_panel", separate, bumper
        ):
            quarter_candidates.append((quarter, separate, peers))
    if len(quarter_candidates) != 1:
        return [item for item in result if item is not None], corrections

    quarter, quarter_mask, peers = quarter_candidates[0]
    result[quarter] = (*result[quarter][:3], quarter_mask)
    log(quarter, result[quarter][1], "Keep the quarter panel separate from the rear bumper and tail light",
        "Separate SAM quarter-panel mask agrees")
    for peer in peers:
        result[peer] = None

    # A rear door cannot border this lamp-and-bumper corner. A trunk lid can
    # sit alongside the lamp, inboard of the independently detected quarter.
    lamp_y, lamp_x = np.nonzero(lamp_mask)
    quarter_x = np.nonzero(quarter_mask)[1].mean()
    side = np.sign(quarter_x - lamp_x.mean())
    lids = []
    for door in slots.get("rear_door", ()):
        mask = result[door][3]
        duplicates = [
            k for k in slots["rear_quarter_panel"] if k != quarter
            and result[k] is not None and _iou(result[k][3], mask) >= 0.90
        ]
        if not duplicates or not all(neighbor("trunk_lid", mask, k) for k in (lamp, bumper, quarter)):
            continue
        y, x = np.nonzero(mask)
        inboard = side * (lamp_x.mean() - x.mean())
        if inboard >= 0.25 * np.ptp(lamp_x) and y.min() <= lamp_y.mean() < y.max():
            lids.append((door, duplicates))
    if len(lids) == 1:
        door, duplicates = lids[0]
        winner = max([door, *duplicates], key=lambda i: result[i][2])
        source, _, score, mask = result[winner]
        result[winner] = (source, "trunk lid", score, mask)
        log(winner, "trunk lid", "Inboard of the tail light",
            "Borders the tail light, rear bumper and separate quarter panel",
            "Rear door and quarter-panel detections have the same outline")
        for other in [*slots.get("rear_door", ()), *slots["rear_quarter_panel"]]:
            if other != winner and other != quarter and result[other] is not None and (
                other in [door, *duplicates]
                or (result[other][2] < 0.55 and _coverage(result[other][3], mask) >= 0.90)
            ):
                result[other] = None

    return [item for item in result if item is not None], corrections
