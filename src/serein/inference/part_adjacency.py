"""Correct model labels when nearby part masks agree with vehicle geometry."""

from functools import lru_cache

import numpy as np
from scipy.ndimage import maximum_filter

from serein.matching.parts import compatible_side, part_family


# Physical neighbors for the SAM parts vocabulary, with left/right implicit.
ADJACENCY = {
    "hood": {"front_fender", "grille", "headlight", "front_windshield"},
    "front_bumper": {"front_wheel", "grille", "headlight", "front_fender", "license_plate"},
    "front_fender": {"headlight", "front_wheel", "front_door"},
    "front_door": {"rear_door", "front_side_window", "side_mirror", "rocker_panel"},
    "rear_door": {"rear_quarter_panel", "rear_side_window", "rocker_panel"},
    "rear_side_window": {"rear_quarter_panel", "roof"},
    "front_side_window": {"roof"},
    "roof": {"front_windshield", "rear_windshield"},
    "rear_windshield": {"trunk_lid"},
    "trunk_lid": {"rear_quarter_panel", "tail_light", "rear_bumper", "license_plate"},
    "rear_quarter_panel": {"rear_wheel", "tail_light", "rear_bumper"},
    "rear_bumper": {"rear_wheel", "tail_light", "license_plate"},
}


def _iou(first, second):
    return np.count_nonzero(first & second) / max(1, np.count_nonzero(first | second))


def _coverage(mask, covering):
    return np.count_nonzero(mask & covering) / max(1, np.count_nonzero(mask))


def _family(item):
    return part_family(item[1])[0]


# Opposite-end labels can describe the same outline. Only select among
# observed labels. A weak, isolated contradiction has no replacement label.
END_PAIRS = (
    ("hood", "trunk_lid"), ("front_bumper", "rear_bumper"),
    ("front_windshield", "rear_windshield"), ("headlight", "tail_light"),
    ("front_fender", "rear_quarter_panel"), ("front_wheel", "rear_wheel"),
    ("front_door", "rear_door"), ("front_side_window", "rear_side_window"),
)
END = {name: end for pair in END_PAIRS for name, end in zip(pair, ("front", "rear"))}
END["grille"] = "front"
# Do not discard a distinct wheel, fender, door or side window on a side view.
END_LANDMARKS = {
    "front": {"front_bumper", "headlight", "front_fender", "hood", "grille", "front_windshield"},
    "rear": {"rear_bumper", "tail_light", "rear_quarter_panel", "trunk_lid", "rear_windshield"},
}
END_ONLY = {"front_bumper", "rear_bumper", "headlight", "tail_light", "hood", "trunk_lid", "grille"}
VIEWS = {"front", "rear", "left", "right", "front-left", "front-right", "rear-left", "rear-right"}


def _contradictions(items, yolo, viewpoint, family):
    view = viewpoint.get("view")
    score = viewpoint.get("score") or 0
    if view not in VIEWS or not .80 <= score <= 1 or not items:
        return {}
    names, sides = zip(*(part_family(label, family) for _, label, _, _ in items))
    masks = [item[3] for item in items]
    scores = [item[2] for item in items]
    rivals = {}
    for front, rear in END_PAIRS:
        if front not in names or rear not in names:
            continue
        for i, name in enumerate(names):
            if name != front:
                continue
            for j, other in enumerate(names):
                if other != rear or not compatible_side(sides[i], sides[j]):
                    continue
                overlap = _iou(masks[i], masks[j])
                if overlap >= .85:
                    rivals.setdefault(i, []).append((j, overlap))
                    rivals.setdefault(j, []).append((i, overlap))

    # Neither participant in a disputed pair can vote on another pair.
    anchors = [i for i, score in enumerate(scores) if score >= .75 and i not in rivals]
    if not anchors:
        return {}
    # Sample only the neighborhood test. IoU and the returned masks are full resolution.
    step = max(1, min(masks[0].shape) // 240)
    small = [m[::step, ::step] for m in masks]
    radius = max(2, round(.025 * np.hypot(*small[0].shape)))

    def neighbors(i):
        mask = small[i]
        size = np.count_nonzero(mask)
        if size < 25:
            return set()
        band = maximum_filter(mask, size=2 * radius + 1) & ~mask
        found = set()
        for j in anchors:
            if i == j or not compatible_side(sides[i], sides[j]):
                continue
            ref = small[j]
            area = min(size, np.count_nonzero(ref))
            if area >= 25 and np.count_nonzero(band & ref) >= .02 * area and _iou(mask, ref) <= .15:
                found.add(names[j])
        return found

    def corroborated(i):
        if items[i][0] == "SAM+YOLO":
            return True
        for _, label, score, mask in yolo:
            name, side = part_family(label, family)
            if (name == names[i] and compatible_side(side, sides[i])
                    and score >= .62 and _iou(masks[i], mask) >= .55):
                return True
        return False

    def support(i, nearby):
        name = names[i]
        return {n for n in nearby if n in ADJACENCY.get(name, ()) or name in ADJACENCY.get(n, ())}

    rejected = {}
    for i, matches in rivals.items():
        if len(matches) != 1:
            continue
        j, overlap = matches[0]
        if i > j or len(rivals[j]) != 1:
            continue
        # Compare both names against the same local context, ignoring shared neighbors.
        nearby = neighbors(i) & neighbors(j)
        first, second = support(i, nearby), support(j, nearby)
        if first > second:
            keep, drop, votes = i, j, first - second
        elif second > first:
            keep, drop, votes = j, i, second - first
        else:
            continue  # Tied, or each name has independent support.
        if view in {"front", "rear"} and END[names[keep]] != view:
            continue
        if corroborated(drop) or (len(votes) < 2 and not corroborated(keep)):
            continue
        if scores[keep] < .55 and not corroborated(keep):
            continue
        rejected[drop] = dict(action="suppress", instance=drop, original=items[drop][1],
                              label=items[keep][1], original_score=float(scores[drop]),
                              evidence=[view + " view", f"{overlap:.1%} opposite-label mask IoU",
                                        "Supported by " + ", ".join(sorted(votes))])

    for i, name in enumerate(names):
        if name not in END_ONLY or i in rivals or scores[i] >= .55 or items[i][0] != "SAM":
            continue
        own = END[name]
        opposite = "rear" if own == "front" else "front"
        if view.split("-")[0] == own or corroborated(i):
            continue
        nearby = neighbors(i)
        conflicts = nearby & END_LANDMARKS[opposite]
        if len(conflicts) < 2 or nearby & END_LANDMARKS[own]:
            continue
        if not conflicts.intersection({"front_bumper", "headlight", "grille", "rear_bumper", "tail_light"}):
            continue
        rejected[i] = dict(action="suppress", instance=i, original=items[i][1], label=None,
                           original_score=float(scores[i]),
                           evidence=[view + " view", "Conflicting neighbors: " + ", ".join(sorted(conflicts))])
    return rejected


def correct_part_layout(fused, sam, yolo, viewpoint, family=None):
    """Run existing layout repairs first. Use only observed labels and preserve the raw model masks."""
    items, changes = _repair_layout(fused, sam, yolo, viewpoint)
    rejected = _contradictions(items, yolo, viewpoint, family)
    kept = [item for i, item in enumerate(items) if i not in rejected]
    resolved, conflicts = _resolve_part_conflicts(kept, sam, yolo, viewpoint, family)
    return resolved, changes + list(rejected.values()) + conflicts


def _repair_layout(fused, sam, yolo, viewpoint):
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


def _resolve_part_conflicts(items, sam, yolo, viewpoint, family=None):
    """Only remove an unsupported rival. Score margins alone cannot settle a tie."""
    if len(items) < 2:
        return items, []
    names, sides = zip(*(part_family(x[1], family) for x in items))
    masks = [x[3] for x in items]
    scores = [float(x[2]) for x in items]
    sizes = [int(np.count_nonzero(m)) for m in masks]
    view = viewpoint.get("view")
    reliable = view in VIEWS and 0.80 <= (viewpoint.get("score") or 0) <= 1
    end = view.split("-")[0] if reliable else None
    step = max(1, min(masks[0].shape) // 240)
    small = [m[::step, ::step] for m in masks]
    areas = [int(np.count_nonzero(m)) for m in small]
    radius = max(2, round(0.025 * np.hypot(*small[0].shape)))

    def adjacent(a, b):
        return b in ADJACENCY.get(a, ()) or a in ADJACENCY.get(b, ())

    def distinct(a, b):
        # A nested feature can legitimately share pixels with its parent.
        for child, parent in (
            ("window", "door"),
            ("windshield", "trunk_lid"),
            ("light", "bumper"),
            ("wheel", "fender"),
            ("wheel", "tyre"),
            ("wheel", "tire"),
            ("wheel", "rim"),
            ("license_plate", "bumper"),
            ("license_plate", "trunk"),
            ("grille", "bumper"),
            ("mirror", "door"),
            ("mirror", "window"),
            ("fog", "bumper"),
        ):
            if (child in a and parent in b) or (child in b and parent in a):
                return False
        return True

    @lru_cache(None)
    def supported(i, source):
        group = sam if source == "SAM" else yolo
        for _, label, score, mask in group:
            name, side = part_family(label, family)
            if name != names[i] or not compatible_side(side, sides[i]):
                continue
            if score >= (0.40 if source == "SAM" else 0.30) and _iou(mask, masks[i]) >= 0.65:
                return True
        return False

    def confirmed(i):
        return supported(i, "SAM") and supported(i, "YOLO")

    @lru_cache(None)
    def band(i):
        return maximum_filter(small[i], size=2 * radius + 1) & ~small[i]

    @lru_cache(None)
    def anchors(i):
        return {
            names[j]
            for j, m in enumerate(small)
            if j != i
            and scores[j] >= 0.75
            and compatible_side(sides[i], sides[j])
            and areas[j] >= 25
            and np.count_nonzero(m & small[i]) < 0.20 * min(areas[i], areas[j])
            and np.count_nonzero(m & band(i)) >= 0.02 * min(areas[i], areas[j])
        }

    contained = {}
    decisions = {}
    protected = set()

    def record(i, keep, evidence):
        if i in decisions:
            protected.add(i)
        protected.update(keep)
        decisions[i] = dict(
            action="suppress",
            instance=i,
            original=items[i][1],
            label=items[keep[0]][1],
            original_score=scores[i],
            evidence=evidence,
            winners=list(keep),
        )

    # Shortlist by sampled containment, verify coverage and IoU at full resolution.
    for i in range(len(items)):
        for j in range(i):
            if min(areas[i], areas[j]) < 40 or not compatible_side(sides[i], sides[j]):
                continue
            if np.count_nonzero(small[i] & small[j]) < 0.80 * min(areas[i], areas[j]):
                continue
            a, b = sorted((i, j), key=sizes.__getitem__)
            common = np.count_nonzero(masks[a] & masks[b])
            if not sizes[a] or common < 0.90 * sizes[a]:
                continue
            contained.setdefault(b, []).append(a)
            if names[a] == names[b] or not distinct(names[a], names[b]):
                continue
            if common < 0.75 * (sizes[a] + sizes[b] - common):
                continue
            for win, lose in ((a, b), (b, a)):
                if supported(lose, "YOLO") or items[lose][0] != "SAM" or scores[win] < 0.60:
                    continue
                if end in {"front", "rear"} and END.get(names[win], end) != end:
                    continue
                nearby = anchors(a) & anchors(b)
                good = {n for n in nearby if adjacent(names[win], n)}
                bad = {n for n in nearby if adjacent(names[lose], n)}
                if bad - good or scores[win] < scores[lose] + 0.10:
                    continue
                if not good - bad and not (
                    end == END.get(names[win])
                    and end in {"front", "rear"}
                    and END.get(names[lose]) != end
                ):
                    continue
                if confirmed(win):
                    record(
                        lose,
                        [win],
                        [
                            "Same surface",
                            "SAM and YOLO agree",
                            str(view),
                            "Neighbors " + ", ".join(sorted(good)),
                        ],
                    )

    # A single weak mask can swallow two distinct, stronger adjacent panels.
    for i, children in contained.items():
        if scores[i] > 0.60 or supported(i, "YOLO") or items[i][0] != "SAM":
            continue
        strong = [k for k in children if scores[k] >= max(0.70, scores[i] + 0.20)]
        options = []
        for j in strong:
            if names[j] != names[i] or sizes[j] < 0.10 * sizes[i]:
                continue
            for k in strong:
                if not adjacent(names[j], names[k]) or not distinct(names[j], names[k]):
                    continue
                if not compatible_side(sides[j], sides[k]) or sizes[k] < 0.10 * sizes[i]:
                    continue
                if end in {"front", "rear"} and END.get(names[j], end) != end:
                    continue
                if np.count_nonzero(masks[j] & masks[k]) > 0.05 * min(sizes[j], sizes[k]):
                    continue
                if np.count_nonzero(masks[i] & (masks[j] | masks[k])) < 0.85 * sizes[i]:
                    continue
                if scores[k] >= 0.75 and np.count_nonzero(band(j) & small[k]) >= 0.02 * min(
                    areas[j], areas[k]
                ):
                    options.append([j, k])
        if len(options) == 1:
            record(i, options[0], ["Two independent neighboring panels", str(view)])
    # Conflicting decisions never cascade into another suppression.
    drop = decisions.keys() - protected
    # A strong mask can also contain a neighboring panel. Keep both panels
    # only when an actual YOLO outline independently matches the remainder.
    replacements = {}
    if end in {"front", "rear"}:
        for i, children in contained.items():
            if i in decisions or i in protected or END.get(names[i]) != end:
                continue
            if items[i][0] != "SAM" or scores[i] < 0.75 or supported(i, "YOLO"):
                continue
            matches = set()
            for k in children:
                if k in decisions or scores[k] < 0.80 or END.get(names[k]) != end:
                    continue
                if not 0.20 <= sizes[k] / sizes[i] <= 0.75 or not adjacent(names[i], names[k]):
                    continue
                if not distinct(names[i], names[k]) or _coverage(masks[k], masks[i]) < 0.97:
                    continue
                remainder = masks[i] & ~masks[k]
                for _, label, score, mask in yolo:
                    name, side = part_family(label, family)
                    if name != names[i] or not compatible_side(side, sides[i]) or score < 0.45:
                        continue
                    if _iou(mask, remainder) >= 0.80 and _coverage(mask, masks[k]) < 0.03:
                        matches.add(k)
                        break
            if len(matches) == 1:
                replacements[i] = matches.pop()

    # Avoid chained changes where a panel used as evidence is itself disputed.
    kept = []
    log = [decisions[i] for i in sorted(drop)]
    for i, item in enumerate(items):
        if i in drop:
            continue
        if i in replacements:
            k = replacements[i]
            if k not in replacements:
                log.append(
                    dict(
                        action="trim",
                        instance=i,
                        original=item[1],
                        label=item[1],
                        original_score=scores[i],
                        winners=[k],
                        evidence=[str(view), "YOLO matches the area outside " + items[k][1]],
                    )
                )
                item = (*item[:3], masks[i] & ~masks[k])
        kept.append(item)
    return kept, log
