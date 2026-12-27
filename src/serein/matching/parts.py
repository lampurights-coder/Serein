"""Link fused panel instances to compatible local evidence."""

import numpy as np

from serein.matching.evidence import pack, unpack

from .policy import labels


def part_family(label, family=None):
    label = str(label).strip().casefold().replace("_", " ")
    tokens = label.split()
    side = "unknown"
    if tokens and tokens[0] in {"left", "right"}:
        side = tokens.pop(0)
    elif tokens and tokens[-1] in {"left", "right"}:
        side = tokens.pop()
    base = family(label) if family else " ".join(tokens).replace("taillight", "tail light")
    base = labels.aliases.get(base, base)
    return base.replace(" ", "_"), side if side != "unknown" or base in labels.side_sensitive else "na"


def is_front_windshield(name):
    return part_family(name)[0] in {"front_windshield", "front_windscreen", "front_windshield_glass"}


def agreement_family(name):
    """Only these four part families require both damage specialists."""
    if is_front_windshield(name):
        return "front_windshield"
    family = part_family(name)[0]
    if family in {"headlight", "head_light", "headlamp", "head_lamp"}:
        return "headlight"
    if family in {"tail_light", "tail_lamp", "taillamp"}:
        return "tail_light"
    if family in {"fog_light", "fog_lamp", "foglight", "foglamp", "front_fog_light",
                  "rear_fog_light", "front_fog_lamp", "rear_fog_lamp"}:
        return "fog_light"
    return None


def compatible_side(a, b):
    return {a, b} != {"left", "right"}


def fuse_links(fused, evidence, size, family=None):
    parts = []
    raw = [
        (e, unpack(e["binary_mask"]), part_family(e["native_class"], family))
        for e in evidence
        if e["source_role"].startswith("parts_")
    ]
    for source, label, score, mask in fused:
        name, side = part_family(label, family)
        packed = pack(mask, frame=size)
        links = []
        corroboration = set()
        label_sources = set()
        contested_names = set()
        for observation, original, (raw_family, observed_side) in raw:
            if not compatible_side(side, observed_side):
                continue
            intersection = int(np.count_nonzero(mask & original))
            if intersection == 0:
                continue
            fraction = intersection / observation["pixel_count"]
            overlap = intersection / (packed["area"] + observation["pixel_count"] - intersection)
            if overlap >= 0.7 and name != raw_family and observation["full_score"] >= 0.55:
                if any(
                    {name, raw_family} <= group
                    for group in (
                        {"front_door", "rear_door"},
                        {"front_fender", "rear_quarter_panel"},
                        {"front_bumper", "rear_bumper"},
                        {"headlight", "tail_light", "fog_lamp"},
                        {"front_side_window", "rear_side_window"},
                    )
                ):
                    contested_names.add(raw_family)
            if (name == raw_family and fraction >= 0.5) or overlap >= 0.88:
                links.append(observation["id"])
                if overlap >= 0.50:
                    corroboration.add(observation["source_role"])
                    if raw_family == name:
                        label_sources.add(observation["source_role"])
        parts.append(
            dict(
                id=f"P{len(parts)+1}",
                name=name,
                side=side,
                mask=packed,
                source=source,
                score=float(score),
                evidence_ids=links,
                corroborated=len(corroboration) >= 2,
                label_corroborated={"parts_sam", "parts_yolo"} <= label_sources,
                contested_names=sorted(contested_names),
            )
        )
    return parts
