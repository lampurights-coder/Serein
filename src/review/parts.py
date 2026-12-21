"""Link fused panel instances to compatible local evidence."""

import numpy as np

from .evidence import pack,unpack

SIDE_SENSITIVE = {"front door","rear door","front fender","rear quarter panel","headlight",
                  "tail light","fog light","fog lamp","side mirror","front wheel","rear wheel",
                  "rocker panel","front side window","rear side window"}


def part_family(label, family=None):
    label = str(label).strip().casefold().replace("_"," ")
    tokens = label.split()
    side = "unknown"
    if tokens and tokens[0] in {"left","right"}:
        side = tokens.pop(0)
    elif tokens and tokens[-1] in {"left","right"}:
        side = tokens.pop()
    base = family(label) if family else " ".join(tokens).replace("taillight","tail light")
    if base == "quarter panel":
        base = "rear quarter panel"
    return base.replace(" ","_"), side if side != "unknown" or base in SIDE_SENSITIVE else "na"


def compatible_side(a,b):
    return {a,b}!={"left","right"}


def fuse_links(fused,evidence,size,family=None):
    parts=[]
    raw=[(e,unpack(e["binary_mask"]),part_family(e["native_class"],family)) for e in evidence
         if e["source_role"].startswith("parts_")]
    for source,label,score,mask in fused:
        name,side = part_family(label,family)
        packed = pack(mask,frame=size)
        links = []
        corroboration = set()
        label_sources = set()
        contested_names = set()
        for observation,original,(raw_family,observed_side) in raw:
            if not compatible_side(side,observed_side):
                continue
            intersection = int(np.count_nonzero(mask & original))
            if intersection == 0:
                continue
            fraction = intersection / observation["pixel_count"]
            overlap = intersection / (packed["area"]+observation["pixel_count"]-intersection)
            if overlap>=.7 and name!=raw_family and observation["full_score"]>=.55:
                if any({name,raw_family} <= group for group in (
                    {"front_door","rear_door"}, {"front_fender","rear_quarter_panel"},
                    {"front_bumper","rear_bumper"}, {"headlight","tail_light","fog_lamp"},
                    {"front_side_window","rear_side_window"},
                )):
                    contested_names.add(raw_family)
            if (name==raw_family and fraction>=.5) or overlap>=.88:
                links.append(observation["id"])
                if overlap>=.50:
                    corroboration.add(observation["source_role"])
                    if raw_family == name:
                        label_sources.add(observation["source_role"])
        parts.append(dict(id=f"P{len(parts)+1}",name=name,side=side,mask=packed,source=source,
                          score=float(score),evidence_ids=links,corroborated=len(corroboration)>=2,
                          label_corroborated={"parts_sam","parts_yolo"} <= label_sources,
                          contested_names=sorted(contested_names)))
    return parts
