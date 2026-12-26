"""Keep a corroborated headlight link when SAM also marks a weak nearby patch."""

from collections import defaultdict

import numpy as np
from scipy import ndimage

from serein.matching.edges import seam_radius
from serein.matching.evidence import unpack
from serein.matching.parts import part_family

WEAK_HEADLIGHT_LINK = "Weak headlight fragment beside a corroborated lamp on the same seam"


def weak_headlight_links(snapshot, parts):
    groups = defaultdict(list)
    independent = set()
    for finding in snapshot["local"]["findings"]:
        assignment = finding["assignment"]
        if assignment["name"] != "headlight" or not assignment["part_id"]:
            continue
        if finding["damage_type"] == "dislocation" and finding["ownership_state"] == "edge_supported":
            groups[finding["defect_id"]].append(finding)
        else:
            independent.add(assignment["part_id"])
    groups = [group for group in groups.values() if len(group) > 1]
    if not groups:
        return set()

    evidence = {
        row["id"]: row for row in snapshot["evidence"] if row["source_role"].startswith("parts_")
    }
    links = {
        part["id"]: [evidence[eid] for eid in part["evidence_ids"] if eid in evidence]
        for part in parts if part["name"] == "headlight"
    }
    layers = snapshot["layers"]
    discard = set()
    for group in groups:
        strong = []
        for finding in group:
            assignment = finding["assignment"]
            side = assignment["side"]
            if side not in {"left", "right"} or not assignment["share"]:
                continue
            roles = set()
            for row in links.get(assignment["part_id"], []):
                family, observed_side = part_family(row["native_class"])
                if family == "headlight" and (
                    observed_side == side or (row["source_role"] == "parts_sam" and observed_side == "unknown")
                ):
                    roles.add(row["source_role"])
            if roles == {"parts_sam", "parts_yolo"}:
                strong.append(finding)
        if len(strong) != 1:
            continue
        owner = strong[0]
        main = layers[owner["id"]].get("part")
        if not main:
            continue

        distances = None
        for finding in group:
            assignment = finding["assignment"]
            pid = assignment["part_id"]
            observations = links.get(pid, [])
            if (
                assignment["side"] != "unknown"
                or pid in independent
                or not observations
                or any(row["source_role"] != "parts_sam" or row["full_score"] > 0.45 for row in observations)
                or assignment["share"] is None
                or assignment["share"] > 0.5 * owner["assignment"]["share"]
            ):
                continue
            fragment = layers[finding["id"]].get("part")
            if not fragment or fragment["area"] > 0.15 * main["area"]:
                continue
            if distances is None:
                lamp = unpack(main)
                radius = seam_radius(lamp.size)
                distances = ndimage.distance_transform_edt(~lamp)
            gap = distances[unpack(fragment)]
            if np.min(gap) <= max(1, radius / 6) and np.mean(gap <= 2 * radius) >= 0.75:
                discard.add(finding["id"])
    return discard
