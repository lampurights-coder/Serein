"""Read-only display groups. Original finding IDs and review history stay intact."""

from collections import defaultdict
import numpy as np
from serein.matching.evidence import pack, unpack


def is_seam_link(row):
    return row.get("ownership_state") == "edge_supported" and row.get("damage_type") == "dislocation"


def display_groups(findings, layers):
    buckets = defaultdict(list)
    order = {row["id"]: i for i, row in enumerate(findings)}
    for row in findings:
        a = row["assignment"]
        fid = row["id"]
        if is_seam_link(row):
            buckets[("seam", row["defect_id"])].append(row)
        elif not a.get("part_id") or not layers.get(fid, {}).get("intersection"):
            buckets[("single", fid)].append(row)
        else:
            buckets[(a["part_id"], a["name"], a["side"], row["damage_type"])].append(row)
    groups = []
    for rows in buckets.values():
        if len(rows) == 1 or is_seam_link(rows[0]):
            groups.append(rows)
            continue
        # Compare each candidate to the largest original mask in a cluster,
        # not the growing union. Avoid merging chains of neighboring marks.
        masks = {r["id"]: layers[r["id"]]["intersection"] for r in rows}
        pending = sorted(rows, key=lambda r: -masks[r["id"]]["area"])
        while pending:
            head, *rest = pending
            anchor = unpack(masks[head["id"]])
            area = int(anchor.sum())
            cluster, pending = [head], []
            for row in rest:
                data = masks[row["id"]]
                x, y, w, h = data["box"]
                if not anchor[y : y + h, x : x + w].any():
                    pending.append(row)
                    continue
                hit = np.count_nonzero(anchor & unpack(data))
                if hit >= 0.70 * data["area"] or hit >= 0.45 * (area + data["area"] - hit):
                    cluster.append(row)
                else:
                    pending.append(row)
            groups.append(cluster)
    return sorted(groups, key=lambda group: min(order[r["id"]] for r in group))


def combined(group, layers, layer):
    if len(group) == 1 or (layer == "part" and not is_seam_link(group[0])):
        return layers[group[0]["id"]][layer]
    masks = [layers[row["id"]][layer] for row in group if layers[row["id"]][layer]]
    if not masks:
        return None
    result = unpack(masks[0])
    for mask in masks[1:]:
        result |= unpack(mask)
    return pack(result)


def summary(findings, layers):
    records = []
    for group in display_groups(findings, layers):
        if len(group) < 2:
            continue
        intersection = combined(group, layers, "intersection")
        share = intersection["area"] / combined(group, layers, "damage")["area"] if intersection else 0.0
        record = dict(ids=[r["id"] for r in group], share=share)
        if is_seam_link(group[0]):
            record["seam"] = True
        records.append(record)
    return records
