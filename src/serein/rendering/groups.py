"""Read-only display groups. Original finding IDs and review history stay intact."""

from collections import defaultdict
import numpy as np
from serein.matching.evidence import pack, unpack


def display_groups(findings, layers):
    buckets = defaultdict(list)
    order = {row["id"]: i for i, row in enumerate(findings)}
    for row in findings:
        a = row["assignment"]
        fid = row["id"]
        if not a.get("part_id") or not layers.get(fid, {}).get("intersection"):
            buckets[("single", fid)].append(row)
        else:
            buckets[(a["part_id"], a["name"], a["side"], row["damage_type"])].append(row)
    groups = []
    for rows in buckets.values():
        if len(rows) == 1:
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
    if len(group) == 1 or layer == "part":
        return layers[group[0]["id"]][layer]
    result = unpack(layers[group[0]["id"]][layer])
    for row in group[1:]:
        result |= unpack(layers[row["id"]][layer])
    return pack(result)


def summary(findings, layers):
    records = []
    for group in display_groups(findings, layers):
        if len(group) < 2:
            continue
        share = (
            combined(group, layers, "intersection")["area"] / combined(group, layers, "damage")["area"]
        )
        records.append(dict(ids=[r["id"] for r in group], share=share))
    return records
