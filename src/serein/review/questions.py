import re

from serein.matching.parts import part_family

LIMIT = 20
REGIONS = 4


def safe_codes(labels):
    return sorted(
        {code for label in labels if re.fullmatch(r"[a-z0-9_]+", code := part_family(label)[0])}
    )


def questions(local, taxonomy, contested=None, layers=None):
    candidates = []
    contested = contested or {}
    supported = safe_codes(taxonomy)
    for joint in local["joints"]:
        if joint["state"] == "candidate":
            candidates.append(
                dict(kind="joint", joint_id=joint["id"], priority=0, part_ids=joint["part_ids"])
            )
    for finding in local["findings"]:
        fid = finding["id"]
        if finding["damage_type"] == "missing part":
            candidates.append(
                dict(kind="missing", finding_id=fid, priority=1, part_code=finding["assignment"]["name"])
            )
            continue
        if finding["assignment"]["part_id"] is None:
            candidates.append(
                dict(kind="assign_part", finding_id=fid, priority=2, offered_codes=supported)
            )
        pid = finding["assignment"]["part_id"]
        offered = [name for name in contested.get(pid, []) if name in supported]
        if offered:
            candidates.append(
                dict(
                    kind="rename_part",
                    finding_id=fid,
                    priority=4,
                    offered_codes=offered,
                    part_code=finding["assignment"]["name"],
                )
            )
        candidates.append(
            dict(
                kind="damage",
                finding_id=fid,
                priority=3 if finding["agreement"] != "both" else 5,
                damage_type=finding["damage_type"],
                part_code=finding["assignment"]["name"],
            )
        )

    def order(question):
        fid = question.get("finding_id")
        area = (layers or {}).get(fid, {}).get("damage", {}).get("area", 0)
        fragment = 0 < area < 80
        return (fragment, question["priority"], -area, fid or question["joint_id"])

    ordered = sorted(candidates, key=order)
    selected = []
    crop_targets = set()
    for i, q in enumerate(ordered):
        key = q.get("finding_id") or q.get("joint_id")
        omitted = i >= LIMIT or (key not in crop_targets and len(crop_targets) >= REGIONS)
        if not omitted:
            crop_targets.add(key)
        selected.append(dict(q, target_id=f"T{i+1}", omitted_reason="budget" if omitted else None))
    return selected
