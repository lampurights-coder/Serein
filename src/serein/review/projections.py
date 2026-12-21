from copy import deepcopy


def validate_projection(local, comparison):
    original = {row["id"]: row for row in local["findings"]}
    compared = {row["id"]: row for row in comparison["findings"]}
    if set(original) != set(compared) or len(compared) != len(comparison["findings"]):
        raise ValueError("Comparison must retain the original findings")
    for fid, before in original.items():
        after = compared[fid]
        for field in ("side", "part_id", "share"):
            if before["assignment"][field] != after["assignment"][field]:
                raise ValueError(f"Comparison changed local {field}")
        for field in ("agreement", "evidence_ids", "defect_id"):
            if before[field] != after[field]:
                raise ValueError(f"Comparison changed local {field}")
    parts = {p["id"] for p in local["parts"]}
    for joint in comparison["joints"]:
        if not set(joint["displaced_ids"]) <= set(joint["part_ids"]) <= parts:
            raise ValueError("Unknown joint member")


def dispute(finding, reason):
    change = deepcopy(finding)
    change.update(review="disputed", reason=reason)
    if finding["agreement"] == "both":
        change["damage_confidence"] = "medium"
    return change


def apply(local, answers, unresolved):
    compared = deepcopy(local)
    index = {row["id"]: i for i, row in enumerate(compared["findings"])}
    joints = {joint["id"]: joint for joint in compared["joints"]}
    part_names = {p["id"]: p["name"] for p in compared["parts"]}
    open_parts = set()
    votes = {}
    for question, row in answers:
        if question["kind"] != "rename_part":
            continue
        pid = compared["findings"][index[question["finding_id"]]]["assignment"]["part_id"]
        if pid:
            vote = (
                row["part_code"] if row["verdict"] == "rename" and row["confidence"] == "high" else None
            )
            votes.setdefault(pid, set()).add(vote)
    for question, _ in unresolved:
        if question["kind"] == "rename_part":
            pid = compared["findings"][index[question["finding_id"]]]["assignment"]["part_id"]
            votes.setdefault(pid, set()).add(None)
    for part in compared["parts"]:
        choices = votes.get(part["id"], set())
        if len(choices) == 1 and None not in choices:
            part["name"] = next(iter(choices))
            for finding in compared["findings"]:
                if finding["assignment"]["part_id"] == part["id"]:
                    finding["assignment"].update(name=part["name"], source="luna")
        elif len(choices) > 1:
            for finding in compared["findings"]:
                if (
                    finding["assignment"]["part_id"] == part["id"]
                    and finding["id"] not in compared["review_queue"]
                ):
                    compared["review_queue"].append(finding["id"])
    for question, row in sorted(answers, key=lambda pair: pair[0]["kind"] != "missing"):
        fid = question.get("finding_id")
        verdict = row["verdict"]
        reason = row["reason"].replace("_", " ")
        if fid:
            finding = compared["findings"][index[fid]]
            assignment = finding["assignment"]
            if verdict == "dispute":
                compared["findings"][index[fid]] = dispute(finding, reason)
            elif verdict == "assign" and assignment["part_id"] is None:
                assignment.update(name=row["part_code"], source="luna", confidence="medium")
                compared["unassigned"] = [i for i in compared["unassigned"] if i != fid]
            elif verdict == "rename" and row["confidence"] == "medium":
                if fid not in compared["review_queue"]:
                    compared["review_queue"].append(fid)
                finding["reason"] = "Proposed part name needs review: " + row["part_code"]
            elif verdict == "visible":
                if finding["review"] != "disputed":
                    finding.update(review="confirmed")
            elif question["kind"] == "missing":
                if verdict in {"open", "occluded", "out_of_frame", "no_fitment_evidence"}:
                    finding.update(review="note", reason=reason)
                    compared["notes"].append(fid)
                    expected = assignment["name"]
                    if verdict == "open" and expected in {"hood", "trunk_lid"}:
                        open_parts.add(expected)
                elif verdict == "missing":
                    finding.update(review="confirmed", reason=reason)
            elif verdict == "unclear":
                if finding["review"] not in {"confirmed", "disputed"}:
                    finding.update(review="inconclusive", reason=reason)
                if fid not in compared["review_queue"]:
                    compared["review_queue"].append(fid)
        elif question["kind"] == "joint":
            joint = joints[question["joint_id"]]
            opened = any(part_names.get(member) in open_parts for member in joint["part_ids"])
            if opened and (
                verdict != "present" or row["reason"] in {"visible_gap", "panel_open", "other", "none"}
            ):
                joint.update(state="rejected", reason="Gap explained by an open panel", displaced_ids=[])
            elif verdict == "absent":
                joint.update(state="rejected", reason=reason, displaced_ids=[])
            elif verdict == "present" and row["displaced"] != "unclear":
                a, b = joint["part_ids"]
                joint.update(
                    state="verified",
                    reason=reason,
                    displaced_ids={"a": [a], "b": [b], "both": [a, b]}[row["displaced"]],
                )
            else:
                joint.update(state="unclear", reason=reason, displaced_ids=[])
    for joint in joints.values():
        if joint["state"] == "candidate" and any(
            part_names.get(member) in open_parts for member in joint["part_ids"]
        ):
            joint.update(state="rejected", reason="Gap explained by an open panel", displaced_ids=[])
    for question, reason in unresolved:
        fid = question.get("finding_id")
        if fid and fid not in compared["review_queue"]:
            compared["review_queue"].append(fid)
            finding = compared["findings"][index[fid]]
            if finding["review"] == "proposed":
                finding.update(review="unreviewed", reason=reason)
    validate_projection(local, compared)
    return compared
