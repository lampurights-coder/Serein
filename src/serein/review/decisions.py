from collections import defaultdict

VERDICTS = {
    "damage": {"visible", "dispute", "unclear"},
    "assign_part": {"assign", "unclear"},
    "rename_part": {"rename", "keep", "unclear"},
    "joint": {"present", "absent", "unclear"},
    "missing": {"missing", "open", "occluded", "out_of_frame", "no_fitment_evidence", "unclear"},
}
REASONS = {
    "background",
    "exposed_mount",
    "empty_mount",
    "visible_gap",
    "reflection",
    "seam",
    "trim",
    "other",
    "poor_view",
    "hanging",
    "sticker",
    "panel_open",
    "none",
    "occlusion",
}
DISPUTES = {"sticker", "reflection", "seam", "trim", "background"}
FIELDS = {"target_id", "kind", "verdict", "confidence", "part_code", "displaced", "reason"}


def valid(question, row):
    if set(row) != FIELDS or row["kind"] != question["kind"]:
        return False
    kind, verdict = question["kind"], row["verdict"]
    if any(not isinstance(row[k], str) for k in FIELDS - {"part_code"}):
        return False
    if verdict not in VERDICTS[kind] or row["reason"] not in REASONS:
        return False
    expected = {"unknown"} if verdict == "unclear" else {"medium", "high"}
    if row["confidence"] not in expected:
        return False
    if verdict in {"assign", "rename"}:
        if row["part_code"] not in question.get("offered_codes", []):
            return False
    elif row["part_code"] is not None:
        return False
    if (kind, verdict) == ("joint", "present"):
        return row["displaced"] in {"a", "b", "both", "unclear"}
    if row["displaced"] != "na":
        return False
    if verdict == "missing":
        return row["reason"] in {"exposed_mount", "empty_mount"}
    return verdict != "dispute" or row["reason"] in DISPUTES


def validate(payload, questions):
    answers = payload.get("answers") if isinstance(payload, dict) else None
    by_id = defaultdict(list)
    for row in answers if isinstance(answers, list) else ():
        if isinstance(row, dict) and isinstance(row.get("target_id"), str):
            by_id[row["target_id"]].append(row)
    accepted, unresolved = [], []
    for question in questions:
        target = question["target_id"]
        rows = by_id[target]
        if not question["omitted_reason"] and len(rows) == 1 and valid(question, rows[0]):
            accepted.append((question, rows[0]))
        else:
            reason = question["omitted_reason"] or ("missing_answer" if not rows else "invalid_answer")
            unresolved.append((question, reason))
    return accepted, unresolved
