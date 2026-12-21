import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a, b):
    x, y, w, h = a
    l, t, bw, bh = b
    overlap = max(0, min(x + w, l + bw) - max(x, l)) * max(0, min(y + h, t + bh) - max(y, t))
    total = w * h + bw * bh - overlap
    return overlap / total if total > 0 else 0.0


def compatible(actual, predicted):
    if actual["part"] != predicted["part"]:
        return False
    known = actual.get("side")
    return known not in {"left", "right"} or known == predicted.get("side")


def match(reference, predictions, *, threshold=0.3, legacy="any", type_filter=None, part_filter=None):
    if legacy not in {"any", "all"}:
        raise ValueError("Legacy label rule must be any or all")
    ref = [
        row
        for row in reference
        if (type_filter is None or row["type"] == type_filter)
        and (part_filter is None or row["part"] == part_filter)
    ]
    pred = []
    for row in predictions:
        if part_filter is not None and row["part"] != part_filter:
            continue
        labels = row.get("type")
        options = labels if isinstance(labels, list) else [labels]
        if type_filter is not None:
            options = [k for k in options if k == type_filter]
        if legacy == "all":
            pred += [dict(row, type=k) for k in options]
        elif options:
            pred.append(dict(row, type=options))
    weight = np.zeros((len(ref), len(pred)))
    for i, a in enumerate(ref):
        for j, b in enumerate(pred):
            label_match = (
                a["type"] in b["type"] if isinstance(b["type"], list) else a["type"] == b["type"]
            )
            if label_match and compatible(a, b):
                value = iou(a["box"], b["box"])
                if value >= threshold:
                    weight[i, j] = 1 + value / (1 + min(len(ref), len(pred)))
    paired = [(i, j) for i, j in zip(*linear_sum_assignment(weight, maximize=True)) if weight[i, j] > 0]
    return dict(tp=len(paired), fp=len(pred) - len(paired), fn=len(ref) - len(paired), matched=paired)


def diagnostic_counts(reference, predictions, joint_truth, joints, missing_truth, missing):
    waiting = lambda row: tuple(sorted(row["parts"]))
    truth = {waiting(row): set(row["displaced"]) for row in joint_truth}
    proposed = {waiting(row) for row in joints}
    verified = {waiting(row): set(row["displaced"]) for row in joints if row["state"] == "verified"}
    hit = sum(bool(truth.get(pair)) and truth[pair] == members for pair, members in verified.items())
    actual = {row["target"]: row["state"] for row in missing_truth}
    outcomes = {row["target"]: row["state"] for row in missing}
    return dict(
        joint_proposed=sum(key in proposed for key in truth if truth[key]),
        joint_true=sum(bool(value) for value in truth.values()),
        joint_verified=len(verified),
        joint_correct=hit,
        missing_total=len(actual),
        missing_wrong=sum(outcomes.get(k) != v for k, v in actual.items()),
        side_unknown=sum(r.get("side") not in {"left", "right", "na"} for r in predictions),
        parts_without_assignment=sum(not r.get("part") for r in predictions),
        true_labels=len(reference),
    )
