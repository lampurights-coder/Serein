from collections import defaultdict
from decimal import Decimal

import numpy as np


def ratio(n, d):
    return {"count": n, "total": d, "rate": n / d if d else None}


def summarize(rows):
    billed, set_of_trials, charges = set(), defaultdict(list), defaultdict(Decimal)
    unknown, unreviewed, coverage_total, coverage_n = 0, 0, 0, 0
    time_ms = []
    for row in rows:
        rid = row.get("attempt_id")
        if rid and rid not in billed:
            billed.add(rid)
            receipt = row.get("confirmed")
            if receipt:
                charges[receipt["currency"]] += Decimal(receipt["amount"])
            else:
                unknown += 1
        if row.get("elapsed_ms") is not None:
            time_ms.append(row["elapsed_ms"])
        unreviewed += row.get("decision") is None
        coverage_total += row.get("eligible_targets", 0)
        coverage_n += row.get("answered_targets", 0)
        if rid and not row.get("reused") and row.get("fresh_trial"):
            set_of_trials[row["case_id"]].append((rid, row.get("decision")))
    groups = [v for v in set_of_trials.values() if len(v) == 3 and len({r[0] for r in v}) == 3]
    stable = sum(len({str(r[1]) for r in g}) == 1 and g[0][1] is not None for g in groups)
    false_choices = [r for r in rows if r.get("known_false_option")]
    changes = [r for r in rows if r.get("changed") and r.get("correct") is not None]
    groups_by_confidence = {}
    for level in ("high", "medium"):
        adjudicated = [
            r for r in rows if r.get("confidence") == level and isinstance(r.get("correct"), bool)
        ]
        groups_by_confidence[level] = ratio(sum(r["correct"] for r in adjudicated), len(adjudicated))
    scores = [
        (r["probability"], r["correct"])
        for r in rows
        if isinstance(r.get("probability"), (int, float))
        and 0 <= r["probability"] <= 1
        and isinstance(r.get("correct"), bool)
    ]
    brier = float(np.mean([(p - int(correct)) ** 2 for p, correct in scores])) if scores else None
    return dict(
        calibration={"precision_by_group": groups_by_confidence, "brier": brier, "count": len(scores)},
        coverage=ratio(coverage_n, coverage_total),
        unreviewed=unreviewed,
        false_option=ratio(sum(r.get("accepted") == True for r in false_choices), len(false_choices)),
        harmful_changes=ratio(sum(r["correct"] is False for r in changes), len(changes)),
        stability=ratio(stable, len(groups)),
        confirmed={k: format(v, "f") for k, v in sorted(charges.items())},
        unconfirmed=unknown,
        p50_ms=float(np.percentile(time_ms, 50)) if time_ms else None,
        p95_ms=float(np.percentile(time_ms, 95)) if time_ms else None,
    )
