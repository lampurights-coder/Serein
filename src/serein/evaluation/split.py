from collections import Counter
from hashlib import sha256


def grouped_split(cases, seed=6003, holdout_fraction=0.40):
    if not 0 < holdout_fraction < 1:
        raise ValueError("Holdout fraction must be between zero and one")
    eligible = sorted(
        {c.vehicle_case_group for c in cases if c.allowed_holdout()},
        key=lambda k: (sha256(f"{seed}:{k}".encode()).hexdigest(), k),
    )
    excluded = {c.vehicle_case_group for c in cases if not c.allowed_holdout()}
    eligible = [g for g in eligible if g not in excluded]
    n = (
        min(len(eligible) - 1, max(1, round(holdout_fraction * len(eligible))))
        if len(eligible) > 1
        else 0
    )
    holdout = set(eligible[:n])
    return {c.id: "holdout" if c.vehicle_case_group in holdout else "tuning" for c in cases}


def quotas(cases, assignments, targets):
    count = Counter()
    for case in cases:
        if assignments.get(case.id) == "holdout":
            count.update({item["type"] for item in case.reference_human_labels})
    return {k: {"actual": count[k], "target": need} for k, need in targets.items()}
