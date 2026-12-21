"""Calculate owner-facing results from frozen A/B/C files."""

import argparse
from collections import Counter
import json
from pathlib import Path

from .cases import Case
from .reviews import summarize
from .match import diagnostic_counts, match
from .score import compare
from .split import grouped_split, quotas


def evaluate(data):
    cases = [Case(**r) for r in data["cases"]]
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("Duplicate case ID")
    seed = data.get("seed", 6003)
    groups = grouped_split(cases, seed)
    holdout = [c for c in cases if groups[c.id] == "holdout"]
    recorded = {}
    diag = {variant: Counter() for variant in ("A", "B", "C")}
    by_part = {variant: {} for variant in ("A", "B", "C")}
    for case in holdout:
        source = data["recorded"].get(case.id, {})
        if not {"A", "B", "C"} <= set(source):
            raise ValueError("Missing A/B/C results for " + case.id)
        normalized = {}
        for variant, item in source.items():
            if variant not in ("A", "B", "C") and variant not in data.get("authorized_variants", []):
                raise ValueError("Optional variant has no recorded authorization")
            item = {"findings": item} if isinstance(item, list) else (item or {"failure": "unavailable"})
            normalized[variant] = item.get("findings", [])
            if variant not in diag:
                diag[variant], by_part[variant] = Counter(), {}
            diag[variant].update(
                diagnostic_counts(
                    case.reference_human_labels,
                    normalized[variant],
                    case.reference_joints,
                    item.get("joints", []),
                    case.reference_missing,
                    item.get("missing", []),
                )
            )
            diag[variant]["failures"] += int(bool(item.get("failure")))
            diag[variant]["abstentions"] += int(bool(item.get("abstained")))
            parts = {
                r["part"] for r in (*case.reference_human_labels, *normalized[variant]) if r.get("part")
            }
            for part in parts:
                result = match(case.reference_human_labels, normalized[variant], part_filter=part)
                by_part[variant].setdefault(part, Counter()).update(
                    {k: result[k] for k in ("tp", "fp", "fn")}
                )
        recorded[case.id] = normalized
    kinds = sorted({row["type"] for case in holdout for row in case.reference_human_labels})
    return dict(
        seed=seed,
        group_split=groups,
        model_manifest=data.get("model_manifest"),
        minimum_groups=data.get("owner_approved_minimum_groups"),
        authority="shadow",
        diagnostics=diag,
        per_part=by_part,
        quotas=quotas(cases, groups, data.get("quota_targets", {})),
        per_type={
            k: {rule: compare(holdout, recorded, k, seed=seed, legacy=rule) for rule in ("any", "all")}
            for k in kinds
        },
        review=summarize(data.get("review", [])),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recorded_manifest", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(evaluate(json.loads(args.recorded_manifest.read_text())), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
