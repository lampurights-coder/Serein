"""Create a readable owner report from offline evaluation output."""

import argparse
import json
from pathlib import Path

from .score import decision


def format_report(data):
    rows = ["# Serein held-out evaluation", "", "Authority remains in shadow.", ""]
    for kind, rules in sorted(data["per_type"].items()):
        rows.extend([f"## {kind}", ""])
        for legacy, report in rules.items():
            rows.append(f"- Legacy rule **{legacy}**, {report['groups']} independent groups")
            for version, metrics in report.get("by_variant", {}).items():
                f1 = metrics["f1"]
                label = f"{f1:.1%}" if f1 is not None else "insufficient"
                rows.append(
                    f"  - {version} has {metrics['tp']} matches, {metrics['fp']} false alarms, "
                    f"{metrics['fn']} misses and F1 of {label}"
                )
            ci = (report.get("intervals") or {}).get("C_minus_B")
            rows.append(
                f"  - 95% interval for C minus B is [{ci[0]:.2%}, {ci[1]:.2%}]"
                if ci
                else "  - The paired F1 interval has insufficient evidence"
            )
        rows.append("")
    rows.extend(["## Local and reviewed diagnostics", ""])
    for variant, counts in sorted(data.get("diagnostics", {}).items()):
        rows.append(
            f"- {variant} has {counts['failures']} failures and {counts['abstentions']} abstentions"
        )
        rows.append(
            f"  - Displacement proposals cover {counts['joint_proposed']} of {counts['joint_true']} true joints"
        )
        rows.append(
            f"  - {counts['joint_correct']} of {counts['joint_verified']} verified joints are correct"
        )
        rows.append(f"  - Missing-part errors {counts['missing_wrong']} of {counts['missing_total']}")
    review = data["review"]
    rows.extend(
        [
            "## Review and billing",
            "",
            f"- Unreviewed cases {review['unreviewed']}",
            f"- Calls with unconfirmed payment {review['unconfirmed']}",
        ]
    )
    for currency, amount in review["confirmed"].items():
        rows.append(f"- Confirmed payments {amount} {currency}")
    for metric in ("p50_ms", "p95_ms"):
        result = review[metric]
        rows.append(
            f"- {metric[:3]} review time {f'{result:.0f} ms' if result is not None else 'unmeasured'}"
        )
    for metric in ("coverage", "harmful_changes", "false_option", "stability"):
        ratio = review[metric]
        rows.append(
            f"- {metric.replace('_',' ')} {ratio['count']} of {ratio['total']}"
            if ratio["total"]
            else f"- {metric.replace('_',' ')} unmeasured"
        )
    groups = review["calibration"]["precision_by_group"]
    reasons = {
        kind: decision(
            result["any"],
            task="damage",
            independent_minimum=data.get("minimum_groups"),
            high_precision=groups["high"]["rate"],
            medium_precision=groups["medium"]["rate"],
            wrong_change_rate=review["harmful_changes"]["rate"],
        )
        for kind, result in data["per_type"].items()
    }
    rows.extend(["", "## Authority decisions", ""])
    rows.extend(f"- {kind} ? {reason}" for kind, reason in sorted(reasons.items()))
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    print(format_report(json.loads(args.results.read_text())), end="")
