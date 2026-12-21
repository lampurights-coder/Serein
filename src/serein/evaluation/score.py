from collections import defaultdict
import numpy as np

from .match import match


def fraction(n, d):
    return n / d if d else None


def metrics(counts):
    tp, fp, fn = counts
    return dict(
        tp=int(tp),
        fp=int(fp),
        fn=int(fn),
        precision=fraction(tp, tp + fp),
        recall=fraction(tp, tp + fn),
        f1=fraction(2 * tp, 2 * tp + fp + fn),
    )


def compare(cases, recorded, kind, *, trials=10_000, seed=6003, legacy="any"):
    counts = defaultdict(lambda: np.zeros((3, 3), dtype=int))
    for case in cases:
        group = counts[case.vehicle_case_group]
        for i, name in enumerate(("A", "B", "C")):
            rows = match(
                case.reference_human_labels, recorded[case.id][name], legacy=legacy, type_filter=kind
            )
            group[i] += [rows[k] for k in ("tp", "fp", "fn")]
    if not counts:
        return {"status": "insufficient", "groups": 0}
    values = np.array(list(counts.values()))
    total = values.sum(axis=0)
    by_variant = {name: metrics(total[i]) for i, name in enumerate(("A", "B", "C"))}
    rng = np.random.default_rng(seed)
    samples = []
    # Batch resampling to bound transient memory on large holdouts.
    for begin in range(0, trials, 256):
        indices = rng.integers(0, len(values), size=(min(256, trials - begin), len(values)))
        pooled = values[indices].sum(axis=1)
        den = 2 * pooled[:, :, 0] + pooled[:, :, 1] + pooled[:, :, 2]
        defined = (den > 0).all(axis=1)
        f1 = 2 * pooled[defined, :, 0] / den[defined, :]
        samples.extend(zip(f1[:, 2] - f1[:, 1], f1[:, 1] - f1[:, 0]))
    intervals = None
    if 2 <= len(values) and len(samples) >= 0.95 * trials:
        bounds = np.percentile(samples, [2.5, 97.5], axis=0)
        intervals = {"C_minus_B": bounds[:, 0].tolist(), "B_minus_A": bounds[:, 1].tolist()}
    return dict(
        status="measured" if intervals else "insufficient",
        groups=len(values),
        by_variant=by_variant,
        intervals=intervals,
        defined_draws=len(samples),
        requested_draws=trials,
    )


def decision(
    results,
    *,
    task,
    independent_minimum,
    high_precision,
    medium_precision,
    wrong_change_rate,
    calibration_delta=None,
):
    if not independent_minimum or results.get("groups", 0) < independent_minimum:
        return "insufficient independent groups"
    if None in (high_precision, medium_precision, wrong_change_rate):
        return "insufficient adjudication"
    if high_precision < 0.95 or medium_precision < 0.80 or wrong_change_rate > 0.05:
        return "failed accuracy or harmful-change limit"
    if task == "confidence":
        # Changes to labels cannot improve instance F1 when detections stay fixed.
        return (
            "calibration criterion requires owner approval"
            if calibration_delta is not None
            else "insufficient calibration evidence"
        )
    lower = (results.get("intervals") or {}).get("C_minus_B")
    if lower is None or not results.get("by_variant", {}).get("B", {}).get("tp", 0) + results.get(
        "by_variant", {}
    ).get("B", {}).get("fp", 0):
        return "missing evidence or baseline"
    return "eligible for owner approval" if lower[0] > 0 else "no supported F1 gain"
