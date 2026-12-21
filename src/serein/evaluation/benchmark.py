"""Compare matched A/B local latency and sampled process VRAM records."""

import numpy as np


def benchmark(rows):
    pairs = list(rows)
    if not pairs:
        return {"status": "unmeasured"}

    def summaries(metric, percentile, limit):
        cohort = [(p["A"].get(metric), p["B"].get(metric)) for p in pairs]
        if any(a is None or b is None for a, b in cohort):
            return {"status": "unmeasured"}
        a, b = [float(np.percentile(column, percentile)) for column in zip(*cohort)]
        change = (b - a) / a if a > 0 else None
        return {
            "A": a,
            "B": b,
            "delta": change,
            "proposed_limit": limit,
            "within_limit": change <= limit if change is not None else None,
        }

    return {
        "matched_images": len(pairs),
        "local_p95_ms": summaries("local_ms", 95, 0.10),
        "peak_process_bytes": summaries("peak_process_bytes", 100, 0.05),
    }
