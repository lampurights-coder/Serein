"""Conservative geometric proposals for known neighboring panels."""

from itertools import combinations
import math

import numpy as np

from serein.matching.evidence import unpack

NEIGHBORS = {
    frozenset(pair)
    for pair in (
        ("front_fender", "front_bumper"),
        ("front_fender", "hood"),
        ("headlight", "front_bumper"),
        ("front_fender", "front_door"),
        ("rear_quarter_panel", "rear_bumper"),
        ("rear_quarter_panel", "rear_door"),
        ("trunk_lid", "rear_bumper"),
        ("hood", "grille"),
        ("grille", "front_bumper"),
    )
}


def facing(a, b, axis):
    """Scan from the inward edge of each mask on the axis between panel centers."""
    a, b = (a, b) if axis == 0 else (a.T, b.T)
    positions = np.flatnonzero(a.any(axis=1) & b.any(axis=1))
    if len(positions) < 8:
        return None
    ay, ax = np.nonzero(a)
    by, bx = np.nonzero(b)
    if ax.mean() > bx.mean():
        a, b = b, a
    left = a.shape[1] - 1 - np.argmax(a[positions, ::-1], axis=1)
    right = np.argmax(b[positions, :], axis=1)
    return positions, left, right, right - left - 1


def proposals(parts):
    result = []
    masks = {p["id"]: unpack(p["mask"]) for p in parts}
    for first, second in combinations(parts, 2):
        if frozenset((first["name"], second["name"])) not in NEIGHBORS:
            continue
        if {first["side"], second["side"]} == {"left", "right"}:
            continue
        a, b = masks[first["id"]], masks[second["id"]]
        if (a & b).any() or any(
            m[0, :].any() or m[-1, :].any() or m[:, 0].any() or m[:, -1].any() for m in (a, b)
        ):
            continue
        y1, x1 = np.nonzero(a)
        y2, x2 = np.nonzero(b)
        axis = 0 if abs(x1.mean() - x2.mean()) >= abs(y1.mean() - y2.mean()) else 1
        samples = facing(a, b, axis)
        if samples is None:
            continue
        indices, near, far, gap = samples
        scale = math.sqrt(min(len(x1), len(x2)))
        baseline = float(np.quantile(gap, 0.25))
        low, high = max(2, scale * 0.04), max(8, scale * 0.45)
        # A uniform empty space alone can be perspective or a missing segmentation.
        jumped = (gap - baseline >= low) & (gap <= high)
        array_indices = np.flatnonzero(jumped)
        for run in np.split(array_indices, np.flatnonzero(np.diff(indices[array_indices]) > 1) + 1):
            if len(run) < max(4, round(0.12 * len(indices))):
                continue
            x0, x1 = int(near[run].min()), int(far[run].max()) + 1
            y0, y1 = int(indices[run].min()), int(indices[run].max()) + 1
            box = [x0, y0, x1 - x0, y1 - y0] if axis == 0 else [y0, x0, y1 - y0, x1 - x0]
            result.append(
                dict(
                    id=f"J{len(result)+1}",
                    part_ids=[first["id"], second["id"]],
                    displaced_ids=[],
                    state="candidate",
                    reason="Local gap changes along the facing edge",
                    box=box,
                    evidence_ids=sorted(set(first["evidence_ids"] + second["evidence_ids"])),
                )
            )
    return result
