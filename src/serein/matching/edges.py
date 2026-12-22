import math

import numpy as np
from scipy import ndimage


def supported_edge(mask, parts):
    """Look for a thin connected mark crossing the edge of a corroborated panel."""
    y, x = np.nonzero(mask)
    if not len(x) or min(np.ptp(x), np.ptp(y)) > 12:
        return None
    candidates = []
    for part, outline in parts:
        if not part.get("corroborated"):
            continue
        scale = math.sqrt(int(outline.sum()))
        if scale < 25:
            continue
        near = max(1, round(0.01 * scale))
        border = outline & ~ndimage.binary_erosion(outline, iterations=near)
        overlap = mask & outline
        touches = overlap & border
        if not touches.any():
            continue
        outside = mask & ~outline
        supported = outside & ndimage.binary_dilation(touches, iterations=near)
        if supported.any() and (overlap.sum() + supported.sum()) / len(x) >= 0.30:
            candidates.append((part, overlap, float(overlap.sum() / len(x))))
    return candidates[0] if len(candidates) == 1 else None


def front_seam_owners(mask, parts):
    """Link a scratch in the gap between front panel masks to the nearby panels."""
    y, x = np.nonzero(mask)
    if not len(x):
        return []
    radius = max(2, round(16 * math.sqrt(mask.size / (1024 * 768))))
    top, bottom = max(0, y.min() - radius), y.max() + radius + 1
    left, right = max(0, x.min() - radius), x.max() + radius + 1
    crop = np.s_[top:bottom, left:right]
    mark = mask[crop]
    candidates = {}
    for part, outline in parts:
        family = part.get("name")
        if family not in {"front_bumper", "headlight", "front_fender"}:
            continue
        panel = outline[crop]
        # A panel must touch the mark or come within two scaled pixels.
        if not panel.any():
            continue
        gap = ndimage.distance_transform_edt(~panel)[mark]
        if gap.min() > max(1, radius / 8):
            continue
        nearby = gap <= radius
        score = float(nearby.mean())
        if score < 0.12:
            continue
        previous = candidates.get(family)
        if previous is None or score > previous[0]:
            candidates[family] = (score, nearby, part, outline)
    if len(candidates) != 3 or np.logical_or.reduce(
        [nearby for _, nearby, _, _ in candidates.values()]
    ).mean() < 0.90:
        return []
    owners = []
    for _, _, part, outline in candidates.values():
        overlap = mask & outline
        owners.append((part, overlap, float(overlap.sum() / len(x))))
    return owners
