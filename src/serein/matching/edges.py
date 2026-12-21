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
