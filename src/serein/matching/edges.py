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


def seam_radius(pixel_count):
    return max(2, round(24 * math.sqrt(pixel_count / (1024 * 768))))


def seam_window(mask, y, x):
    radius = seam_radius(mask.size)
    top, bottom = max(0, y.min() - radius), y.max() + radius + 1
    left, right = max(0, x.min() - radius), x.max() + radius + 1
    return np.s_[top:bottom, left:right], radius


def near_seam(mark, panel, radius):
    if not panel.any():
        return np.zeros(int(mark.sum()), dtype=bool)
    return ndimage.distance_transform_edt(~panel)[mark] <= radius


def seam_region(mask, outline):
    """Return seam pixels in reach of one linked panel for the per-part display."""
    y, x = np.nonzero(mask)
    visible = np.zeros_like(mask)
    if len(x):
        crop, radius = seam_window(mask, y, x)
        visible[crop][mask[crop]] = near_seam(mask[crop], outline[crop], radius)
    return visible


def seam_owners(mask, parts):
    """Find part masks alongside a seam using the same scaled search as the preview."""
    y, x = np.nonzero(mask)
    if not len(x):
        return []
    crop, radius = seam_window(mask, y, x)
    mark = mask[crop]
    candidates = []
    for part, outline in parts:
        panel = outline[crop]
        if not panel.any():
            continue
        nearby = float(np.mean(near_seam(mark, panel, radius)))
        if nearby >= 0.01:
            candidates.append((nearby, part, outline))

    # Keep different physical parts. Collapse only coincident masks with the same label and side.
    owners = []
    kept = []
    for _, part, outline in sorted(candidates, key=lambda row: -row[0]):
        if any(
            part.get("name") == other.get("name")
            and part.get("side") == other.get("side")
            and np.count_nonzero(outline & other_mask) >= 0.90 * np.count_nonzero(outline | other_mask)
            for other, other_mask in kept
        ):
            continue
        kept.append((part, outline))
        overlap = mask & outline
        owners.append((part, overlap, float(overlap.sum() / len(x))))
    # A nested front/rear prediction on identical pixels is not a neighbor.
    owners = [
        row for row in owners
        if not any(
            {row[0].get("name"), other.get("name")} == {"front_fender", "rear_quarter_panel"}
            and 0 < row[2] < share and not np.any(row[1] & ~hit)
            for other, hit, share in owners
        )
    ]
    # With two clear intersections, extra parts must follow the seam rather
    # than just touch one tip. Preserve the gap search for sparse masks.
    if sum(share >= 0.15 for _, _, share in owners) >= 2:
        proximity = {p["id"]: near for near, p, _ in candidates}
        owners = [row for row in owners if row[2] >= 0.15 or proximity[row[0]["id"]] >= 0.50]
    return owners
