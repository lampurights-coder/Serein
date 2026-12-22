"""Select SAM part instances before YOLO fusion."""

import numpy as np


def select_sam_parts(items):
    """Keep the highest score for overlapping same-label masks, in input order."""
    kept = {}
    for i in sorted(range(len(items)), key=lambda i: -items[i][2]):
        _, label, _, mask = items[i]
        area = np.count_nonzero(mask)
        for other_label, other, other_area in kept.values():
            if label != other_label:
                continue
            shared = np.count_nonzero(mask & other)
            if shared >= 0.5 * (area + other_area - shared):
                break
        else:
            kept[i] = (label, mask, area)
    return [items[i] for i in sorted(kept)]
