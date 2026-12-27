"""Score gates before damage matching. Only a seam can promote a weak scratch."""

import numpy as np
from scipy import ndimage

from .assignment import scratch_owners
from .parts import part_family

SPECIAL_CONF = 0.165


def selected_masks(pred, parts, threshold):
    """Low scores qualify only for missing parts and supported seam components."""
    outlines = []
    for i, (_, label, _, mask) in enumerate(parts):
        name, side = part_family(label)
        outlines.append((dict(id=i, name=name, side=side), mask))
    for label, (_, scores, masks) in pred.items():
        for score, mask in zip(scores.tolist(), masks[:, 0].numpy()):
            if not mask.any():
                continue
            if score >= threshold or (label in {"missing part", "dislocation"} and score >= SPECIAL_CONF):
                yield float(score), label, mask
            elif label == "scratch" and score >= SPECIAL_CONF:
                labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
                for index in range(1, count + 1):
                    component = labels == index
                    owners = scratch_owners(component, outlines, False)
                    if owners[0][3] == "seam_supported" and any(o[2] for o in owners):
                        yield float(score), "dislocation", component
