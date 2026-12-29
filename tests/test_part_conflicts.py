"""Regression tests for fused parts, before damage association."""
import numpy as np
import pytest
from serein.inference.part_adjacency import correct_part_layout


def rectangle(x, width):
    mask = np.zeros((180, 320), dtype=bool)
    mask[25:155, x : x + width] = True
    return mask


def test_strong_panels_replace_a_weak_union_in_either_order():
    bumper = rectangle(15, 100)
    fender = rectangle(115, 185)
    sam = [
        ("SAM", "front bumper", 0.35, bumper | fender),
        ("SAM", "front bumper", 0.84, bumper),
        ("SAM", "front fender", 0.93, fender),
    ]
    view = {"view": "front-right", "score": 0.89}
    for order in (sam, sam[::-1]):
        kept, log = correct_part_layout(order, sam, [], view)
        assert len(kept) == 2 and len(log) == 1
        assert all(any(p is original for p in kept) for original in sam[1:])
    for yolo, v in (
        ([("YOLO", "front bumper", 0.87, bumper | fender)], view),
        ([], {"view": "rear", "score": 0.97}),
    ):
        assert correct_part_layout(sam, sam, yolo, v) == (sam, [])


@pytest.mark.parametrize(
    "scenario",
    [
        "quarter",
        "other-side",
        "both-supported",
        "no-anchor",
        "weak-margin",
        "no-yolo",
        "weak-view",
        "opposite-view",
    ],
)
def test_same_outline_requires_independent_support(scenario):
    surface = rectangle(135, 160)
    rival = "Right Rear Door" if scenario == "other-side" else "rear bumper"
    sam = [
        ("SAM", rival, 0.89 if scenario == "weak-margin" else 0.58, surface),
        ("SAM", "Left Quarter Panel", 0.92, surface.copy()),
    ]
    yolo = [("YOLO", "Left Quarter Panel", 0.90, surface.copy())]
    if scenario != "no-anchor":
        sam.append(("SAM", "rear door", 0.9, rectangle(10, 125)))
    if scenario == "both-supported":
        yolo.append(("YOLO", "rear bumper", 0.82, surface.copy()))
    if scenario == "no-yolo":
        yolo.clear()
    view = {
        "view": "left" if scenario == "quarter" else "front-left",
        "score": 0.98 if scenario in ("quarter", "opposite-view") else 0.45,
    }
    kept, log = correct_part_layout(sam, sam, yolo, view)
    if scenario in ("quarter", "weak-view"):
        assert kept == sam[1:] and log[0]["original"] == rival
    else:
        assert kept == sam and not log


@pytest.mark.parametrize(
    "parent,child,anchor",
    [
        ("rear door", "rear side window", "rear quarter panel"),
        ("rear bumper", "license plate", "rear wheel"),
        ("front bumper", "grille", "front wheel"),
        ("trunk lid", "rear windshield", "rear bumper"),
    ],
)
def test_nested_features_survive(parent, child, anchor):
    sam = [
        ("SAM", parent, 0.96, rectangle(120, 160)),
        ("SAM", child, 0.42, rectangle(125, 150)),
        ("SAM", anchor, 0.86, rectangle(10, 110)),
    ]
    yolo = [("YOLO", parent, 0.9, sam[0][3])]
    assert correct_part_layout(sam, sam, yolo, {"view": "left", "score": 0.9}) == (sam, [])


@pytest.mark.parametrize("mode", ["confirm", "uncertain", "disagree", "weak", "absent"])
def test_contained_fender_requires_independent_outline(mode):
    fender = rectangle(10, 125)
    bumper = rectangle(135, 140)
    broad = bumper | fender
    sam = [("SAM", "front bumper", 0.95, broad), ("SAM", "front fender", 0.97, fender)]
    yolo = [("YOLO", "front bumper", 0.40 if mode == "weak" else 0.50, rectangle(142, 133))]
    if mode == "disagree":
        yolo.append(("YOLO", "front bumper", 0.85, broad))
    if mode == "absent":
        yolo.clear()
    view = {"view": "front-right", "score": 0.7 if mode == "uncertain" else 0.96}
    result, log = correct_part_layout(sam, sam, yolo, view)
    if mode == "confirm":
        assert len(result) == 2 and len(log) == 1
        assert np.array_equal(result[0][3], bumper)
        assert result[1] is sam[1]
        assert np.array_equal(result[0][3] | result[1][3], broad)
        assert np.array_equal(broad, rectangle(10, 265))
    else:
        assert result == sam and not log
