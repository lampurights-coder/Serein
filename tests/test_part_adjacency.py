import numpy as np
import pytest

from serein.inference.part_adjacency import correct_part_layout


def test_rear_corner_uses_panel_neighbors_and_preserves_the_bumper():
    def rectangle(top, bottom, left, right):
        mask = np.zeros((300, 400), dtype=bool)
        mask[top:bottom, left:right] = True
        return mask

    lamp = rectangle(12, 90, 155, 300)
    bumper = rectangle(216, 296, 150, 335) | rectangle(80, 216, 309, 335)
    quarter = rectangle(90, 216, 152, 309)
    hatch = rectangle(10, 280, 5, 146)
    wrong_door = rectangle(11, 280, 5, 146)
    sam = [
        ("SAM", "tail light", .95, lamp),
        ("SAM", "rear bumper", .95, bumper),
        ("SAM", "rear quarter panel", .55, quarter),
        ("SAM", "rear quarter panel", .92, hatch),
        ("SAM", "rear door", .64, wrong_door),
    ]
    yolo = [("YOLO", "Right Taillight", .33, lamp), ("YOLO", "Right Headlight", .62, lamp)]
    fused = sam[1:] + yolo[1:] + [
        ("SAM+YOLO", "Right Taillight", .33, lamp),
        ("SAM+YOLO", "Right Quarter Panel", .35, quarter | bumper),
    ]
    view = {"view": "rear-right", "score": .79}
    result, corrections = correct_part_layout(fused, sam, yolo, view)
    parts = {label: mask for _, label, _, mask in result}
    assert list(sorted(parts)) == ["Right Quarter Panel", "Right Taillight", "rear bumper", "trunk lid"]
    for name, expected in (("Right Quarter Panel", quarter), ("Right Taillight", lamp),
                           ("rear bumper", bumper), ("trunk lid", hatch)):
        assert np.array_equal(parts[name], expected)
    assert len(corrections) == 3
    result, corrections = correct_part_layout(fused, sam, yolo[1:], view)
    assert result == fused and corrections == []


def _rectangle(top, bottom, left, right):
    mask = np.zeros((120, 180), dtype=bool)
    mask[top:bottom, left:right] = True
    return mask


def _corner(end="front"):
    other = "rear" if end == "front" else "front"
    wheel = _rectangle(70, 115, 50, 100)
    return [
        ("SAM", end + " wheel", .92, wheel),
        ("SAM", other + " wheel", .97, wheel.copy()),
        ("SAM", "front fender" if end == "front" else "rear quarter panel",
         .96, _rectangle(25, 70, 15, 115)),
        ("SAM", end + " bumper", .87, _rectangle(70, 115, 100, 150)),
        ("SAM", "trunk lid" if end == "front" else "hood", .31, _rectangle(25, 70, 115, 150)),
    ]


@pytest.mark.parametrize("view,end", [
    ("front", "front"), ("front-left", "front"), ("front-right", "front"),
    ("rear", "rear"), ("rear-left", "rear"), ("rear-right", "rear"),
    ("left", "front"), ("left", "rear"), ("right", "front"), ("right", "rear"),
])
def test_only_existing_labels_with_local_support_survive(view, end):
    parts = _corner(end)
    # A separate wheel must survive even when the same label is wrong elsewhere.
    parts.append((*parts[1][:3], _rectangle(70, 115, 1, 32)))
    result, log = correct_part_layout(parts, parts, [], {"view": view, "score": .99})
    expected = [parts[i] for i in (0, 2, 3, 5)]
    assert len(result) == len(expected)
    assert all(a is b for a, b in zip(result, expected))
    assert {row["original"] for row in log} == {parts[1][1], parts[4][1]}
    assert all(row["evidence"] and row["action"] == "suppress" for row in log)


@pytest.mark.parametrize("view,score", [("other", .99), ("front", .79), ("rear", .95), ("right", 0)])
def test_no_suppression_when_view_is_unreliable_or_conflicts(view, score):
    parts = _corner()
    assert correct_part_layout(parts, parts, [], {"view": view, "score": score}) == (parts, [])


def test_keep_disputed_labels_when_second_model_supports_them():
    parts = _corner()
    yolo = [("YOLO", label, .84, mask) for _, label, _, mask in (parts[1], parts[4])]
    assert correct_part_layout(parts, parts, yolo, {"view": "front-right", "score": .99}) == (parts, [])


def test_one_neighbor_needs_model_confirmation_and_opposite_sides_do_not_compete():
    parts = _corner()[:3]
    view = {"view": "left", "score": .98}
    assert correct_part_layout(parts, parts, [], view) == (parts, [])
    yolo = [("YOLO", "Left Front Wheel", .90, parts[0][3])]
    result, log = correct_part_layout(parts, parts, yolo, view)
    assert result == [parts[0], parts[2]]
    assert log[0]["original"] == "rear wheel"
    parts[0] = ("SAM", "left front wheel", .92, parts[0][3])
    parts[1] = ("SAM", "right rear wheel", .97, parts[1][3])
    assert correct_part_layout(parts, parts, yolo, view) == (parts, [])


def test_two_real_ends_and_conflicting_neighbors_are_preserved():
    parts = _corner()
    parts[4] = ("SAM", "trunk lid", .92, parts[4][3])
    parts.append(("SAM", "rear quarter panel", .93, _rectangle(70, 115, 5, 50)))
    assert correct_part_layout(parts, parts, [], {"view": "right", "score": .98}) == (parts, [])
