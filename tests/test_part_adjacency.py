import numpy as np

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
