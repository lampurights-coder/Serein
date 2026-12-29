"""Execute against the real project on the 3090. No GPU or network required."""

from pathlib import Path
import numpy as np
import pytest, os
import native_rules as native
from serein.matching import assignment, edges
from serein.inference import part_masks


def signature(result):
    rows, reason = result
    return [(p["id"], pixels.tobytes(), share) for p, pixels, share in rows], reason


def run():
    fusion_trials()
    from serein.matching import evidence

    rng = np.random.default_rng(141)
    names = [
        "hood",
        "trunk_lid",
        "rear_quarter_panel",
        "front_fender",
        "rear_bumper",
        "front_door",
        "rear_door",
        "tail_light",
        "front_bumper",
        "headlight",
    ]
    for i in range(450):
        shape = (int(rng.integers(12, 50)), int(rng.integers(15, 60)))
        mask = rng.random(shape) < rng.random()
        panels = []
        for j in range(int(rng.integers(1, 9))):
            outline = rng.random(shape) < rng.random()
            if j and rng.random() < 0.32:
                outline = panels[-1][1].copy()
            panels.append(
                (
                    dict(
                        id=j,
                        name=str(rng.choice(names)),
                        side=str(rng.choice(["unknown", "left", "right"])),
                        label_corroborated=bool(rng.integers(2)),
                        score=rng.random(),
                    ),
                    outline,
                )
            )
        for threshold in (0.15, 0.8):
            for damage in (None, "dent"):
                ref = assignment.direct_portions(
                    mask, panels, threshold, damage_type=damage
                )
                test = native.direct_portions(
                    mask, panels, threshold, damage_type=damage
                )
                assert signature(ref) == signature(test), (i, threshold, damage)
        crop = np.s_[1:-1, 2:-2]
        radius = int(rng.integers(1, 12))
        a, b = mask[crop], panels[0][1][crop]
        if a.any():
            packed = evidence.pack(a, (4, 6), (80, 80))
            assert native.pack(a, (4, 6), (80, 80)) == packed
            assert np.array_equal(evidence.unpack(packed), native.unpack(packed))
        assert np.array_equal(
            edges.near_seam(a, b, radius), native.near_seam(a, b, radius)
        ), i
        parts = [("SAM", p["name"], p["score"], m) for p, m in panels]
        assert [id(x) for x in native.select_sam_parts(parts)] == [
            id(x) for x in part_masks.select_sam_parts(parts)
        ]
    print("1800 ownership + 450 seam + 450 selection comparisons passed", flush=True)
    native.install()
    return int(
        pytest.main(
            [
                "-q",
                "-p",
                "no:cacheprovider",
                "tests/review/test_photo_matching.py",
                "tests/review/test_evidence.py",
                "tests/review/test_matching_v3.py",
                "tests/review/test_ambiguity.py",
                "tests/review/test_seams.py",
                "tests/review/test_ownership_contract.py",
                "tests/review/test_fragments.py",
                "tests/review/test_geometry.py",
                "tests/review/test_groups.py",
                "tests/review/test_provisional.py",
                "tests/review/test_panel_damage.py",
                "tests/review/test_source_comparison.py",
                "tests/review/test_foundation.py",
                "tests/review/test_scale.py",
            ]
        )
    )


def fusion_trials():
    from serein.settings import paths
    import importlib.util

    spec = importlib.util.spec_from_file_location("original_fusion", paths.fusion)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rng = np.random.default_rng(117)

    def compare(signature):
        parts, log, added = signature
        return (
            [(source, label, score, m.tobytes()) for source, label, score, m in parts],
            log,
            added.tobytes(),
        )

    shape = (64, 77)
    masks = [rng.random(shape) < q for q in [0.1, 0.25, 0.45, 0.8, 0.96]]
    masks.append(np.zeros(shape, dtype=bool))
    for k in range(300):
        sam = []
        yolo = []
        for source, rows, classes in [
            (
                "SAM",
                sam,
                [
                    "rear quarter panel",
                    "headlight",
                    "front door",
                    "hood",
                    "rear bumper",
                ],
            ),
            (
                "YOLO",
                yolo,
                [
                    "Left Quarter Panel",
                    "Right Headlight",
                    "Left Front Door",
                    "Hood Bonnet",
                    "Rear Bumper",
                ],
            ),
        ]:
            for j in range(int(rng.integers(0, 10))):
                label = str(rng.choice(classes))
                sample = masks[int(rng.integers(len(masks)))]
                jitter = sample ^ (rng.random(shape) < rng.choice([0, 0.02, 0.05, 0.1]))
                rows.append(
                    (source, label, float(rng.choice([0.7, 0.78, 0.93])), jitter)
                )
        if k == 1:
            im = np.zeros(shape, bool)
            im[16:42, 18:58] = True
            sam = [("SAM", "front door", 0.53, im)]
            ext = im.copy()
            ext[13:16, 18:58] = True
            ext[5:10, 5:9] = True
            yolo = [("YOLO", "Left Front Door", 0.76, ext)]
        expected = compare(module.fuse(yolo, sam, shape))
        got = compare(native.fuse(module, yolo, sam, shape))
        assert expected == got, (k, expected[1], got[1])
    print("300 SAM and YOLO fusion comparisons passed")
