"""Replay the real masks from 040493.jpg through damage and part matching."""

import io
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from serein.matching.evidence import unpack
from serein.matching.snapshot import build, read_snapshot

PHOTO_CASE = Path(__file__).with_name("cases") / "040493.json"

# Index confirmed assignments by the model observations that produced the finding.
# The UI's finding numbers can change independently of ownership.
EXPECTED = {
    ("swin-1",): ("broken taillight", "tail_light", "Left Taillight", 1.0),
    ("swin-2",): ("paint damage", "rear_quarter_panel", "Left Quarter Panel", 1.0),
    ("swin-3",): ("paint damage", "rear_quarter_panel", "Left Quarter Panel", 136 / 153),
    ("damage_sam-1",): ("scratch", "rear_quarter_panel", "Left Quarter Panel", 1.0),
    ("damage_sam-2", "swin-4"): ("scratch", "rear_quarter_panel", "Left Quarter Panel", 1.0),
}


def rebuild_inspection(case):
    saved = case["saved"]
    raw_parts = defaultdict(list)
    damage = defaultdict(list)
    # Evidence is stored sorted by content. Replay it in the original model order.
    for row in sorted(saved["evidence"], key=lambda row: row["source_ordinal"]):
        role = row["source_role"]
        mask = unpack(row["binary_mask"])
        label, score = row["native_class"], row["full_score"]
        if role.startswith("parts_"):
            source = "SAM" if role == "parts_sam" else "YOLO"
            raw_parts[role].append((source, label, score, mask))
        else:
            x, y, w, h = row["bounding_box"]
            detection = {"damage": label, "score": score, "box_xywh": [x, y, w, h]}
            damage[role].append((detection, mask[y : y + h, x : x + w]))

    fused = [
        (part["source"], part["label"], part["score"], unpack(part["mask"]))
        for part in case["fused_parts"]
    ]
    # Matching consumes the masks and frame dimensions. Use a blank image for the
    # snapshot builder so the fixture contains no photo pixels.
    image = Image.new("RGB", tuple(saved["transform"]["working"]))
    placeholder = io.BytesIO()
    image.save(placeholder, format="PNG")
    snapshot, _ = build(
        image, (raw_parts, fused, damage), placeholder.getvalue(), saved["transform"]["rotation"]
    )
    return snapshot


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_040493_damage_keeps_its_part_assignment(entry):
    case = json.loads(PHOTO_CASE.read_text(encoding="utf-8"))
    saved = case["saved"]
    if entry == "new_inspection":
        snapshot = rebuild_inspection(case)
    else:
        snapshot, _ = read_snapshot(json.dumps(saved))

    context = f"{case['photo']} ({entry})"
    findings = snapshot["local"]["findings"]
    by_evidence = {tuple(sorted(row["evidence_ids"])): row for row in findings}
    assert len(findings) == len(by_evidence), f"{context}: duplicate findings for the same evidence"
    assert by_evidence.keys() == EXPECTED.keys(), f"{context}: the set of damage findings changed"

    old_masks = {
        tuple(sorted(row["evidence_ids"])): unpack(saved["layers"][row["id"]]["damage"])
        for row in saved["local"]["findings"]
    }
    fused_masks = {part["label"]: unpack(part["mask"]) for part in case["fused_parts"]}
    for evidence, (damage_type, part, fused_label, coverage) in EXPECTED.items():
        row = by_evidence[evidence]
        label = f"{context}, {damage_type} ({', '.join(evidence)})"
        assignment = row["assignment"]
        assert assignment["name"] == part and assignment["side"] == "left", (
            f"{label}: expected left {part.replace('_', ' ')}, got {assignment}"
        )
        assert row["damage_type"] == damage_type, f"{label}: damage type changed"
        assert row["ownership_state"] == "direct", f"{label}: lost direct ownership"
        assert assignment["share"] == pytest.approx(coverage), f"{label}: wrong damage overlap"

        layer = snapshot["layers"][row["id"]]
        damage_mask, part_mask = old_masks[evidence], fused_masks[fused_label]
        assert np.array_equal(unpack(layer["damage"]), damage_mask), f"{label}: damage mask changed"
        assert np.array_equal(unpack(layer["part"]), part_mask), f"{label}: wrong part outline"
        assert np.array_equal(unpack(layer["intersection"]), damage_mask & part_mask), (
            f"{label}: wrong intersection overlay"
        )

    assert not snapshot["local"]["unassigned"], f"{context}: unassigned findings remain"


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_004197_dents_on_left_quarter_panel(entry):
    case = json.loads(PHOTO_CASE.with_name("004197.json").read_text(encoding="utf-8"))
    saved = case["saved"]
    if entry == "new_inspection":
        snapshot = rebuild_inspection(case)
    else:
        snapshot, _ = read_snapshot(json.dumps(saved))
    panel = next(unpack(p["mask"]) for p in case["fused_parts"] if p["label"] == "Left Quarter Panel")
    findings = {row["id"]: row for row in snapshot["local"]["findings"]}
    assert set(findings) == {row["id"] for row in saved["local"]["findings"]}
    for old in saved["local"]["findings"]:
        fid = old["id"]
        row = findings[fid]
        if old["assignment"]["part_id"]:
            assert row["assignment"] == old["assignment"]
            continue
        assert row["damage_type"] == "dent"
        assert row["assignment"]["name"] == "rear_quarter_panel", f"004197.jpg {entry} {fid}"
        assert row["assignment"]["side"] == "left"
        layer = snapshot["layers"][fid]
        damage = unpack(saved["layers"][fid]["damage"])
        assert np.array_equal(unpack(layer["damage"]), damage)
        assert np.array_equal(unpack(layer["part"]), panel)
        assert np.array_equal(unpack(layer["intersection"]), damage & panel)
        assert row["assignment"]["share"] == pytest.approx((damage & panel).sum() / damage.sum())
    assert not snapshot["local"]["unassigned"]


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_016540_damage_follows_quarter_panel_at_rear_wheel(entry):
    case = json.loads(PHOTO_CASE.with_name("016540.json").read_text(encoding="utf-8"))
    saved = case["saved"]
    if entry == "new_inspection":
        snapshot = rebuild_inspection(case)
    else:
        snapshot, _ = read_snapshot(json.dumps(saved))
    panel = next(unpack(p["mask"]) for p in case["fused_parts"] if p["label"] == "Left Quarter Panel")
    layers = snapshot["layers"]
    findings = snapshot["local"]["findings"]
    context = f"016540.jpg ({entry})"
    marked = [row for row in findings if "swin-5" in row["evidence_ids"]]
    assert len(marked) == 1, context
    row = marked[0]
    assert row["assignment"]["name"] == "rear_quarter_panel", context
    assert row["assignment"]["side"] == "left"
    damage = unpack(saved["layers"]["F5"]["damage"])
    assert np.array_equal(unpack(layers[row["id"]]["part"]), panel)
    assert np.array_equal(unpack(layers[row["id"]]["damage"]), damage)
    assert np.array_equal(unpack(layers[row["id"]]["intersection"]), damage & panel)
    assert row["assignment"]["share"] == 1

    expected = {
        "swin-4", "swin-5", "swin-6", "swin-7", "swin-9",
        "damage_sam-6", "damage_sam-7", "damage_sam-8", "damage_sam-9", "damage_sam-10",
    }
    for eid in expected:
        detections = [row for row in findings if eid in row["evidence_ids"]]
        assert detections and all(
            row["assignment"]["name"] == "rear_quarter_panel" for row in detections
        ), f"{context}: evidence {eid} lost its rear quarter panel"
    assert all(row["assignment"]["name"] != "front_fender" for row in findings)
    unresolved = [row for row in findings if row["assignment"]["part_id"] is None]
    assert [row["damage_type"] for row in unresolved] == ["missing part"]
    assert snapshot["missing"][0]["final_state"] == "indeterminate"

    if entry == "new_inspection":
        # The broad Swin dent crosses the seam. Both physical panels still own it.
        assert {row["assignment"]["name"] for row in findings if "swin-3" in row["evidence_ids"]} == {
            "rear_door", "rear_quarter_panel",
        }


def test_016540_requires_rear_wheel_evidence():
    case = json.loads(PHOTO_CASE.with_name("016540.json").read_text(encoding="utf-8"))
    case["fused_parts"] = [p for p in case["fused_parts"] if p["label"] != "rear wheel"]
    snapshot = rebuild_inspection(case)
    marked = [f for f in snapshot["local"]["findings"] if "swin-5" in f["evidence_ids"]]
    assert len(marked) == 1 and marked[0]["assignment"]["part_id"] is None



@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_024130_dislocation_has_one_right_headlight(entry):
    case = json.loads(PHOTO_CASE.with_name("024130.json").read_text(encoding="utf-8"))
    saved = case["saved"]
    if entry == "new_inspection":
        snapshot = rebuild_inspection(case)
    else:
        snapshot, _ = read_snapshot(json.dumps(saved))

    linked = [f for f in snapshot["local"]["findings"] if "swin-9" in f["evidence_ids"]]
    lamps = [f for f in linked if f["assignment"]["name"] == "headlight"]
    assert len(lamps) == 1, f"024130.jpg ({entry}): got multiple headlights for one seam"
    lamp = lamps[0]
    assert lamp["assignment"]["side"] == "right"
    assert {f["assignment"]["name"] for f in linked} == {
        "hood", "front_fender", "front_bumper", "headlight",
    }
    expected = saved["layers"]["F11"]
    actual = snapshot["layers"][lamp["id"]]
    for layer in ("damage", "part", "intersection"):
        assert np.array_equal(unpack(actual[layer]), unpack(expected[layer]))


def test_024130_keeps_generic_headlight_without_sided_corroboration():
    case = json.loads(PHOTO_CASE.with_name("024130.json").read_text(encoding="utf-8"))
    saved = case["saved"]
    saved["evidence"] = [e for e in saved["evidence"] if e["id"] != "parts_yolo-8"]
    snapshot, _ = read_snapshot(json.dumps(saved))
    assert {"F11", "F12"} <= snapshot["layers"].keys()


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_030551_front_bumper_owns_dents_and_paint_damage(entry):
    case = json.loads(PHOTO_CASE.with_name("030551.json").read_text(encoding="utf-8"))
    saved = case["saved"]
    if entry == "new_inspection":
        snapshot = rebuild_inspection(case)
    else:
        snapshot, _ = read_snapshot(json.dumps(saved))
    findings = snapshot["local"]["findings"]
    layers = snapshot["layers"]
    expected = {"swin-2", "damage_sam-1", "damage_sam-2", "damage_sam-4", "damage_sam-5"}
    for eid in expected:
        rows = [f for f in findings if eid in f["evidence_ids"]]
        assert len(rows) == 1, f"030551.jpg ({entry}): expected one finding for {eid}"
        assert rows[0]["assignment"]["name"] == "front_bumper", f"030551.jpg ({entry}): {eid}"
        damage = unpack(layers[rows[0]["id"]]["damage"])
        part = unpack(layers[rows[0]["id"]]["part"])
        assert np.array_equal(unpack(layers[rows[0]["id"]]["intersection"]), damage & part)
        assert rows[0]["assignment"]["share"] > .97
    assert not {f["assignment"]["name"] for f in findings} & {"rear_bumper", "trunk_lid"}
    assert {f["damage_type"] for f in findings if not f["assignment"]["part_id"]} == {"missing part"}
