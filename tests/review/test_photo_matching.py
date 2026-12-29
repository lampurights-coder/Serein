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
        if entry == "new_inspection" and old["evidence_ids"] == ["swin-6"] and old["damage_type"] == "scratch":
            assert row["damage_type"] == "dislocation"
            assert row["assignment"] == dict(old["assignment"], confidence="medium")
            continue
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



@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_012975_dent_crosses_door_and_quarter_panel(entry):
    case = json.loads(PHOTO_CASE.with_name("012975.json").read_text())
    snapshot = rebuild_inspection(case)
    if entry == "reopened_inspection":
        snapshot, _ = read_snapshot(json.dumps(snapshot))
    rows = snapshot["local"]["findings"]
    seam = [f for f in rows if "swin-1" in f["evidence_ids"]]
    assert len(seam) == 2
    assert {f["assignment"]["name"] for f in seam} == {"rear_door", "rear_quarter_panel"}
    assert seam[0]["defect_id"] == seam[1]["defect_id"]
    for row in rows:
        layer = snapshot["layers"][row["id"]]
        assert np.array_equal(unpack(layer["intersection"]), unpack(layer["part"]) & unpack(layer["damage"]))
        if row not in seam:
            assert row["assignment"]["name"] == "rear_quarter_panel"
    assert len(rows) == 6
    assert any(
        item.get("pixel_count") == 56 and item["state"] == "suppressed"
        for item in snapshot["disposition"]
    )


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_038947_panel_gap_lamp_boundary_and_crossing_dent(entry):
    case = json.loads(PHOTO_CASE.with_name("038947.json").read_text())
    if entry == "new_inspection":
        snapshot = rebuild_inspection(case)
    else:
        snapshot, _ = read_snapshot(json.dumps(case["saved"]))
    findings, layers = snapshot["local"]["findings"], snapshot["layers"]
    assert not snapshot["local"]["unassigned"]
    assert all(f["assignment"]["part_id"] for f in findings)
    expected = {
        "swin-7": ("dislocation", {"rear_bumper", "rear_quarter_panel"}),
        # The saved v22 report retains the old lamp override. Fresh matching
        # keeps this 93.1% lamp scratch on the lamp alone.
        "swin-8": (("scratch", {"tail_light"}) if entry == "new_inspection"
                   else ("dislocation", {"rear_bumper", "tail_light"})),
        "damage_sam-3": ("dent", {"rear_bumper", "rear_quarter_panel"}),
        "damage_sam-5": ("scratch", {"rear_bumper"}),
    }
    for eid, (label, names) in expected.items():
        rows = [f for f in findings if eid in f["evidence_ids"]]
        assert len(rows) == len(names)
        assert {f["assignment"]["name"] for f in rows} == names
        for f in rows:
            if f["assignment"]["name"] in {"tail_light", "rear_quarter_panel"}:
                assert f["assignment"]["side"] == "left"
        assert {f["damage_type"] for f in rows} == {label}
        assert len({f["defect_id"] for f in rows}) == 1
        for row in rows:
            layer = layers[row["id"]]
            assert np.array_equal(unpack(layer["intersection"]), unpack(layer["damage"]) & unpack(layer["part"]))


def test_025197_dislocation_follows_hood_but_separate_scratch_stays_on_lamp():
    from serein.matching.findings import build_findings

    case = json.loads(PHOTO_CASE.with_name("025197.json").read_text())
    findings, layers, _ = build_findings(case["evidence"], case["parts"])
    seam = [f for f in findings if f["damage_type"] == "dislocation"]
    assert len(seam) == 3 and len({f["defect_id"] for f in seam}) == 1
    assert {f["assignment"]["name"] for f in seam} == {"front_fender", "headlight", "hood"}
    hood = next(f for f in seam if f["assignment"]["name"] == "hood")
    layer = layers[hood["id"]]
    assert np.array_equal(unpack(layer["intersection"]), unpack(layer["damage"]) & unpack(layer["part"]))
    assert [f["assignment"]["name"] for f in findings if f["damage_type"] == "scratch"] == ["headlight"]


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_021803_one_trunk_and_paint_beside_plate(entry):
    case = json.loads(PHOTO_CASE.with_name("021803.json").read_text())
    snapshot = (rebuild_inspection(case) if entry == "new_inspection"
                else read_snapshot(json.dumps(case["saved"]))[0])
    local = snapshot["local"]
    assert [p["id"] for p in local["parts"] if p["name"] == "trunk_lid"] == ["P13"]
    paint, = [f for f in local["findings"] if "swin-12" in f["evidence_ids"]]
    assert paint["damage_type"] == "paint damage"
    assert paint["assignment"]["part_id"] == "P13"
    assert paint["assignment"]["share"] == 1
    assert not local["unassigned"]
    assert len([f for f in local["findings"] if "swin-13" in f["evidence_ids"]
                and f["assignment"]["name"] == "trunk_lid"]) == 1
    ids = set(snapshot["part_masks"]) | set(snapshot["layers"])
    assert all(set(row["links"]) <= ids for row in snapshot["disposition"])


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_059349_open_hood_is_present(entry):
    case = json.loads(PHOTO_CASE.with_name("059349.json").read_text())
    snapshot = (rebuild_inspection(case) if entry == "new_inspection"
                else read_snapshot(json.dumps(case["saved"]))[0])
    assert not snapshot["missing"]
    assert not snapshot["local"]["unassigned"]
    rows = snapshot["local"]["findings"]
    assert sorted((f["damage_type"], f["assignment"]["name"]) for f in rows) == [
        ("dislocation", "front_bumper"), ("dislocation", "front_fender")]
    assert {f["id"] for f in rows} == snapshot["layers"].keys()


def test_059349_hood_rule_preserves_unrelated_missing_parts():
    from copy import deepcopy
    from serein.matching.missing import visible_hood_conflicts
    from serein.matching.evidence import pack

    snap = json.loads(PHOTO_CASE.with_name("059349.json").read_text())["saved"]
    rows = snap["local"]["findings"]
    small = unpack(snap["layers"]["F1"]["damage"])
    small[:, 600:] = False
    for key, part in [("hood", "hood"), ("lamp", "headlight"), ("small", None)]:
        f = deepcopy(rows[0])
        f["id"] = key
        f["assignment"].update(name=part, part_id=part)
        rows.append(f)
        snap["layers"][key] = dict(damage=pack(small)) if key == "small" else snap["layers"]["F1"]
    assert visible_hood_conflicts(snap) == {"F1", "F2", "hood"}
    snap["local"]["parts"] = [p for p in snap["local"]["parts"] if p["name"] != "hood"]
    assert not visible_hood_conflicts(snap)


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_036554_one_headlight_for_seam_and_both_lamp_marks(entry):
    case = json.loads(PHOTO_CASE.with_name("036554.json").read_text())
    snapshot = (rebuild_inspection(case) if entry == "new_inspection"
                else read_snapshot(json.dumps(case["saved"]))[0])
    local = snapshot["local"]
    assert [p["id"] for p in local["parts"] if p["name"] == "headlight"] == ["P7"]
    links = [f["assignment"]["name"] for f in local["findings"] if "swin-5" in f["evidence_ids"]]
    assert sorted(links) == ["front_bumper", "front_fender", "headlight", "hood"]
    lamps = [f for f in local["findings"] if f["damage_type"] == "broken lamp"]
    assert [f["assignment"]["part_id"] for f in lamps] == ["P7", "P7"]
    assert "P6" not in snapshot["part_masks"]
    assert set(snapshot["layers"]) == {f["id"] for f in local["findings"]}
    assert all("P6" not in item["links"] for item in snapshot["disposition"])


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_045570_raised_hood_exposes_bay_and_preserves_fender_dents(entry):
    case = json.loads(PHOTO_CASE.with_name("045570.json").read_text())
    snapshot = (rebuild_inspection(case) if entry == "new_inspection"
                else read_snapshot(json.dumps(case["saved"]))[0])
    rows = snapshot["local"]["findings"]
    assert not snapshot["missing"]
    assert not any(f["damage_type"] == "missing part" for f in rows)
    assert [f["assignment"]["name"] for f in rows if f["damage_type"] == "dent"] == [
        "front_fender", "front_fender"]
    assert any(p["name"] == "hood" for p in snapshot["local"]["parts"])
    assert snapshot["layers"].keys() == {f["id"] for f in rows}


def test_045570_closed_hood_and_separate_small_vacancy():
    from serein.matching.missing import visible_hood_conflicts
    from serein.matching.evidence import pack

    snap = json.loads(PHOTO_CASE.with_name("045570.json").read_text())["saved"]
    bay = unpack(snap["layers"]["F1"]["damage"])
    bay[:, 360:] = False
    snap["layers"]["F1"]["damage"] = pack(bay)
    assert visible_hood_conflicts(snap) == {"F14", "F15"}
    panel = unpack(snap["part_masks"]["P6"])
    snap["part_masks"]["P6"] = pack(np.roll(panel, 310, axis=0))
    assert not visible_hood_conflicts(snap)


def test_045570_standalone_report_rejects_bay_and_background():
    from serein.matching.missing import hood_report_items

    case = json.loads(PHOTO_CASE.with_name("045570.json").read_text())
    parts = [(p["source"], p["label"], p["score"], unpack(p["mask"])) for p in case["fused_parts"]]
    items = []
    for row in case["saved"]["evidence"]:
        if row["native_class"] == "missing part":
            x, y, w, h = row["bounding_box"]
            items.append((dict(damage="missing part", parts=[], box_xywh=[x, y, w, h]),
                          unpack(row["binary_mask"])[y:y+h, x:x+w]))
    assert len(items) == 2
    assert not list(hood_report_items(items, parts))


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
@pytest.mark.parametrize("photo", ["040493", "036554", "045570", "038947"])
def test_report_filters_single_model_light_links_only(photo, entry):
    from serein.matching.snapshot import read_report

    case = json.loads(PHOTO_CASE.with_name(photo + ".json").read_text())
    saved = case["saved"] if entry == "reopened_inspection" else rebuild_inspection(case)
    raw = json.dumps(saved)
    original, _ = read_snapshot(raw)
    report, _ = read_report(raw)
    expected = [f for f in original["local"]["findings"]
                if f["assignment"]["name"] not in {"headlight", "tail_light", "fog_lamp", "fog_light", "front_windshield"}
                or f["agreement"] == "both"]
    assert report["local"]["findings"] == expected
    assert report["layers"].keys() == {f["id"] for f in expected}
    assert report["evidence"] == original["evidence"]
    if photo == "045570":
        assert any(f["assignment"]["name"] == "headlight" and f["agreement"] == "both" for f in expected)


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_074032_nested_paint_belongs_to_front_fender(entry):
    case = json.loads(PHOTO_CASE.with_name("074032.json").read_text())
    saved = case["saved"]
    result = rebuild_inspection(case) if entry == "new_inspection" else read_snapshot(json.dumps(saved))[0]
    paint = [f for f in result["local"]["findings"] if f["damage_type"] == "paint damage"]
    assert len(paint) == 2
    fender = unpack(saved["part_masks"]["P14"])
    for f in paint:
        a = f["assignment"]
        assert a["name"] == "front_fender"
        assert f["id"] not in result["local"]["unassigned"]
        layer = result["layers"][f["id"]]
        damage = unpack(layer["damage"])
        assert np.array_equal(unpack(layer["part"]), fender)
        assert np.array_equal(unpack(layer["intersection"]), fender & damage)
        assert a["share"] == pytest.approx(fender[damage].mean())


def test_074032_tied_scores_or_non_nested_panels_stay_unresolved():
    from serein.matching.evidence import pack
    for variant in ("tie", "separate"):
        saved = json.loads(PHOTO_CASE.with_name("074032.json").read_text())["saved"]
        for e in saved["evidence"]:
            if e["id"] == "parts_sam-1":
                if variant == "tie":
                    e["full_score"] = .82
                else:
                    bumper = unpack(saved["part_masks"]["P9"])
                    bumper[100:470, :] = False
                    bumper[550:730, 200:425] = True
                    saved["part_masks"]["P9"] = e["binary_mask"] = pack(bumper)
        result, _ = read_snapshot(json.dumps(saved))
        assert {"F1", "F2"} <= set(result["local"]["unassigned"])


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_046435_crack_on_corroborated_front_bumper(entry):
    case = json.loads(PHOTO_CASE.with_name("046435.json").read_text())
    saved = case["saved"]
    result = rebuild_inspection(case) if entry == "new_inspection" else read_snapshot(json.dumps(saved))[0]
    crack, = [f for f in result["local"]["findings"] if f["damage_type"] == "crack"]
    assert crack["assignment"]["name"] == "front_bumper"
    assert crack["assignment"]["share"] == 1.0
    assert crack["id"] not in result["local"]["unassigned"]
    layer = result["layers"][crack["id"]]
    assert layer["part"] == saved["part_masks"]["P12"]
    assert np.array_equal(unpack(layer["intersection"]), unpack(layer["damage"]))


def test_046435_no_bumper_guess_without_yolo():
    saved = json.loads(PHOTO_CASE.with_name("046435.json").read_text())["saved"]
    saved["evidence"] = [e for e in saved["evidence"] if e["id"] != "parts_yolo-1"]
    for p in saved["local"]["parts"]:
        p["evidence_ids"] = [eid for eid in p["evidence_ids"] if eid != "parts_yolo-1"]
    result, _ = read_snapshot(json.dumps(saved))
    assert "F18" in result["local"]["unassigned"]


def test_missing_mask_only_preserves_damage_and_no_panel_reference():
    from serein.matching.snapshot import read_report
    case = json.loads(PHOTO_CASE.with_name("074032.json").read_text())
    saved = case["saved"]
    row = saved["local"]["findings"][0]
    fid = row["id"]
    row["damage_type"] = "missing part"
    row["assignment"].update(name="front_fender", part_id="P14", share=1.0)
    saved["layers"][fid].update(part=saved["part_masks"]["P14"], intersection=saved["layers"][fid]["damage"])
    report, _ = read_report(json.dumps(saved))
    item = next(f for f in report["local"]["findings"] if f["id"] == fid)
    assert item["assignment"]["part_id"] is item["assignment"]["name"] is None
    assert report["layers"][fid]["damage"] == saved["layers"][fid]["damage"]
    assert report["layers"][fid]["intersection"] is report["layers"][fid]["part"] is None
    assert fid in report["local"]["unassigned"]
    assert all(m["expected_part"] is None for m in report["missing"])


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_014524_distinguishes_quarter_panel_from_broad_bumper(entry):
    from serein.rendering.groups import display_groups

    case = json.loads(PHOTO_CASE.with_name("014524.json").read_text())
    saved = case["saved"]
    snapshot = rebuild_inspection(case) if entry == "new_inspection" else read_snapshot(json.dumps(saved))[0]
    findings = {f["id"]: f for f in snapshot["local"]["findings"]}
    expected = {"F2": "rear_quarter_panel", "F2-P2": "rear_door", "F2-P9": "rear_bumper",
                "F5": "rear_quarter_panel", "F5-P2": "rear_door", "F14": "rear_quarter_panel"}
    layers = snapshot["layers"]
    for fid, owner in expected.items():
        f = findings[fid]
        assert f["assignment"]["name"] == owner
        region = unpack(layers[fid]["damage"])
        panel = unpack(layers[fid]["part"])
        assert np.array_equal(unpack(layers[fid]["intersection"]), region & panel)
        assert f["assignment"]["share"] == pytest.approx(float(panel[region].mean()))
    assert findings["F15"]["assignment"]["name"] is None
    groups = display_groups(list(findings.values()), layers)
    quarter_dents = [g for g in groups if g[0]["damage_type"] == "dent"
                     and g[0]["assignment"]["name"] == "rear_quarter_panel"]
    assert len(quarter_dents) == 2
    assert "F2" in {f["id"] for f in quarter_dents[0]}


def test_014524_needs_independent_bumper_outline_to_resolve():
    case = json.loads(PHOTO_CASE.with_name("014524.json").read_text())
    saved = case["saved"]
    for p in saved["local"]["parts"]:
        p["evidence_ids"] = [eid for eid in p["evidence_ids"] if eid != "parts_yolo-6"]
    snapshot, _ = read_snapshot(json.dumps(saved))
    assert {"F2", "F5", "F14"} <= set(snapshot["local"]["unassigned"])


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_026501_open_engine_bay_cannot_return_via_grille_or_recovery(entry):
    from serein.matching.snapshot import read_report

    case = json.loads(PHOTO_CASE.with_name("026501.json").read_text())
    saved = case["saved"]
    assert [f["assignment"]["name"] for f in saved["local"]["findings"]
            if "swin-4" in f["evidence_ids"]] == ["grille", "grille"]
    source = rebuild_inspection(case) if entry == "new_inspection" else saved
    snapshot = read_snapshot(json.dumps(source))[0]
    report = read_report(json.dumps(source))[0]
    for result in (snapshot, report):
        rows = result["local"]["findings"]
        vacancies = [f for f in rows if f["damage_type"] == "missing part"]
        assert [f["evidence_ids"] for f in vacancies] == [["swin-3"]]
        assert result["layers"][vacancies[0]["id"]]["damage"]["box"] == [60, 308, 124, 79]
        assert [m["finding_id"] for m in result["missing"]] == [vacancies[0]["id"]]
        assert {f["id"] for f in rows} == set(result["layers"])
        assert any(f["damage_type"] == "dent" and f["assignment"]["name"] == "front_fender" for f in rows)
        assert all(not d["links"] for d in result["disposition"] if d["evidence_id"] == "swin-4")


def test_026501_standalone_open_bay_with_grille_link_and_no_hood_control():
    from serein.matching.missing import hood_report_items

    case = json.loads(PHOTO_CASE.with_name("026501.json").read_text())
    parts = [(p["source"], p["label"], p["score"], unpack(p["mask"])) for p in case["fused_parts"]]
    e = next(e for e in case["saved"]["evidence"] if e["id"] == "swin-4")
    x, y, w, h = e["bounding_box"]
    crop = unpack(e["binary_mask"])[y:y+h, x:x+w]
    row = dict(damage="missing part", parts=[dict(part="grille", fraction=.58)], box_xywh=[x, y, w, h])
    assert not list(hood_report_items([(row, crop)], parts))
    lamp = dict(row, parts=[dict(part="headlight", fraction=.58)])
    assert len(list(hood_report_items([(lamp, crop)], parts))) == 1
    for excluded in ("hood", "front windshield"):
        remaining = [p for p in parts if p[1] != excluded]
        assert len(list(hood_report_items([(row, crop)], remaining))) == 1


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_005165_nested_fender_on_left_quarter(entry):
    case = json.loads(PHOTO_CASE.with_name("005165.json").read_text(encoding="utf-8"))
    saved = case["saved"]
    snapshot = (rebuild_inspection(case) if entry == "new_inspection"
                else read_snapshot(json.dumps(saved))[0])
    panel = unpack(saved["part_masks"]["P12"])
    for old in saved["local"]["findings"]:
        if old["id"] not in saved["local"]["unassigned"]:
            continue
        damage = unpack(saved["layers"][old["id"]]["damage"])
        matches = [f for f in snapshot["local"]["findings"]
                   if set(old["evidence_ids"]) <= set(f["evidence_ids"])
                   and f["damage_type"] == old["damage_type"]
                   and f["assignment"]["name"] == "rear_quarter_panel"]
        assert matches, old["id"]
        f = matches[0]
        assert f["assignment"]["side"] == "left"
        layer = snapshot["layers"][f["id"]]
        assert np.array_equal(unpack(layer["damage"]), damage)
        assert np.array_equal(unpack(layer["intersection"]), damage & panel)
    assert len(saved["local"]["unassigned"]) == 10
    assert not snapshot["local"]["unassigned"]


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_059326_hatch_and_bumper_damage(entry):
    case = json.loads(PHOTO_CASE.with_name("059326.json").read_text())
    old = case["saved"]
    report = (rebuild_inspection(case) if entry == "new_inspection"
              else read_snapshot(json.dumps(old))[0])
    raw = {r["id"]: r["binary_mask"] for r in old["evidence"]}
    assert raw == {r["id"]: r["binary_mask"] for r in report["evidence"]}
    findings = {f["id"]: f for f in report["local"]["findings"]}
    assert set(findings) == {f["id"] for f in old["local"]["findings"]}
    assert not report["local"]["unassigned"]
    for fid, label, name, target in (
        ("F2", "dent", "trunk_lid", "parts_sam-9"),
        ("F3", "dent", "trunk_lid", "parts_sam-9"),
        ("F5", "scratch", "trunk_lid", "parts_sam-9"),
        ("F6", "scratch", "rear_bumper", "parts_sam-3"),
    ):
        f = findings[fid]
        a = f["assignment"]
        assert (f["damage_type"], a["name"]) == (label, name)
        layer = report["layers"][fid]
        mask = unpack(old["layers"][fid]["damage"])
        panel = unpack(raw[target])
        assert layer["damage"] == old["layers"][fid]["damage"]
        assert layer["part"] == report["part_masks"][a["part_id"]] == raw[target]
        assert np.array_equal(unpack(layer["intersection"]), mask & panel)
        assert a["share"] == pytest.approx(panel[mask].mean())
    assert len([p for p in report["local"]["parts"] if p["name"] == "rear_bumper"]) == 1
    panels = {p["id"]: p for p in report["local"]["parts"]}
    for row in report["disposition"]:
        if row["evidence_id"].startswith("parts_"):
            assert set(row["links"]) == {k for k, p in panels.items() if row["evidence_id"] in p["evidence_ids"]}
    assert findings["F2"]["agreement"] == "both"
    assert findings["F1"]["assignment"]["name"] == "tail_light"


@pytest.mark.parametrize("absent", ["parts_yolo-2", "parts_sam-1", "parts_sam-3"])
def test_059326_requires_separate_bumper_and_plate_evidence(absent):
    case = json.loads(PHOTO_CASE.with_name("059326.json").read_text())
    saved = case["saved"]
    saved["evidence"] = [e for e in saved["evidence"] if e["id"] != absent]
    report, _ = read_snapshot(json.dumps(saved))
    assert report["part_masks"] == saved["part_masks"]
    assert report["local"]["findings"] == saved["local"]["findings"]

def test_059326_preserve_independently_supported_quarter():
    from serein.matching.rear_panels import resolve_rear_panels

    saved = json.loads(PHOTO_CASE.with_name("059326.json").read_text())["saved"]
    parts = [dict(p, mask=saved["part_masks"][p["id"]]) for p in saved["local"]["parts"]]
    quarter = next(p for p in parts if p["id"] == "P3")
    new_vote = dict(next(r for r in saved["evidence"] if r["id"] == "parts_sam-4"),
                    id="extra", source_role="parts_yolo", native_class="Left Quarter Panel")
    quarter["evidence_ids"].append("extra")
    resolved = resolve_rear_panels(parts, [*saved["evidence"], new_vote])
    assert quarter in resolved
    assert next(p for p in resolved if p["id"] == "P8")["mask"] != saved["part_masks"]["P8"]


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_nested_front_bumper_scratches(entry):
    case = json.loads(PHOTO_CASE.with_name("b07ffd0a.json").read_text())
    saved = case["saved"]
    report = (rebuild_inspection(case) if entry == "new_inspection"
              else read_snapshot(json.dumps(saved))[0])
    rows = {f["id"]: f for f in report["local"]["findings"]}
    scratches = [f["id"] for f in saved["local"]["findings"]
                 if not f["assignment"]["name"] and f["damage_type"] == "scratch"]
    assert len(scratches) == 16
    for fid in scratches:
        assert rows[fid]["assignment"]["name"] == "front_fender"
        assert rows[fid]["damage_type"] == "scratch"
        assert fid not in report["local"]["unassigned"]
        layer = report["layers"][fid]
        assert layer["damage"] == saved["layers"][fid]["damage"]
        assert layer["part"] == saved["part_masks"]["P12"]
        assert np.array_equal(unpack(layer["intersection"]), unpack(layer["part"]) & unpack(layer["damage"]))
    assert rows["F6"]["assignment"]["name"] == "front_bumper"


def test_nested_scratches_require_independent_bumper():
    saved = json.loads(PHOTO_CASE.with_name("b07ffd0a.json").read_text())["saved"]
    saved["evidence"] = [e for e in saved["evidence"] if e["id"] != "parts_sam-2"]
    report, _ = read_snapshot(json.dumps(saved))
    assert "F8" in report["local"]["unassigned"]


@pytest.mark.parametrize("entry", ["new_inspection", "reopened_inspection"])
def test_076054_one_scratch_crosses_door_and_fender(entry):
    case = json.loads(PHOTO_CASE.with_name("076054.json").read_text())
    saved = case["saved"]
    if entry == "new_inspection":
        from serein.matching.findings import build_findings
        parts = [dict(p, mask=saved["part_masks"][p["id"]]) for p in saved["local"]["parts"]]
        rows, layers, _ = build_findings(saved["evidence"], parts, damage_threshold=.30)
    else:
        snapshot, _ = read_snapshot(json.dumps(saved))
        rows, layers = snapshot["local"]["findings"], snapshot["layers"]
    assert len(rows) == 2 and len({r["defect_id"] for r in rows}) == 1
    assert {r["assignment"]["name"] for r in rows} == {"front_door", "front_fender"}
    damage = unpack(saved["layers"]["F22"]["damage"])
    assert damage.sum() == 34676
    for row in rows:
        assert row["damage_type"] == "scratch" and row["ownership_state"] == "direct"
        panel = row["assignment"]["part_id"]
        pixels = damage & unpack(saved["part_masks"][panel])
        assert pixels.sum() == {"P3": 16768, "P9": 17568}[panel]
        assert np.array_equal(unpack(layers[row["id"]]["intersection"]), pixels)
        assert row["assignment"]["share"] == pytest.approx(pixels.sum() / damage.sum())
