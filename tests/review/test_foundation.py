import io
import sys

from fastapi.testclient import TestClient
from PIL import Image

from serein.api.access import OwnerAccess
from serein.api.app import create_app
from serein.storage.repository import Repository
from serein.matching.snapshot import build
from .fixtures import SHAPE,rectangle,two_doors


def jpeg():
    raw = io.BytesIO()
    Image.new("RGB",SHAPE[::-1],(42,82,99)).save(raw,format="JPEG")
    return raw.getvalue()


def test_offline_inference_and_owner_routes(tmp_path):
    repository = Repository(tmp_path / "inspection.sqlite")
    repository.setup()
    key = "k"*32
    access = OwnerAccess(key,secure=False)
    calls = []

    async def predict(data,name,settings):
        calls.append(name)
        parts,scratch = two_doors()
        image = Image.new("RGB",SHAPE[::-1],(42,82,99))
        damage = (dict(damage="scratch",score=.94,box_xywh=[0,0,*image.size]),scratch)
        reviewed,upright = build(image,({"parts_sam":parts},parts,{"damage_sam":[damage],"swin":[damage]}),data,0)
        return {"old_report":"unchanged"},reviewed,upright

    client = TestClient(create_app(repository,access,predict))
    origin = {"origin":"http://testserver"}
    assert client.post("/v3/inspections",files={"file":("fixture.jpg",jpeg())},headers=origin).status_code == 401
    login = client.post("/v3/session",json={"key":key},headers=origin)
    assert login.status_code == 200
    origin["X-Serein-CSRF"] = login.json()["csrf"]
    first = client.post("/v3/inspections",files={"file":("fixture.jpg",jpeg())},data={"review_mode":"local"},headers=origin)
    assert first.status_code == 200, first.text
    row = first.json()
    from .test_inspection_contract import validator_and_example
    validator_and_example()[0].validate(row)
    assert row["reason"] == "local_only"
    assert len(row["local"]["findings"]) == 2
    assert client.get(row["baseline_url"]).json() == {"old_report":"unchanged"}
    assert client.get(row["original_url"]).content == jpeg()
    assert client.get(f'/v3/inspections/{row["inspection_id"]}/findings/F1/image?layer=intersection').headers["content-type"] == "image/png"
    again = client.post("/v3/inspections",files={"file":("renamed.jpg",jpeg())},headers=origin)
    assert again.json()["reused"] and again.json()["inspection_id"] == row["inspection_id"]
    assert calls == ["fixture.jpg"]
    assert "torch" not in sys.modules



def test_off_car_damage_is_excluded_but_the_gap_between_panels_is_eligible():
    parts = [
        ("SAM", "front door", .97, rectangle(10, 18, 30, 34)),
        ("SAM", "rear door", .96, rectangle(42, 18, 25, 34)),
    ]
    detections = [
        (dict(damage="scratch", score=.9, box_xywh=[0, 0, 2, 12]), rectangle(40, 25, 2, 12)),
        (dict(damage="scratch", score=.9, box_xywh=[0, 0, 8, 8]), rectangle(80, 8, 8, 8)),
        (dict(damage="dent", score=.9, box_xywh=[0, 0, 7, 7]), rectangle(80, 25, 7, 7)),
    ]
    snapshot, _ = build(Image.new("RGB", SHAPE[::-1]), ({"parts_sam": parts}, parts, {"damage_sam": detections}), jpeg(), 0)
    local = snapshot["local"]
    assert {f["damage_type"] for f in local["findings"]} == {"dislocation"}
    assert {f["assignment"]["name"] for f in local["findings"]} == {"front_door", "rear_door"}
    rejected = {item["evidence_id"] for item in local["exclusions"] if item["state"] == "outside_vehicle"}
    evidence = {e["id"]: e["bounding_box"] for e in snapshot["evidence"]}
    assert {tuple(evidence[eid]) for eid in rejected} == {(80, 8, 8, 8), (80, 25, 7, 7)}


def test_paint_damage_requires_a_painted_part_in_fresh_and_saved_reports(monkeypatch):
    import json
    from serein.matching import snapshot as matching

    parts = [
        ("SAM", "Left Rear Wheel", .97, rectangle(4, 18, 14, 24)),
        ("SAM", "rear windshield", .97, rectangle(24, 18, 14, 24)),
        ("SAM", "right headlight", .97, rectangle(44, 18, 14, 24)),
        ("SAM", "front door", .97, rectangle(64, 18, 28, 24)),
    ]
    # Both masks cover the mark at x=82. It has no possible painted owner.
    parts.extend([
        ("SAM", "windshield", .9, rectangle(80, 3, 14, 13)),
        ("SAM", "headlight", .9, rectangle(80, 3, 14, 13)),
    ])
    regions = [("paint damage", x, 22) for x in (8, 28, 48, 68)]
    regions.extend([
        ("paint damage", 82, 5),
        ("broken glass", 28, 33),
        ("broken headlight", 48, 33),
    ])
    detections = [
        (dict(damage=label, score=.91, box_xywh=[0, 0, 6, 6]), rectangle(x, y, 6, 6))
        for label, x, y in regions
    ]
    capture = ({"parts_sam": parts}, parts, {"swin": detections})
    image = Image.new("RGB", SHAPE[::-1])
    with monkeypatch.context() as legacy:
        legacy.setattr(matching, "filter_incompatible_parts", lambda *args, **kwargs: None)
        saved, _ = build(image, capture, jpeg(), 0)
    fresh, _ = build(image, capture, jpeg(), 0)
    reopened, _ = matching.read_snapshot(json.dumps(saved))

    expected = {
        ("paint damage", "front_door"),
        ("broken glass", "rear_windshield"),
        ("broken headlight", "headlight"),
    }
    for report in (fresh, reopened):
        rows = report["local"]["findings"]
        assert {(row["damage_type"], row["assignment"]["name"]) for row in rows} == expected
        assert {f["id"] for f in rows} == report["layers"].keys()
        assert len(report["evidence"]) == len(saved["evidence"])
        assert sum(row["state"] == "suppressed" for row in report["disposition"]) >= 4


def test_dent_exclusions_preserve_shared_panel_and_raw_evidence(monkeypatch):
    import json
    from serein.matching import snapshot as matching

    parts = [
        ("SAM", label, .97, rectangle(x, 8, 16, 36))
        for x, label in [(2, "front windshield"), (20, "rear windshield"),
                         (38, "left headlight"), (54, "front fender"), (72, "right headlight")]
    ]
    detections = [
        (dict(damage=label, score=.99, box_xywh=[0, 0, w, 6]), rectangle(x, y, w, 6))
        for label, x, y, w in [("dent", 6, 12, 6), ("dent", 24, 12, 6),
                               ("dent", 46, 12, 16), ("dent", 76, 12, 6),
                               ("broken glass", 6, 28, 6), ("broken headlight", 76, 28, 6)]
    ]
    # Keep the glass positive valid under the two-model windshield rule.
    glass = next(item for item in detections if item[0]["damage"] == "broken glass")
    capture = ({"parts_sam": parts}, parts, {"swin": detections, "damage_sam": [glass]})
    image = Image.new("RGB", SHAPE[::-1])
    with monkeypatch.context() as legacy:
        legacy.setattr(matching, "filter_incompatible_parts", lambda *args, **kwargs: None)
        saved, _ = build(image, capture, jpeg(), 0)
    assert sum(matching.incompatible_dent(f) for f in saved["local"]["findings"]) == 4
    fresh, _ = build(image, capture, jpeg(), 0)
    reopened, _ = matching.read_snapshot(json.dumps(saved))
    for report in (fresh, reopened):
        rows = report["local"]["findings"]
        assert sorted((f["damage_type"], f["assignment"]["name"]) for f in rows) == [
            ("broken glass", "front_windshield"), ("broken headlight", "headlight"),
            ("dent", "front_fender")]
        assert report["evidence"] == saved["evidence"]
        assert report["layers"].keys() == {f["id"] for f in rows}
        assert all(set(r["links"]) <= report["layers"].keys() for r in report["disposition"] if r["evidence_id"].startswith("swin-"))
    for name in ("wheel", "tail_light", "front_side_window", "fog_lamp", None):
        assert not matching.incompatible_dent(dict(damage_type="dent", assignment=dict(name=name)))


def test_exposed_bumper_needs_edges_and_retains_dislocation():
    import numpy as np
    from serein.matching.missing import refine_bumper_gap, assessments
    from serein.matching.evidence import pack
    from copy import deepcopy

    upper = np.zeros((200, 300), bool)
    upper[60:120, 20:280] = True
    lower = np.roll(upper, 75, axis=0)
    parts = [dict(id=key, name=name, mask=pack(mask), side="na", label_corroborated=key=="B")
             for key, name, mask in [("T", "trunk_lid", upper), ("B", "rear_bumper", lower)]]
    rows, layers, disposition = [], {}, []
    for i, (label, pid) in enumerate([("missing part", "T"), ("dislocation", "T"),
                                     ("dent", "T"), ("paint damage", "T"), ("dent", "B")]):
        rows.append(dict(id=i, damage_type=label, evidence_ids=[i], defect_id=i,
                         assignment=dict(part_id=pid, name=parts[int(pid=="B")]["name"])))
        layers[i] = dict(damage=pack(upper if pid=="T" else lower))
        disposition.append(dict(links=[i]))
    original = deepcopy(rows)
    refine_bumper_gap(Image.new("RGB", (300, 200)), parts, rows, layers, disposition)
    assert rows == original
    image = Image.fromarray((upper | lower).astype("uint8") * 200)
    refine_bumper_gap(image, parts, rows, layers, disposition)
    assert [r["damage_type"] for r in rows] == ["missing part", "dislocation", "dent"]
    assert all(r["assignment"]["part_id"] == "B" for r in rows)
    assert set(layers) == {0, 1, 4}
    assert assessments(rows, layers)[0]["pre_check_hints"] == ["bumper_gap"]
    assert disposition[2]["state"] == disposition[3]["state"] == "suppressed"


def test_broken_lamp_conflict_selects_light_on_upload_and_reopen(monkeypatch):
    import json
    from serein.matching import snapshot as matching

    parts = [("SAM", name, .94, rectangle(x, 4, w, 34))
             for name, x, w in [("front bumper", 2, 80), ("right headlight", 12, 30)]]
    detections = [(dict(damage="lamp broken", score=.86, box_xywh=[0, 0, 18, 12]),
                   rectangle(20, 10, 18, 12))]
    args = (Image.new("RGB", SHAPE[::-1]), ({"parts_sam": parts}, parts, {"damage_sam": detections}), jpeg(), 0)
    with monkeypatch.context() as old:
        old.setattr(matching, "resolve_lamps", lambda snapshot: set())
        old.setattr(matching, "filter_incompatible_parts", lambda *args: None)
        legacy, _ = build(*args)
    assert legacy["local"]["unassigned"]
    for snapshot in (build(*args)[0], matching.read_snapshot(json.dumps(legacy))[0]):
        row, = snapshot["local"]["findings"]
        assert row["assignment"]["name"] == "headlight"
        assert row["assignment"]["side"] == "right"
        assert snapshot["layers"][row["id"]]["intersection"]["area"] == 216
        assert not snapshot["local"]["unassigned"]


def test_special_confidence_only_keeps_missing_and_supported_seam():
    import numpy as np
    from serein.matching.selection import selected_masks

    parts = [("SAM", "hood", .95, rectangle(0, 0, 48, 60)),
             ("SAM", "front fender", .95, rectangle(48, 0, 48, 60))]
    seam = rectangle(42, 15, 12, 12)
    scratch = rectangle(5, 15, 12, 12)
    def detection(score, mask):
        return None, np.array([score]), type("Masks", (), {
            "__getitem__": lambda self, key: self, "numpy": lambda self: [mask]})()
    pred = {label: detection(.165, seam) for label in
            ("dent", "paint damage", "lamp broken", "missing part", "scratch")}
    assert [k for _, k, _ in selected_masks(pred, parts, .30)] == ["missing part", "dislocation"]
    pred = {"scratch": detection(.29, scratch), "missing part": detection(.164, seam),
            "dent": detection(.30, scratch)}
    assert [k for _, k, _ in selected_masks(pred, parts, .30)] == ["dent"]


def test_front_windshield_needs_matching_damage_on_upload_and_reopen(monkeypatch):
    import json
    from serein.matching import snapshot as matching

    parts = [("SAM", "front windshield", .99, rectangle(0, 0, 48, 64)),
             ("SAM", "rear windshield", .99, rectangle(48, 0, 48, 64))]
    def mark(x, y):
        return dict(damage="scratch", score=.99, box_xywh=[0, 0, 15, 7]), rectangle(x, y, 15, 7)
    for sources, expected in [
        ({"swin": [mark(5, 8)]}, []),
        ({"damage_sam": [mark(5, 8)]}, []),
        ({"swin": [mark(5, 8)], "damage_sam": [mark(5, 35)]}, []),
        ({"swin": [mark(5, 8)], "damage_sam": [mark(6, 8)]}, ["front_windshield"]),
        ({"swin": [mark(5, 8), mark(60, 8)]}, ["rear_windshield"]),
    ]:
        capture = ({"parts_sam": parts}, parts, sources)
        args = Image.new("RGB", SHAPE[::-1]), capture, jpeg(), 0
        with monkeypatch.context() as old:
            old.setattr(matching, "filter_incompatible_parts", lambda *args: None)
            legacy, _ = build(*args)
        for result in (build(*args)[0], matching.read_snapshot(json.dumps(legacy))[0]):
            assert [r["assignment"]["name"] for r in result["local"]["findings"]] == expected
            assert result["evidence"] == legacy["evidence"]
            assert len(result["layers"]) == len(expected)


def test_report_fog_lights_require_two_models_bumper_does_not():
    import json
    from serein.matching.snapshot import read_report

    for name in ("Left Fog Lamp", "right fog light", "headlight", "Left Taillight",
                 "front windshield", "rear windshield", "front bumper"):
        parts = [("SAM", name, .92, rectangle(0, 0, 48, 64))]
        mark = (dict(damage="scratch", score=.97, box_xywh=[0, 0, 18, 12]), rectangle(6, 8, 18, 12))
        for roles in (("swin",), ("damage_sam",), ("swin", "damage_sam")):
            capture = ({"parts_sam": parts}, parts, {role: [mark] for role in roles})
            snapshot, _ = build(Image.new("RGB", SHAPE[::-1]), capture, jpeg(), 0)
            report, _ = read_report(json.dumps(snapshot))
            assert bool(report["local"]["findings"]) == (len(roles) == 2 or name in ("front bumper", "rear windshield"))


def test_dent_competing_with_headlight_survives_fresh_and_legacy():
    import json
    from serein.matching import snapshot as matching
    from serein.matching.evidence import unpack

    image = Image.new("RGB", SHAPE[::-1])
    parts = [("SAM", "front fender", .95, rectangle(2, 3, 76, 50)),
             ("SAM", "right headlight", .95, rectangle(53, 17, 24, 24))]
    mark = rectangle(52, 18, 24, 21)
    item = (dict(damage="dent", score=.96, box_xywh=[0, 0, *image.size]), mark)
    capture = ({"parts_sam": parts}, parts, {"swin": [item], "damage_sam": [item]})
    fresh, _ = build(image, capture, jpeg(), 0)
    saved = json.loads(json.dumps(fresh))
    saved["matching_version"] = 37
    matching.remove_links(saved, {f["id"]: matching.DENT_CONFLICT for f in saved["local"]["findings"]})
    for snap in (fresh, saved):
        report, _ = matching.read_report(json.dumps(snap))
        finding, = report["local"]["findings"]
        assert finding["assignment"]["name"] == "front_fender"
        assert finding["agreement"] == "both"
        assert report["evidence"] == fresh["evidence"]
        assert (unpack(report["layers"][finding["id"]]["intersection"]) == mark).all()
        assert all(d["links"] == [finding["id"]] for d in report["disposition"]
                   if d["evidence_id"] in finding["evidence_ids"])


def test_visible_bumpers_reject_missing_links_only(monkeypatch):
    import json
    from serein.matching import snapshot as matching

    image = Image.new("RGB", SHAPE[::-1])
    for name in ("front bumper", "rear bumper"):
        parts = [("SAM", name, .95, rectangle(1, 1, 48, 60)),
                 ("SAM", "front fender", .94, rectangle(49, 1, 45, 60))]
        def mark(kind, x, y):
            return (dict(damage=kind, score=.9, box_xywh=[0, 0, *image.size]), rectangle(x, y, 20, 12))
        capture = ({"parts_sam": parts}, parts, {"swin": [
            mark("missing part", 4, 4), mark("missing part", 39, 20),
            mark("missing part", 65, 4), mark("dent", 4, 40)]})
        with monkeypatch.context() as legacy:
            legacy.setattr(matching, "filter_incompatible_parts", lambda *a, **kw: None)
            saved, _ = build(image, capture, jpeg(), 0)
        saved["matching_version"] = 37
        fresh, _ = build(image, capture, jpeg(), 0)
        for snap in (fresh, saved):
            report, _ = matching.read_report(json.dumps(snap))
            assert len(report["missing"]) == 1
            vacancy = report["missing"][0]["finding_id"]
            assert report["layers"][vacancy]["damage"]["box"] == [65, 4, 20, 12]
            assert any(f["damage_type"] == "dent" and f["assignment"]["name"] == name.replace(" ", "_")
                       for f in report["local"]["findings"])
            assert sum(d["reason"] == "Visible bumper contradicts missing bumper"
                       for d in report["disposition"]) == 2
