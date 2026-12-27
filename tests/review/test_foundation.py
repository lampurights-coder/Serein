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
    capture = ({"parts_sam": parts}, parts, {"swin": detections})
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
