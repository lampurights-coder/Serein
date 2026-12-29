import numpy as np
from serein.matching.evidence import pack, unpack
from serein.matching.snapshot import provisional_owners
from serein.storage.archive import InspectionArchive, pixel_spans
import json


def fixture(kind="scratch"):
    a = np.zeros((100, 100), bool)
    b = a.copy()
    a[20:80, 10:55] = True
    b[20:80, 52:90] = True
    mark = np.zeros_like(a)
    mark[40:47, 48:58] = True
    parts = [dict(id="P1", name="rear_door", side="left", evidence_ids=[]),
             dict(id="P2", name="rear_quarter_panel", side="left", evidence_ids=[])]
    finding = dict(id="F1", damage_type=kind, assignment=dict(part_id=None, name=None))
    return dict(local=dict(parts=parts, findings=[finding], unassigned=["F1"]),
                layers={"F1":dict(damage=pack(mark))}, evidence=[],
                part_masks={"P1":pack(a), "P2":pack(b)})


def test_one_candidate_selected_and_review_can_only_move_to_visible_part():
    snap = fixture()
    assert provisional_owners(snap) == {"F1"}
    f = snap["local"]["findings"][0]
    assert f["assignment"]["part_id"] == "P1" and f["assignment"]["share"] == .7
    assert f["candidate_part_ids"] == ["P1","P2"] and not snap["local"]["unassigned"]
    assert not provisional_owners(snap)
    layer = snap["layers"]["F1"]
    row = dict(part="parts/P2.json", reviewed_part=True, segment=pixel_spans(layer["damage"]), label="scratch")
    objects = {"damage/F1.json":json.dumps(row), "parts/P2.json":json.dumps(
        dict(segment=pixel_spans(snap["part_masks"]["P2"])))}
    arc = InspectionArchive(None, objects)
    arc.image_key = lambda record: "image.png"
    arc.apply_reviewed_parts(None, snap)
    assert f["assignment"]["part_id"] == "P2" and f["assignment"]["share"] == .6
    assert np.array_equal(unpack(layer["intersection"]),unpack(layer["part"]) & unpack(layer["damage"]))


def test_preserve_vacancies_and_exclusions():
    for kind, name in (("missing part","hood"),("paint damage","rear_wheel"),
                       ("dent","headlight"),("scratch","front_windshield"),
                       ("dislocation","rear_wheel"),("broken glass","front_fender")):
        snap=fixture(kind)
        for part in snap["local"]["parts"]:
            part["name"]=name
        assert not provisional_owners(snap)


def test_small_gap_is_provisional_without_inventing_intersection():
    s=fixture()
    region=np.zeros((100,100),bool)
    region[18:20,35:45]=True
    s["layers"]["F1"]["damage"]=pack(region)
    assert provisional_owners(s)=={"F1"}
    assert s["layers"]["F1"]["intersection"] is None
    assert s["local"]["findings"][0]["assignment"]["share"]==0

