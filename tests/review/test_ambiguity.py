from serein.matching.assignment import assign
from serein.review.decisions import validate
from serein.matching.evidence import pack,observations
from serein.matching.findings import build_findings
from serein.review.projections import validate_projection
from .fixtures import rectangle

from copy import deepcopy
import pytest


def test_background_without_positive_evidence_stays_uncertain():
    mark = rectangle(70,12,3,2)
    part = rectangle(10,10,30,50)
    result, = assign(mark,[(dict(id="P1"),part)])
    assert result[0] is None and result[3] == "uncertain_vehicle"


def test_conflicting_outlines_abstain():
    mark = rectangle(10,12,3,2)
    part = rectangle(8,10,30,50)
    parts = [(dict(id="P1"),part),(dict(id="P2"),part)]
    result, = assign(mark,parts)
    assert result[0] is None and "Competing" in result[4]


def test_injected_side_and_unknown_code_are_invalid():
    question = dict(target_id="T1",kind="assign_part",offered_codes=["hood"],omitted_reason=None)
    valid = dict(target_id="T1",kind="assign_part",verdict="assign",confidence="medium",part_code="hood",
                 displaced="na",reason="none")
    assert len(validate({"answers":[valid]},[question])[0]) == 1
    assert not validate({"answers":[dict(valid,side="left")]},[question])[0]
    assert not validate({"answers":[dict(valid,part_code="engine_bay")]},[question])[0]
    assert not validate({"answers":[valid,valid]},[question])[0]


def test_cannot_change_side_or_joint_membership():
    local = dict(parts=[dict(id="P1"),dict(id="P2")],
                 findings=[dict(id="F1",assignment=dict(side="unknown",part_id=None,share=None),
                                agreement="both",evidence_ids=["sample"],defect_id="D1")],
                 joints=[dict(id="J1",part_ids=["P1","P2"],displaced_ids=[])])
    side = deepcopy(local)
    side["findings"][0]["assignment"]["side"] = "left"
    with pytest.raises(ValueError,match="side"):
        validate_projection(local,side)
    bad = deepcopy(local)
    bad["joints"][0]["displaced_ids"] = ["P99"]
    with pytest.raises(ValueError,match="member"):
        validate_projection(local,bad)


def test_only_corroborated_edge_can_be_assigned():
    part = rectangle(7,10,30,45)
    mark = rectangle(36,20,10,1)
    a, = assign(mark,[(dict(id="P1",corroborated=True),part)])
    # A narrow crossing with less than 15% direct coverage and insufficient
    # continuation inside the proximity band stays unresolved.
    assert a[3]=="uncertain_vehicle"
    import numpy as np
    part = np.zeros((200,200),dtype=bool)
    part[2:180,2:177] = True
    curved = np.zeros_like(part)
    curved[20,176:184] = True
    val, = assign(curved,[(dict(id="P1",corroborated=True),part)])
    assert val[3] == "edge_supported" and val[2] == .125
    other, = assign(curved,[(dict(id="P1",corroborated=False),part)])
    assert other[3] == "uncertain_vehicle"


def test_dominant_headlight_survives_nested_bumper_overlap():
    mark = rectangle(10,12,40,12)
    lamp = rectangle(10,12,39,12)
    bumper = rectangle(42,12,8,12)
    result, = assign(mark,[(dict(id="headlight"),lamp),(dict(id="bumper"),bumper)])
    assert result[0]["id"]=="headlight"
    assert result[1].sum()==468 and result[2]==.975


def test_small_competing_outline_does_not_remove_bumper_ownership():
    mark = rectangle(10,12,40,12)
    bumper = rectangle(10,12,40,12)
    small = rectangle(14,12,1,12)
    result, = assign(mark,[(dict(id="headlight"),small),(dict(id="bumper"),bumper)])
    assert result[0]["id"]=="bumper" and result[2]==1


def test_duplicate_door_resolves_only_with_matching_labels_from_both_models():
    from serein.matching.parts import fuse_links

    front = rectangle(9,8,31,44)
    rear = rectangle(10,8,31,44)
    mark = rectangle(20,13,5,4)
    size = (mark.shape[1],mark.shape[0])
    evidence = observations("parts_sam",[("front door",.95,front,(0,0)),("rear door",.94,rear,(0,0))],size)
    fused = [("sam","front door",.95,front),("sam","rear door",.94,rear)]
    for label,expected in (("Left Rear Door","rear_door"),("Left Front Door","front_door"),
                           ("Left Front Fender",None)):
        with_yolo = evidence + observations("parts_yolo",[(label,.91,rear,(0,0))],size)
        parts = fuse_links(fused,with_yolo,size)
        owner, = assign(mark,list(zip(parts,(front,rear))))
        assert (owner[0]["name"] if owner[0] else None) == expected


def test_saved_unassigned_mark_can_be_restored_from_original_door_evidence():
    from serein.matching.assignment import COMPETING_MASKS
    from serein.matching.evidence import unpack
    from serein.matching.snapshot import repair_saved_doors

    front = rectangle(9,8,31,44)
    rear = rectangle(10,8,31,44)
    mark = rectangle(20,13,5,4)
    size = (mark.shape[1],mark.shape[0])
    evidence = observations("parts_sam",[("front door",.95,front,(0,0)),("rear door",.94,rear,(0,0))],size)
    evidence += observations("parts_yolo",[("Left Rear Door",.91,rear,(0,0))],size)
    links = [row["id"] for row in evidence]
    snapshot = {
        "local":{
            "parts":[dict(id="P3",name="front_door",side="unknown",evidence_ids=links),
                     dict(id="P7",name="rear_door",side="unknown",evidence_ids=links)],
            "findings":[dict(id="F1",assignment={"part_id":None},ownership_state="uncertain_vehicle",
                             reason=COMPETING_MASKS)],
            "unassigned":["F1"],
        },
        "transform":{"working":size},
        "evidence":evidence,
        "layers":{"F1":{"damage":pack(mark),"part":None,"intersection":None}},
    }
    assert repair_saved_doors(snapshot)=={"F1"}
    local = snapshot["local"]
    assert local["findings"][0]["assignment"]["part_id"]=="P7"
    assert local["findings"][0]["assignment"]["share"]==1
    assert local["unassigned"]==[]
    assert (unpack(snapshot["layers"]["F1"]["part"])==rear).all()
    assert (unpack(snapshot["layers"]["F1"]["intersection"])==mark).all()
