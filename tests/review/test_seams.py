from serein.matching.evidence import pack
from serein.matching.joints import proposals
from .fixtures import rectangle


def test_local_gap_and_intact_seam():
    a = rectangle(4,10,32,35)
    b = rectangle(37,10,36,35)
    parts = [dict(id="P1",name="front_fender",side="left",mask=pack(a),evidence_ids=["s1"]),
             dict(id="P2",name="front_bumper",side="na",mask=pack(b),evidence_ids=["s2"])]
    assert proposals(parts) == []
    b[25:35,37:43] = False
    parts[1]["mask"] = pack(b)
    joint, = proposals(parts)
    assert joint["part_ids"] == ["P1","P2"] and joint["displaced_ids"] == []
    assert joint["state"] == "candidate" and joint["box"][3] == 10
    parts[1]["name"] = "rear_door"
    assert proposals(parts) == []


def test_clipped_panel_and_bilateral_conflict_do_not_propose_joints():
    first=rectangle(0,10,32,35)
    second=rectangle(33,10,36,35)
    second[25:35,33:39]=False
    parts=[dict(id="P1",name="front_fender",side="left",mask=pack(first),evidence_ids=["a"]),
           dict(id="P2",name="front_bumper",side="na",mask=pack(second),evidence_ids=["b"])]
    assert not proposals(parts)
    parts[0]["mask"]=pack(rectangle(3,10,29,35))
    parts[1]["side"]="right"
    assert not proposals(parts)
    parts[1]["side"]="na"
    assert proposals(parts)==proposals(parts) and len(proposals(parts))==1
