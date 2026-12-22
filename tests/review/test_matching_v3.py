import numpy as np
from serein.matching.evidence import observations,pack
from serein.matching.assignment import assign
from serein.matching.findings import build_findings
from serein.review.projections import apply
from serein.matching.snapshot import repair_saved_doors
from serein.matching.parts import fuse_links

def test_border_and_conflict():
    m=np.ones((20,100),bool)
    a=m.copy()
    a[:,55:]=False
    for start,count in [(50,2),(30,1)]:
        b=m.copy()
        b[:,:start]=False
        result=assign(m,[({"id":"A"},a),({"id":"B"},b)])
        assert len(result)==count
        if count==2:
            assert [v[2] for v in result]==[.55,.50]
        else:
            assert result[0][0] is None

def test_duplicates_keep_all_sources_and_weak_part_confidence():
    m=np.ones((20,100),bool)
    a=m.copy()
    a[:,20:]=False
    b=m.copy()
    b[:,:2]=False
    parts=[dict(name="hood",side="na",id=pid,mask=pack(a)) for pid in ("A","B")]
    ev=observations("swin",[("dent",.8,b,(0,0)),("dent",.9,m,(0,0))],(100,20))
    ev+=observations("damage_sam",[("dent",.95,m,(0,0))],(100,20))
    rows,layers,disp=build_findings(ev,parts)
    row,=rows
    assert row["agreement"]=="both" and len(row["evidence_ids"])==len(disp)==3
    assert row["assignment"]["confidence"]=="medium" and row["assignment"]["share"]==.2
    assert all(x["links"]==[row["id"]] for x in disp)

def test_consistent_names():
    m=np.ones((20,100),bool)
    parts=[dict(name="rear_door",side="unknown",id="A",mask=pack(m))]
    ev=observations("swin",[(k,.98,m,(0,0)) for k in ("scratch","dent")],(100,20))
    rows,_,_=build_findings(ev,parts)
    local=dict(parts=parts,findings=rows,joints=[],review_queue=[])
    def vote(fid,verdict):
        return dict(kind="rename_part",finding_id=fid),dict(verdict=verdict,confidence="high",reason="other",part_code="front_door")
    for votes,name in [([vote("F1","rename")],"front_door"),([vote("F1","rename"),vote("F2","keep")],"rear_door")]:
        result=apply(local,votes,[])
        assert result["parts"][0]["name"]==name
        assert {r["assignment"]["name"] for r in result["findings"]}=={name}
    assert parts[0]["name"]=="rear_door"

def test_do_not_restore_glass_as_door():
    m=np.ones((20,100),bool)
    glass=m.copy()
    glass[8:]=False
    ev=observations("parts_sam",[(k,.97,m,(0,0)) for k in ("front door","rear door")]+[("rear side window",.9,glass,(0,0))],(100,20))
    parts=fuse_links([("SAM",e["native_class"],.97,glass if "window" in e["native_class"] else m) for e in ev],ev,(100,20))
    ev+=observations("parts_yolo",[("Left Rear Door",.97,m,(0,0))],(100,20))
    ev+=observations("swin",[("scratch",.95,glass,(0,0))],(100,20))
    rows,layers,_=build_findings(ev,parts)
    snapshot=dict(local=dict(parts=parts,findings=rows,unassigned=["F1"]),layers=layers,evidence=ev,transform=dict(working=(100,20)))
    assert not repair_saved_doors(snapshot)
    assert rows[0]["assignment"]["part_id"] is None


def test_same_bumper_outlines_do_not_compete_with_each_other():
    mark = np.zeros((60, 100), bool)
    mark[20:40, 30:50] = True
    broad = np.ones_like(mark)
    narrow = broad.copy()
    narrow[:, 70:] = False
    for name in ("front_bumper", "rear_bumper"):
        a = dict(id="P1", name=name, score=.94)
        b = dict(id="P2", name=name, score=.48)
        parts = [(b, narrow), (a, broad)]
        (owner, pixels, share, _, _), = assign(mark, parts)
        assert owner == a and share == 1 and np.array_equal(pixels, mark)
        plate = (dict(id="P3", name="license_plate"), mark)
        assert assign(mark, parts + [plate])[0][0] is None
    assert assign(mark, [(a, broad), (dict(b, name="front_bumper"), narrow)])[0][0] is None


def test_scratch_can_link_to_each_panel_along_a_seam():
    shape = (768, 1024)
    mark = np.zeros(shape, bool)
    mark[320:338, 375:500] = True
    bumper = np.zeros_like(mark)
    bumper[338:515, 250:515] = True
    headlight = np.zeros_like(mark)
    headlight[265:320, 325:486] = True
    fender = np.zeros_like(mark)
    fender[265:338, 500:590] = True
    parts = [
        (dict(id=f"P{i}", name=name), mask)
        for i, (name, mask) in enumerate(zip(
            ("front_bumper", "headlight", "front_fender"), (bumper, headlight, fender)
        ))
    ]
    result = assign(mark, parts, damage_type="scratch")
    assert {p["name"] for p, _, _, _, _ in result} == {p["name"] for p, _ in parts}
    assert all(share == 0 and state == "seam_supported" for _, _, share, state, _ in result)
    assert assign(mark, parts, damage_type="dent")[0][0] is None
    assert {p["name"] for p, *_ in assign(mark, parts[:2], damage_type="scratch")} == {
        "front_bumper", "headlight",
    }
    outside = np.roll(mark, 310, axis=1)
    assert assign(outside, parts, damage_type="scratch")[0][0] is None


def test_trunk_dent_wins_a_hood_conflict_with_rear_context():
    shape = (160, 240)
    deck = np.zeros(shape, bool)
    deck[40:100, 90:185] = True
    hood = deck.copy()
    hood[:, 174:] = False
    dent = np.zeros_like(deck)
    dent[60:80, 128:150] = True
    bumper = np.zeros_like(deck)
    bumper[102:120, 91:185] = True
    tail = np.zeros_like(deck)
    tail[98:116, 186:201] = True

    panels = [
        (dict(id=name, name=name, label_corroborated=True), mask)
        for name, mask in (("trunk_lid", deck), ("hood", hood),
                           ("rear_bumper", bumper), ("tail_light", tail))
    ]
    (part, intersection, share, state, _), = assign(dent, panels, damage_type="dent")
    assert part["name"] == "trunk_lid" and share == 1 and state == "direct"
    assert np.array_equal(intersection, dent)
    assert assign(dent, panels, damage_type="scratch")[0][0] is None
    assert assign(dent, panels[:-1], damage_type="dent")[0][0] is None
    front = (dict(id="headlight", name="headlight", label_corroborated=True), tail)
    assert assign(dent, panels + [front], damage_type="dent")[0][0] is None


def test_scratch_cutoff_keeps_one_panel_at_ninety_percent():
    mark = np.zeros((768, 1024), dtype=bool)
    mark[302:322, 300:320] = True
    bumper = np.zeros_like(mark)
    bumper[304:363, 270:389] = True
    fender = np.zeros_like(mark)
    fender[259:299, 270:389] = True
    parts = [(dict(id="P1", name="rear_bumper"), bumper),
             (dict(id="P2", name="rear_quarter_panel"), fender)]
    (part, _, share, state, _), = assign(mark, parts, damage_type="scratch")
    assert part["id"] == "P1" and share == .90 and state == "direct"
    bumper[304] = False
    owners = assign(mark, parts, damage_type="scratch")
    assert {part["id"] for part, *_ in owners} == {"P1", "P2"}
    assert all(state == "seam_supported" for _, _, _, state, _ in owners)
