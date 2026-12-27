import numpy as np
from serein.matching.evidence import observations,pack
from serein.matching.assignment import DENT_CENTER_OWNER, assign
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


def test_scratch_cutoff_keeps_one_panel_at_eighty_percent():
    mark = np.zeros((768, 1024), dtype=bool)
    mark[302:322, 300:320] = True
    bumper = np.zeros_like(mark)
    bumper[306:363, 270:389] = True
    fender = np.zeros_like(mark)
    fender[259:299, 270:389] = True
    parts = [(dict(id="P1", name="rear_bumper"), bumper),
             (dict(id="P2", name="rear_quarter_panel"), fender)]
    (part, _, share, state, _), = assign(mark, parts, damage_type="scratch")
    assert part["id"] == "P1" and share == .80 and state == "direct"
    bumper[306] = False
    owners = assign(mark, parts, damage_type="scratch")
    assert {part["id"] for part, *_ in owners} == {"P1", "P2"}
    assert all(state == "seam_supported" for _, _, _, state, _ in owners)


def test_rear_quarter_trunk_conflict_needs_one_corroborated_label():
    # 040493: SAM calls nearly the entire quarter panel a trunk lid too.
    deck = np.ones((50, 100), bool)
    quarter = deck.copy()
    quarter[:, 88:] = False
    mark = np.zeros_like(deck)
    mark[20:30, 79:89] = True
    trunk = dict(id="T", name="trunk_lid", side="na")
    panel = dict(id="Q", name="rear_quarter_panel", side="left", label_corroborated=True)
    for label in ("scratch", "paint damage"):
        def match(a, b, outline=quarter):
            return assign(mark, [(a, deck), (b, outline)], damage_type=label)[0]
        part, intersection, share, state, _ = match(trunk, panel)
        assert part == panel and state == "direct" and share == .9
        assert np.array_equal(intersection, mark & quarter)
        assert match(trunk, panel | {"label_corroborated": False})[0] is None
        assert match(trunk | {"label_corroborated": True}, panel)[0] is None
        assert match(trunk, panel, mark)[0] is None


def test_replay_quarter_panel_conflict_uses_saved_masks():
    import json
    from serein.matching.snapshot import read_snapshot

    panel = np.ones((40, 100), bool)
    panel[:, 88:] = False
    deck = np.ones_like(panel)
    mark = np.zeros_like(panel)
    mark[20:30, 79:89] = True
    frame = (100, 40)
    ev = observations("parts_sam", [
        ("rear quarter panel", .98, panel, (0, 0)), ("trunk lid", .96, deck, (0, 0))
    ], frame)
    yolo = panel.copy()
    yolo[20:30, 88] = True
    ev += observations("parts_yolo", [("Left Quarter Panel", .80, yolo, (0, 0))], frame)
    ev += observations("swin", [("scratch", .9, mark, (0, 0))], frame)
    parts = fuse_links([("SAM", "trunk lid", .96, deck),
                        ("S+Y", "Left Quarter Panel", .98, yolo)], ev, frame)
    for p in parts:
        p["label_corroborated"] = False
    rows, layers, disposition = build_findings(ev, parts)
    assert rows[0]["assignment"]["part_id"] is None
    old = dict(matching_version=11, layers=layers, disposition=disposition, evidence=ev,
               local=dict(parts=parts, findings=rows, unassigned=["F1"], exclusions=[]),
               transform=dict(working=frame))
    replay, changed = read_snapshot(json.dumps(old))
    assert changed == {"F1"} and not replay["local"]["unassigned"]
    assert replay["local"]["findings"][0]["assignment"]["name"] == "rear_quarter_panel"
    assert replay["layers"]["F1"]["intersection"]["area"] == 100



def test_dent_center_breaks_overlap_tie_without_changing_other_damage():
    damage = np.zeros((80, 100), dtype=bool)
    damage[31:37, 68:74] = True
    bumper = np.zeros_like(damage)
    bumper[25:60, 5:85] = True
    fender = np.zeros_like(damage)
    fender[10:47, 63:97] = True
    wheel = np.zeros_like(damage)
    wheel[38:42, 68:74] = True
    panels = [
        ({"id": "bumper", "name": "front_bumper", "side": "unknown"}, bumper),
        ({"id": "fender", "name": "front_fender", "side": "unknown"}, fender),
        ({"id": "wheel", "name": "front_wheel", "side": "unknown"}, wheel),
    ]

    (part, intersection, share, state, reason), = assign(damage, panels, damage_type="dent")
    assert part["id"] == "fender"
    assert np.array_equal(intersection, damage)
    assert (share, state, reason) == (1.0, "direct", DENT_CENTER_OWNER)
    for damage_type in ("scratch", "paint damage"):
        (part, *_), = assign(damage, panels, damage_type=damage_type)
        assert part is None


def test_scratch_eighty_percent_precedes_neighbor_search():
    mark = np.ones((10, 100), bool)
    x = np.indices(mark.shape)[1]
    door = (dict(id="A", name="rear_door"), x < 80)
    panel = (dict(id="B", name="rear_quarter_panel"), x >= 80)
    trim = (dict(id="C", name="rocker_panel"), x >= 99)
    (owner, _, share, state, _), = assign(mark, [door, panel, trim], damage_type="scratch")
    assert (owner["id"], share, state) == ("A", .80, "direct")
    links = assign(mark, [(door[0], x < 79), (panel[0], x >= 79), trim], damage_type="scratch")
    assert {(p["id"], share, state) for p, _, share, state, _ in links} == {
        ("A", .79, "seam_supported"), ("B", .21, "seam_supported")}
    for other in (trim, (panel[0], x < 25), (dict(id="W", name="rear_wheel"), x >= 80)):
        (part, _, share, state, _), = assign(mark, [door, other], damage_type="scratch")
        assert (part["id"], share, state) == ("A", .80, "direct")
