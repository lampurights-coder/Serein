from copy import deepcopy

from serein.matching.evidence import pack,observations
from serein.matching.findings import build_findings
from .fixtures import rectangle


def test_same_name_instances_and_generic_light_agreement():
    left = rectangle(10,15,14,14)
    right = rectangle(62,15,14,14)
    parts = [dict(id="P1",name="left headlight",side="left",mask=pack(left)),
             dict(id="P2",name="left headlight",side="left",mask=pack(right))]
    left_damage=rectangle(15,20,3,3)
    right_damage=rectangle(66,20,3,3)
    sources=[*observations("damage_sam",[("lamp broken",.87,left_damage,(0,0)),
                                        ("lamp broken",.92,right_damage,(0,0))],(96,64)),
             *observations("swin",[("broken headlight",.8,left_damage,(0,0))],(96,64))]
    original=deepcopy(sources)
    findings,layers,disposition = build_findings(sources,parts)
    assert [(r["assignment"]["part_id"],r["agreement"]) for r in findings]==[("P1","both"),("P2","sam_only")]
    assert {r["damage_type"] for r in findings}=={"broken headlight"}
    assert set(layers)=={r["id"] for r in findings}
    assert {r["evidence_id"] for r in disposition}=={s["id"] for s in sources}
    assert sources==original


def test_bridge_is_not_a_transitive_agreement():
    first=rectangle(15,20,5,3)
    second=rectangle(23,20,5,3)
    bridge=rectangle(15,20,13,3)
    sources=[*observations("damage_sam",[("scratch",.94,first,(0,0)),("scratch",.9,second,(0,0))],(96,64)),
             *observations("swin",[("scratch",.92,bridge,(0,0))],(96,64))]
    findings,_,_ = build_findings(sources,[])
    assert len(findings)==3 and all(r["agreement"]!="both" for r in findings)


def test_taillight_damage_aliases_pair_only_where_the_marks_overlap():
    panel = rectangle(10, 10, 50, 30)
    match = rectangle(14, 14, 9, 8)
    second = rectangle(44, 22, 10, 8)
    parts = [dict(id="P1", name="tail_light", side="right", mask=pack(panel))]
    evidence = [
        *observations("damage_sam", [("lamp broken", .9, match, (0, 0))], (96, 64)),
        *observations("swin", [("broken headlight", .8, match, (0, 0)),
                               ("broken headlight", .85, second, (0, 0))], (96, 64)),
    ]
    findings, _, _ = build_findings(evidence, parts)
    assert [(row["damage_type"], row["agreement"]) for row in findings] == [
        ("broken taillight", "both"), ("broken taillight", "swin_only"),
    ]
    assert len(findings[0]["evidence_ids"]) == 2
