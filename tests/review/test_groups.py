import numpy as np
from serein.rendering.groups import summary,combined,display_groups
from serein.matching.evidence import pack,unpack

def make(items):
    findings,layers=[],{}
    for i,(pid,kind,x,w) in enumerate(items):
        fid=str(i)
        findings.append(dict(id=fid,damage_type=kind,assignment=dict(part_id=pid,name="bumper",side="na")))
        m=np.zeros((20,110),bool)
        m[:,x:x+w]=True
        layers[fid]=dict(damage=pack(m),intersection=pack(m) if pid else None)
    return findings,layers

def test_containment_and_separation():
    rows,layers=make([("a","dent",10,50),("a","dent",15,8),("b","dent",15,8),
                      ("a","scratch",15,8),("a","dent",65,10),(None,"dent",15,8),(None,"dent",15,8)])
    assert summary(rows,layers)==[dict(ids=["0","1"],share=1)]
    assert len(rows)==7

def test_union_keeps_both_edges_without_bridging_separate_marks():
    rows,layers=make([("a","crack",0,50),("a","crack",14,50),("a","crack",28,50)])
    groups=display_groups(rows,layers)
    assert list(map(len,groups))==[2,1]
    for layer in ["damage","intersection"]:
        mask=unpack(combined(groups[0],layers,layer))
        assert mask[:,:64].all() and not mask[:,64:].any()
