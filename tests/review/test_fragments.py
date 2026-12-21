import numpy as np
import pytest
from serein.matching.findings import build_findings
from serein.matching.evidence import observations

@pytest.mark.parametrize("label,second,isolated,expected",[
    ("dent",False,False,1),("scratch",False,False,2),
    ("dent",True,False,2),("dent",False,True,1)])
def test_fragment_protection(label,second,isolated,expected):
    m=np.zeros((768,1024),bool)
    m[3:7,3:5]=True
    fragment=m.copy()
    if not isolated:
        m[100:200,100:200]=True
    ev=observations("damage_sam",[(label,.9,m,(0,0))],(1024,768))
    if second:
        ev+=observations("swin",[(label,.85,fragment,(0,0))],(1024,768))
    rows,_,audit=build_findings(ev,[])
    assert len(rows)==expected
    suppressed=[x for x in audit if x["state"]=="suppressed"]
    assert bool(suppressed)==(not isolated and not second and label=="dent")
    if second:
        assert any(x["agreement"]=="both" for x in rows)

def test_fragment_inside_other_large_dent():
    m=np.zeros((768,1024),bool)
    m[100:200,100:200]=True
    m[201:205,150:152]=True
    other=m.copy()
    other[200:206,100:200]=True
    ev=observations("damage_sam",[("dent",.9,m,(0,0))],(1024,768))
    ev+=observations("swin",[("dent",.9,other,(0,0))],(1024,768))
    rows,layers,audit=build_findings(ev,[])
    assert len(rows)==1 and rows[0]["agreement"]=="both"
    assert layers["F1"]["damage"]["area"]==other.sum()
