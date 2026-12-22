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


@pytest.mark.parametrize("scale", [1, 2])
def test_dot_filter_for_new_and_saved_inspections(scale):
    import io
    import json
    from PIL import Image
    from serein.matching.snapshot import build, read_snapshot, retain_findings

    image = Image.new("RGB", (1024 * scale, 768 * scale))
    raw = io.BytesIO()
    image.save(raw, format="JPEG")
    mask = np.zeros((768, 1024), bool)
    mask[396:398, 481:483] = True
    mask[423:426, 753:759] = True
    mask[430, 660:746] = True
    mask = np.repeat(np.repeat(mask, scale, axis=0), scale, axis=1)
    damage = {"damage": "scratch", "score": .9, "box_xywh": [0, 0, *image.size]}
    capture = ({}, [], {"swin": [(damage, mask)]})
    fresh, _ = build(image, capture, raw.getvalue(), 0)
    assert list(fresh["layers"]) == ["F3"]
    assert fresh["layers"]["F3"]["damage"]["area"] == 86 * scale**2
    assert fresh["local"]["unassigned"] == ["F3"]
    assert [d["state"] for d in fresh["disposition"]] == ["suppressed", "suppressed", "linked"]

    # Recreate an older inspection and a reviewed report with stale dot IDs.
    rows, layers, audit = build_findings(fresh["evidence"], [])
    old = dict(fresh, layers=layers, disposition=audit)
    old["local"] = dict(fresh["local"], findings=rows, unassigned=list(layers))
    old["missing"] = [{"finding_id": "F1"}]
    replay, _ = read_snapshot(json.dumps(old))
    assert replay["layers"] == fresh["layers"] and not replay["missing"]
    reviewed = dict(old["local"], notes=["F1"], review_queue=["F2", "F3"])
    retain_findings(reviewed, replay["layers"])
    assert reviewed["findings"] == fresh["local"]["findings"]
    assert reviewed["notes"] == [] and reviewed["review_queue"] == ["F3"]


def test_dot_filter_uses_full_damage_not_panel_overlap():
    from serein.matching.snapshot import suppress_dots

    layers = {
        "F1": {"damage": {"box": [1, 1, 10, 10], "area": 88}},
        "F2": {"damage": {"box": [2, 2, 11, 1], "area": 11},
               "intersection": {"box": [2, 2, 1, 1], "area": 1}},
    }
    local = dict(findings=[dict(id="F1", damage_type="dent", agreement="both"),
                           dict(id="F2", damage_type="scratch")],
                 unassigned=[], notes=[], review_queue=[])
    suppress_dots(dict(layers=layers, local=local, missing=[], disposition=[],
                       transform={"working": [1024, 768]}))
    assert list(layers) == ["F2"]
    assert [row["id"] for row in local["findings"]] == ["F2"]
