import numpy as np

from serein.matching.evidence import observations, pack, unpack
from serein.matching.findings import build_findings
from serein.review.projections import dispute
from .fixtures import rectangle, separate_marks, two_doors


def test_round_trip_and_crossing_defect():
    parts,mask = two_doors()
    parts = [dict(id=f"P{i+1}",name=name,side="unknown",mask=pack(m)) for i,(_,name,_,m) in enumerate(parts)]
    assert np.array_equal(unpack(pack(mask)),mask)
    sources = [*observations("damage_sam",[("scratch", .91,mask,(0,0))],(96,64)),
               *observations("swin",[("scratch", .99,mask,(0,0))],(96,64))]
    rows, layers, dispositions = build_findings(sources,parts)
    assert len(rows) == 2 and len({r["defect_id"] for r in rows}) == 1
    assert [r["assignment"]["share"] for r in rows] == [.6,.4]
    assert [layers[r["id"]]["intersection"]["area"] for r in rows] == [6,4]
    assert all(r["agreement"] == "both" for r in rows)
    assert len(dispositions) == 2
    assert dispute(rows[0], "sticker")["damage_confidence"] == "medium"
    assert all(r["damage_type"] == "dislocation" and r["damage_confidence"] == "medium" for r in rows)
    from serein.rendering.groups import summary
    assert summary(rows, layers) == [{"ids": [r["id"] for r in rows], "share": 1.0, "seam": True}]


def test_disconnected_marks_stay_separate():
    mask = separate_marks()
    sources = observations("damage_sam",[("scratch", .94,mask,(0,0)),
                                         ("dent", .87,rectangle(18,29,30,4),(0,0))],(96,64))
    rows,_,_ = build_findings(sources,[])
    assert sorted(r["damage_type"] for r in rows) == ["dent","dislocation","dislocation"]
    assert all(r["assignment"]["share"] is None for r in rows)
