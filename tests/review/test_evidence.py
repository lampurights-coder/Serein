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
    assert all(r["damage_type"] == "scratch" and r["damage_confidence"] == "high" for r in rows)
    from serein.rendering.groups import summary
    assert summary(rows, layers) == []  # Each panel has its own direct link.


def test_disconnected_marks_stay_separate():
    mask = separate_marks()
    sources = observations("damage_sam",[("scratch", .94,mask,(0,0)),
                                         ("dent", .87,rectangle(18,29,30,4),(0,0))],(96,64))
    rows,_,_ = build_findings(sources,[])
    assert sorted(r["damage_type"] for r in rows) == ["dent","dislocation","dislocation"]
    assert all(r["assignment"]["share"] is None for r in rows)


def test_two_panel_scratch_uses_union_and_exclusive_pixels():
    x = np.indices((20, 100))[1]
    mark = x >= 0

    def result(end, start, score=.92):
        parts = [dict(id="P1", name="front_door", side="left", mask=pack(x < end)),
                 dict(id="P2", name="front_fender", side="left", mask=pack(x >= start))]
        evidence = observations("swin", [("scratch", score, mark, (0, 0))], (100, 20))
        rows, _, _ = build_findings(evidence, parts, damage_threshold=.30)
        return [(r["damage_type"], r["ownership_state"]) for r in rows]

    scratch = [("scratch", "direct")] * 2
    seam = [("dislocation", "edge_supported")] * 2
    assert result(40, 60) == seam   # Exactly 80% combined
    assert result(40, 59) == scratch
    assert result(75, 75) == scratch
    assert result(76, 76) == seam
    assert result(70, 23) == seam   # Shared pixels cannot rescue a 23% exclusive share
    assert result(80, 80) == scratch[:1]
    assert result(50, 50, .20) == seam  # Special seam cutoff cannot promote a weak scratch
