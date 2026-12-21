from serein.review.decisions import validate
from serein.review.projections import apply
from .fixtures import sample_answers


def test_review_projects_assignment_and_joint_without_inventing_geometry():
    def question(i, kind, **kw):
        return dict(target_id=f"T{i}",kind=kind,omitted_reason=None,**kw)
    qs = [question(1,"damage",finding_id="F1"),
          question(2,"assign_part",finding_id="F2",offered_codes=["front_fender"]),
          question(3,"joint",joint_id="J1"),question(4,"missing",finding_id="F3"),
          question(5,"damage",finding_id="F2")]
    def row(i,assignment):
        return dict(id=f"F{i}",defect_id=f"D{i}",evidence_ids=[str(i)],agreement="both",damage_confidence="high",
                    review="proposed",assignment=assignment)
    source = dict(part_id=None,name=None,side="unknown",source="unassigned",share=None,confidence="unknown")
    local = dict(parts=[dict(id="P1",name="front_bumper"),dict(id="P2",name="front_fender")],
                 findings=[row(i,source.copy()) for i in range(1,4)],exclusions=[],notes=[],unassigned=["F2"],
                 review_queue=[],joints=[dict(id="J1",part_ids=["P1","P2"],state="candidate",displaced_ids=[],reason="gap")])
    yes,no = validate(sample_answers(),qs)
    assert len(yes)==5 and not no
    result = apply(local,yes,no)
    a,b,c = result["findings"]
    assert a["damage_confidence"]=="medium" and local["findings"][0]["damage_confidence"]=="high"
    assert b["assignment"]==dict(source,name="front_fender",source="luna",confidence="medium")
    assert b["damage_confidence"]=="high"
    assert c["review"]=="note"
    assert result["joints"][0]["displaced_ids"]==["P1"]
