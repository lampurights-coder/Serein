from copy import deepcopy

import pytest

from serein.review.projections import apply


@pytest.mark.parametrize("verdict,choice,state,displaced",[
    ("present","a","verified",["P1"]),("present","b","verified",["P2"]),
    ("present","both","verified",["P1","P2"]),("present","unclear","unclear",[]),
    ("absent","na","rejected",[]),
])
def test_joint_responsibility_preserves_independent_damage(verdict,choice,state,displaced):
    separate=dict(id="F1",assignment=dict(side="left",part_id="P2",share=.8),
                  agreement="sam_only",evidence_ids=["sample"],defect_id="D1")
    local=dict(parts=[dict(id="P1",name="hood"),dict(id="P2",name="front_fender")],
               joints=[dict(id="J1",part_ids=["P1","P2"],displaced_ids=[],state="candidate")],
               findings=[separate],notes=[],review_queue=[],unassigned=[])
    before=deepcopy(local)
    review=apply(local,[(dict(kind="joint",joint_id="J1"),dict(verdict=verdict,reason="visible_gap",displaced=choice))],[])
    joint,=review["joints"]
    assert joint["displaced_ids"]==displaced and joint["state"]==state
    assert review["findings"]==local["findings"] and local==before
