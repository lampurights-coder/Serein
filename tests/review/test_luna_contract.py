from copy import deepcopy

from serein.review.decisions import validate
from .fixtures import sample_answers


def test_partial_and_wrong_kind_are_independent():
    sample=sample_answers()
    questions=[dict(target_id="T1",kind="damage",omitted_reason=None),
               dict(target_id="T2",kind="assign_part",offered_codes=["front_fender"],omitted_reason=None),
               dict(target_id="T5",kind="damage",omitted_reason="budget")]
    altered=deepcopy(sample)
    altered["answers"][1]["kind"]="missing"
    usable,unresolved=validate(altered,questions)
    assert [q["target_id"] for q,_ in usable]==["T1"]
    assert [reason for _,reason in unresolved]==["invalid_answer","budget"]
    assert len(validate(None,questions)[1])==3
