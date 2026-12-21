from tools.review_eval.cases import Case
from tools.review_eval.match import match
from tools.review_eval.reviews import summarize
from tools.review_eval.score import compare,decision
from tools.review_eval.split import grouped_split

ROW = dict(type="scratch",part="front_door",box=[1,1,10,4])


def test_one_to_one_and_legacy_labels():
    assert match([ROW],[ROW,ROW])["fp"]==1
    mixed=dict(ROW,type=["scratch","dent"])
    assert match([ROW],[mixed],legacy="any")["fp"]==0
    assert match([ROW],[mixed],legacy="all")["fp"]==1


def test_training_cases_and_duplicate_views_never_leak():
    cases=[Case(str(i),f"g{i//2}", "independent_human",(ROW,)) for i in range(10)]
    cases.append(Case("train","g1","training",(ROW,),("training_overlap",)))
    split=grouped_split(cases)
    assert split["train"]==split["2"]==split["3"]=="tuning"
    assert all(split[str(i)]==split[str(i+1)] for i in range(0,10,2))
    assert "holdout" in split.values()


def test_compute_paired_improvement_and_shadow_gate():
    cases=[Case(str(i),str(i),"independent_human",(ROW,)) for i in range(10)]
    recorded={c.id:{"A":[],"B":[ROW,ROW],"C":[ROW]} for c in cases}
    result=compare(cases,recorded,"scratch",trials=200)
    assert result["intervals"]["C_minus_B"][0]>0.3
    assert "owner approval" in decision(result,task="damage",independent_minimum=5,
                                       high_precision=.98,medium_precision=.86,wrong_change_rate=.04)
    assert "insufficient" in decision(result,task="damage",independent_minimum=None,
                                      high_precision=.98,medium_precision=.86,wrong_change_rate=.04)


def test_reused_answers_cannot_count_as_three_trials():
    base=dict(case_id="one",fresh_trial=True,decision="visible")
    data=[dict(base,attempt_id="A1"),dict(base,attempt_id="A1",reused=True),dict(base,attempt_id="A2")]
    assert summarize(data)["stability"]["total"]==0
    assert summarize(data+[dict(base,attempt_id="A3")])["stability"]["rate"]==1
