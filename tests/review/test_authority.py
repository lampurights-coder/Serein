from serein.evaluation.score import decision,metrics


def test_absent_baseline_and_unratified_calibration():
    assert metrics([0,0,0])["f1"] is None
    data=dict(groups=25,intervals={"C_minus_B":[.1,.2]},by_variant={"B":{"tp":0,"fp":0}})
    common=dict(independent_minimum=10,high_precision=.95,medium_precision=.8,wrong_change_rate=.05)
    assert decision(data,task="damage",**common)=="missing evidence or baseline"
    assert "requires owner approval" in decision(data,task="confidence",calibration_delta=.05,**common)
    assert "harmful" in decision(data,task="damage",**(common|{"wrong_change_rate":.06}))



def test_approval_is_per_task_and_does_not_change_live_authority():
    from serein.review.policy import Policy
    import pytest
    policy=Policy(owner="owner")
    kwargs=dict(task="damage",damage_type="scratch",evidence={"grouped_cases":50},owner="owner",
                approval_reference="explicit-fixture-approval")
    with pytest.raises(ValueError):
        policy.record_approval(decision="insufficient independent groups",**kwargs)
    record=policy.record_approval(decision="eligible for owner approval",**kwargs)
    assert record["authority"]==policy.authority=="shadow"
    assert record["damage_type"]=="scratch" and record["owner_approval"]
