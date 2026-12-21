from tools.review_eval.run import evaluate
from tools.review_eval.benchmark import benchmark


def test_repeatable_grouped_ab_comparison():
    row=dict(type="scratch",part="hood",box=[0,0,10,4])
    cases=[dict(id=f"I{i}",vehicle_case_group=f"V{i}",source_provenance="independent_human",
                reference_human_labels=[row]) for i in range(12)]
    data=dict(cases=cases,recorded={c["id"]:{"A":[row,row],"B":[row,row],"C":[row]} for c in cases})
    report=evaluate(data)
    assert evaluate(data)==report
    assert report["authority"]=="shadow"
    assert report["per_type"]["scratch"]["any"]["intervals"]["C_minus_B"][0]>.3


def test_benchmark_preserves_unmeasured_fields():
    report=benchmark([{"A":{"local_ms":200},"B":{"local_ms":210}}])
    assert report["local_p95_ms"]["within_limit"]
    assert report["peak_process_bytes"]["status"]=="unmeasured"
