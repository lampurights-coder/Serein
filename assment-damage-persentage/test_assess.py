import json
import pytest
from PIL import Image
from assess import prepare, decide, assess, mask


def sample(label="rear bumper",damage="dent"):
    parts = {"parts/P1.json":dict(label=label, segment=[[0,0,10]])}
    marks = {"F1":dict(label=damage,part="parts/P1.json",segment=[[0,0,3]]),
             "F2":dict(label="scratch",part="parts/P1.json",segment=[[0,2,5]])}
    return prepare(Image.new("RGB",(100,100)), parts, marks)[0]


def row(area=40, count=20, dislocation=0):
    return dict(id="P1", label="rear bumper", reason="test",
                points=dict(area=area, count=count, dislocation=dislocation))


@pytest.mark.parametrize("score,action", [(44,"repair"), (45,"repair"), (46,"replace")])
def test_replacement_cutoff(score, action):
    parts = {"parts/P1.json": dict(label="rear bumper", segment=[[0,0,100]])}
    marks = {"F1": dict(label="dent", part="parts/P1.json", segment=[[0,0,10]])}
    data, _ = prepare(Image.new("RGB",(100,1)), parts, marks, full_area_percent=20)
    result = decide(data, [row(area=25,count=score-25)])[0]
    assert (result["total"], result["action"]) == (score, action)


def test_union_and_cutoff():
    data=sample()
    assert data["targets"][0]["coverage_pct"]==50
    assert decide(data,[row(count=0)])[0]["action"]=="replace"
    rec=decide(sample(damage="dislocation"),[row(60,30,10)])[0]
    assert rec["total"]==100


@pytest.mark.parametrize("label",["front windshield","rear windshield","left headlight",
                                  "right tail light","fog lamp","taillight","brake lamp"])
def test_direct(label,tmp_path):
    report=assess(tmp_path,"test/",sample(label),[],None,None)
    rec=report["recommendations"][0]
    assert rec["action"]=="replace" and rec["total"] is None


def test_missing():
    data,_=prepare(Image.new("RGB",(100,100)),{},{"F1":dict(label="missing part",part=None,segment=[[0,0,5]])})
    answer=dict(id="F1",label="tail light",points=None,reason="empty socket")
    assert decide(data,[answer])[0]["action"]=="replace"
    assert decide(data,[dict(answer,label="unknown")])[0]["action"]=="review"
    with pytest.raises(ValueError):
        decide(data,[dict(answer,label="invented component")])


@pytest.mark.parametrize("rows", [[],[row(61)],[row(count=31)],[row(dislocation=1)],
                                   [row(-1)],[row(),row()],[dict(row(),id="P9")]])
def test_invalid(rows):
    with pytest.raises(ValueError):
        decide(sample(),rows)


def test_no_retry_or_rebill(tmp_path):
    calls=[]
    def send(body,key,rid):
        calls.append(rid)
        assert body["tools"]==[]
        return dict(status="completed",output=[dict(type="message",content=[
            dict(type="output_text",text=json.dumps({"rows":[row()]}))])])
    args=(tmp_path,"test/",sample(),[],"key",send)
    assert assess(*args)==assess(*args)
    assert len(calls)==1


def test_timeout(tmp_path):
    def timeout(*args):
        raise TimeoutError
    result = assess(tmp_path,"test/",sample(),[],"key",timeout)
    assert result["fallback"] == "network"
    assert assess(tmp_path,"test/",sample(),[],"key",timeout) == result


def test_invalid_mask():
    with pytest.raises(ValueError):
        mask([[0,-1,3]],(100,100))


@pytest.mark.parametrize("pixels,score",[(3999,7),(4000,60),(4001,60)])
def test_fifth_before_rounding(pixels,score):
    parts={"parts/P1.json":dict(label="rear bumper",segment=[[0,0,20000]])}
    marks={"F1":dict(label="dent",part="parts/P1.json",segment=[[0,0,pixels]])}
    data,_=prepare(Image.new("RGB",(20000,1)),parts,marks)
    assert decide(data,[row(area=7)])[0]["points"]["area"]==score


def test_previous_assessment_loaded_without_dispatch(tmp_path):
    saved=dict(recommendations=[dict(row(area=12),total=32,action="repair")])
    path=tmp_path/"result.json"
    path.write_text(json.dumps(saved))
    item=assess(tmp_path,"test/",sample(),[],None,None)["recommendations"][0]
    assert item["total"]==32 and item["action"]=="repair"
    assert json.loads(path.read_text())==saved


def test_avalai_uses_flash_lite_vision_and_json(monkeypatch):
    from assess import provider, provider_key, request_body, chat_body

    monkeypatch.setenv("SEREIN_ASSESSMENT_PROVIDER", "avalai")
    monkeypatch.setenv("AVALAI_API_KEY", "test-avalai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai")
    assert provider() == "avalai"
    assert provider_key() == "test-avalai"
    body = request_body(sample(), [Image.new("RGB", (100, 100))], max_output_tokens=700)
    request = chat_body(body)
    assert request["model"] == "gemini-2.5-flash-lite"
    assert request["max_tokens"] == 700
    assert request["response_format"]["type"] == "json_schema"
    assert request["messages"][1]["content"][1]["type"] == "image_url"


def test_explicit_retry_archives_failed_attempt_and_reuses_success(tmp_path):
    calls = []

    def respond(body, key, request_id):
        calls.append(request_id)
        if len(calls) == 1:
            return dict(id="failed", status="incomplete")
        return dict(id="success", status="completed", output=[dict(type="message", content=[
            dict(type="output_text", text=json.dumps({"rows":[row()]}))])])

    args = (tmp_path, "test/", sample(), [], "key", respond)
    with pytest.raises(ValueError):
        assess(*args)
    with pytest.raises(RuntimeError):
        assess(*args)
    report = assess(*args, retry=True)
    assert assess(*args) == report
    assert len(set(calls)) == 2
    archived, = (tmp_path / "attempts").iterdir()
    assert (archived / "request.id").read_text() == calls[0]
    assert json.loads((archived / "receipt.json").read_text())["id"] == "failed"


def test_saved_assessment_can_rerun_and_survives_failure(tmp_path):
    calls = []

    def respond(body, key, request_id):
        calls.append(request_id)
        if len(calls) == 2:
            return dict(id=request_id, status="incomplete")
        return dict(id=request_id, status="completed", output=[dict(type="message", content=[
            dict(type="output_text", text=json.dumps({"rows":[row()]}))])])

    args = (tmp_path, "test/", sample(), [], "key", respond)
    first = assess(*args)
    with pytest.raises(ValueError):
        assess(*args, retry=True)
    assert assess(*args) == first
    latest = assess(*args, retry=True)
    assert latest["receipt"]["id"] != first["receipt"]["id"]
    assert len(set(calls)) == 3
    assert len(list((tmp_path / "attempts").glob("*/result.json"))) == 2

def test_duplicate_bumper_masks_share_one_score_and_vacancy():
    from assess import prepare_with_panels

    def segment(y, start, end):
        return [[y, start, end]]

    parts = {
        "parts/P8.json": dict(label="rear bumper", segment=segment(1, 0, 10)),
        "parts/P9.json": dict(label="rear bumper", segment=segment(1, 0, 40)),
        "parts/P5.json": dict(label="trunk lid", segment=segment(1, 0, 15)),
    }
    damage = {
        "F1": dict(label="dent", part="parts/P8.json", segment=segment(1, 0, 10)),
        "F2": dict(label="dent", part="parts/P9.json", segment=segment(1, 16, 23)),
        "F3": dict(label="dent", part="parts/P9.json", segment=segment(1, 16, 23)),
        "F4": dict(label="missing part", part=None, segment=segment(1, 20, 38)),
    }
    data, _, panels = prepare_with_panels(Image.new("RGB", (50, 20)), parts, damage)
    bumper, = data["targets"]
    assert bumper["id"] == "P9"
    assert set(bumper["part_ids"]) == {"P8", "P9"}
    assert bumper["findings"] == {"F2": "dent", "F4": "missing part"}
    assert bumper["missing_candidates"] == ["F4"]
    assert bumper["affected_pixels"] == 7 and bumper["visible_pixels"] == 25
    assert bumper["coverage_pct"] == 28
    assert panels["parts/P9.json"].sum() == 25
    assert data["unresolved"] == [{"id": "F1", "label": "dent"}]


def test_model_missing_bumper_identity_does_not_add_second_score():
    data = sample()
    data["targets"].append(dict(id="F3", label="missing part", findings={"F3":"missing part"}))
    result, = decide(data, [row(), dict(id="F3", label="rear bumper", points=None, reason="vacancy")])
    assert result["id"] == "P1" and result["total"] == 80
    assert result["findings"]["F3"] == "missing part"


def test_legacy_duplicate_scores_require_reassessment(tmp_path):
    from assess import cached_report

    saved = dict(recommendations=[
        dict(row(), id="F9", total=70),
        dict(row(), id="P8", total=100),
        dict(row(), id="P9", total=100),
    ])
    path = tmp_path / "result.json"
    path.write_text(json.dumps(saved))
    report = cached_report(path, sample())
    bumper, = report["recommendations"]
    assert report["needs_rescore"]
    assert bumper["action"] == "review" and bumper["total"] is None
    assert json.loads(path.read_text()) == saved


def vacancy_sample(with_dent=False):
    parts = {f"parts/P{i}.json": dict(label=label, segment=[[10, start, end]])
             for i, label, start, end in [(1, "front bumper", 5, 20), (2, "right headlight", 20, 30),
                                           (3, "front wheel", 15, 25), (4, "front windshield", 20, 27),
                                           (5, "rear bumper", 91, 99)]}
    marks = {"F1": dict(label="missing part", part=None, segment=[[10, 17, 23]])}
    if with_dent:
        marks["F2"] = dict(label="dent", part="parts/P1.json", segment=[[10, 6, 9]])
    return prepare(Image.new("RGB", (100, 80)), parts, marks)[0]


def shifted(pid="P1", points=None):
    return dict(id="F1", label="dislocation", dislocated_part_id=pid, points=points,
                reason="The edge is pulled away from the adjoining panel.")


def test_vacancy_uses_only_nearby_eligible_visible_parts_in_both_protocols():
    from assess import request_body, chat_body

    data = vacancy_sample()
    assert set(data["targets"][0]["dislocation_candidates"]) == {"P1", "P2"}
    body = request_body(data, [], route="openai")
    schema = body["text"]["format"]["schema"]
    props = schema["properties"]["rows"]["items"]["properties"]
    assert props["dislocated_part_id"]["anyOf"][0]["enum"] == ["P1", "P2"]
    assert chat_body(body)["response_format"]["json_schema"]["schema"] == schema


def test_displaced_part_gets_its_archived_id_and_one_score(tmp_path):
    calls = []
    data = vacancy_sample()
    answer = shifted(points=dict(area=5, dislocation=9, count=10))

    def send(body, key, rid):
        calls.append(rid)
        return dict(status="completed", output=[dict(type="message", content=[
            dict(type="output_text", text=json.dumps({"rows": [answer]}))])])

    report = assess(tmp_path, "local/", data, [], "fake", send)
    rec, = report["recommendations"]
    assert (rec["id"], rec["label"], rec["findings"]) == ("P1", "front bumper", {"F1": "dislocation"})
    assert rec["total"] == 24 and rec["action"] == "repair" and len(calls) == 1
    assert data["targets"][0]["findings"] == {"F1": "missing part"}


@pytest.mark.parametrize("pid", ["P3", "P4", "P5", "P99", "front bumper", None])
def test_unsupported_displaced_part_stays_in_review(pid):
    rec, = decide(vacancy_sample(), [shifted(pid)])
    assert rec["label"] == "unknown" and rec["action"] == "review" and rec["id"] == "F1"


def test_dislocation_joins_existing_panel_before_scoring():
    data = vacancy_sample(True)
    before = json.dumps(data)
    main = dict(row(area=1, count=20, dislocation=8), label="front bumper")
    rec, = decide(data, [main, shifted()])
    assert rec["id"] == "P1" and rec["findings"] == {"F1":"dislocation", "F2":"dent"}
    assert rec["damage_count"] == 2 and rec["affected_pixels"] == 3 and rec["total"] == 88
    assert rec["dislocations_from_missing"]["F1"] == shifted()["reason"]
    assert json.dumps(data) == before


def test_dislocated_lamp_and_unclear_equipment():
    data = vacancy_sample()
    rec, = decide(data, [shifted("P2")])
    assert rec["label"] == "right headlight" and rec["action"] == "replace" and rec["points"] is None
    unknown = dict(id="F1", label="unknown", dislocated_part_id=None, points=None, reason="Rope occludes edge")
    rec, = decide(data, [unknown])
    assert rec["action"] == "review" and rec["findings"] == {"F1":"missing part"}
    with pytest.raises(ValueError):
        decide(data, [dict(unknown, dislocated_part_id="P1")])


def test_two_standalone_marks_can_only_add_one_panel_score():
    from copy import deepcopy

    data = vacancy_sample()
    other = deepcopy(data["targets"][0])
    other.update(id="F3", findings={"F3": "missing part"})
    data["targets"].append(other)
    first = shifted(points=dict(area=4, dislocation=10, count=20))
    rec, = decide(data, [dict(shifted(), id="F3"), first])
    assert rec["id"] == "P1" and rec["total"] == 34
    assert rec["findings"] == {"F1": "dislocation", "F3": "dislocation"}


def test_normal_damage_keeps_existing_response_contract():
    from assess import request_body

    body = request_body(sample(), [], route="openai")
    props = body["text"]["format"]["schema"]["properties"]["rows"]["items"]["properties"]
    assert set(props) == {"id", "label", "points", "reason"}


@pytest.mark.parametrize("reply,expected", [
    ('{"rows":[]}', 'Missing P1'),
    ('{"rows":[{"id":"P18"}]}', 'Unexpected P18'),
    ('{"rows":[{"id":"P1","label":"hood","points":null}]}', 'rear bumper'),
    (json.dumps({"rows":[row(count=31)]}), 'count'),
    ('{"rows":', 'Invalid JSON'),
])
def test_private_rejection_history(tmp_path, reply, expected):
    import diagnostics
    calls = []
    def respond(body, key, request_id):
        calls.append(request_id)
        text = reply if len(calls)==1 else json.dumps({"rows":[row()]})
        return dict(status="completed", usage={"output_tokens":88}, output=[dict(type="message",
                    content=[dict(type="output_text",text=text)])])
    args = (tmp_path, "test/", sample(), [], "private-test-key", respond)
    with pytest.raises(ValueError):
        assess(*args)
    failure=tmp_path/"failure.json"
    assert failure.stat().st_mode & 0o777 == 0o600
    assert json.loads(failure.read_text())["reply"] == reply
    assert "private-test-key" not in failure.read_text()
    item, = diagnostics.history(tmp_path)
    assert expected in item["reason"] and item["tokens"] == 88
    assert "reply" not in item and len(calls)==1
    assert assess(*args, retry=True)["recommendations"]
    assert len(calls)==2 and not failure.exists()
    assert diagnostics.history(tmp_path)==[item]


def test_provider_failure_never_logs_exception_body(tmp_path):
    import diagnostics
    def fail(*args):
        raise RuntimeError("secret-error-detail")
    with pytest.raises(RuntimeError):
        assess(tmp_path, "test/", sample(), [], "private-test-key", fail)
    assert diagnostics.history(tmp_path)[0]["stage"]=="Contact provider"
    assert "secret-error-detail" not in (tmp_path/"failure.json").read_text()


def test_074075_automatic_headlight_echo():
    data = sample()
    data["automatic"] = [dict(id="P18", label="right headlight", findings={"F26":"broken headlight"})]
    echo = dict(id="P18", label="right headlight", reason="Automatic", points=None)
    expected = decide(data, [row()])
    assert decide(data, [row(), echo]) == expected
    assert expected[0]["action"] == "replace"
    for bad in ([echo], [row(), echo, echo], [row(), dict(echo, id="P99")],
                [row(), dict(echo, label="hood")], [row(), dict(echo, points=row()["points"])],
                [row(), dict(echo, dislocated_part_id="P1")], [row(), row()]):
        with pytest.raises(ValueError):
            decide(data, bad)


def test_local_fallback_boundary():
    from assess import local_report
    data = sample()
    t = data["targets"][0]
    t.update(visible_pixels=100, affected_pixels=5, full_area_points=False,
             findings={"F1":"dent","F2":"scratch","F3":"paint damage"})
    def score():
        return local_report("test/",data,"network")["recommendations"][0]
    assert (score()["total"], score()["action"]) == (45, "repair")
    t["findings"]["F4"] = "dislocation"
    assert (score()["total"], score()["action"]) == (55, "replace")
    t.update(affected_pixels=20, full_area_points=True)
    assert score()["total"] == 100


def test_token_limit_fallback(tmp_path):
    def truncated(*args):
        return dict(status="incomplete", incomplete_details={"reason":"max_output_tokens"},
                    usage={"output_tokens":500})
    report = assess(tmp_path, "test/", sample(), [], "key", truncated)
    assert report["fallback"] == "token_limit"
    assert report["receipt"]["usage"]["output_tokens"] == 500


def test_missing_names_only(monkeypatch):
    import assess as engine
    image = Image.new("RGB",(100,100))
    damage = {"F1":dict(label="missing part",part=None,segment=[[10,10,20]])}
    monkeypatch.setattr(engine,"load_archive",lambda src:(src,image,{},damage))
    data,_ = prepare(image,{},damage)
    answer = dict(id="F1",label="grille",additional_missing=["fog lamp","grille"])
    report = {"recommendations":[dict(id="F1", findings={"F1":"missing part"})]}
    old,new = engine.missing_updates("test/",data,[answer],report)["F1"]
    assert new == dict(old,missing_parts=["grille","fog lamp"])
    assert report["recommendations"][0]["missing_parts"] == new["missing_parts"]
    for bad in [dict(answer,additional_missing=["fiction"]),dict(answer,label="unknown")]:
        with pytest.raises(ValueError):
            engine.missing_updates("test/",data,[bad],report)
    data,_ = prepare(image,{},{"F1":new})
    result = engine.local_report("test/",data,"network")["recommendations"][0]
    assert result["missing_parts"] == new["missing_parts"] and result["action"]=="replace"
    assert not engine.missing_updates("test/",data,[dict(answer,label="unknown",additional_missing=[])],report)
