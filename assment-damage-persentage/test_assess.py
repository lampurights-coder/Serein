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


def test_union_and_cutoff():
    data=sample()
    assert data["targets"][0]["coverage_pct"]==50
    assert decide(data,[row(count=0)])[0]["action"]=="repair"
    assert decide(data,[row(count=1)])[0]["action"]=="replace"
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
    with pytest.raises(TimeoutError):
        assess(tmp_path,"test/",sample(),[],"key",timeout)
    with pytest.raises(RuntimeError):
        assess(tmp_path,"test/",sample(),[],"key",timeout)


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
