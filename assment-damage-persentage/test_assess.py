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


@pytest.mark.parametrize("pixels,score",[(2499,7),(2500,60),(2501,60)])
def test_eighth_before_rounding(pixels,score):
    parts={"parts/P1.json":dict(label="rear bumper",segment=[[0,0,20000]])}
    marks={"F1":dict(label="dent",part="parts/P1.json",segment=[[0,0,pixels]])}
    data,_=prepare(Image.new("RGB",(20000,1)),parts,marks)
    assert decide(data,[row(area=7)])[0]["points"]["area"]==score


def test_previous_assessment_rescored_without_dispatch(tmp_path):
    saved=dict(recommendations=[dict(row(area=12),total=32,action="repair")])
    path=tmp_path/"result.json"
    path.write_text(json.dumps(saved))
    item=assess(tmp_path,"test/",sample(),[],None,None)["recommendations"][0]
    assert item["total"]==80 and item["action"]=="replace"
    assert json.loads(path.read_text())==saved
