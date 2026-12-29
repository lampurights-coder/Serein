"""The provider can refine a displayed identity without rewriting the detector's masks."""
from copy import deepcopy
import json
from pathlib import Path

from PIL import Image
import pytest
import assess as a


def sample(automatic_only=False, cutoff=20):
    source = "test/"
    photo = Image.new("RGB", (150, 100), "white")
    parts = {"parts/P18.json":dict(label="headlight",segment=[[y,100,150] for y in range(45)])}
    damage = {"F26":dict(label="broken headlight", part="parts/P18.json", segment=[[3,119,138]])}
    if not automatic_only:
        parts["parts/P12.json"] = dict(label="front door",segment=[[y,0,100] for y in range(100)])
        damage["F1"] = dict(label="dent",part="parts/P12.json",segment=[[y,0,40] for y in range(100)])
    data, overlay = a.prepare(photo, parts, damage, full_area_percent=cutoff)
    data["context"] = dict(view_hint="front-right",damage_confidence={"F26":"high"})
    return source, photo, overlay, data, parts, damage


def reviewed(visible="quarter"):
    return dict(view="left", elevation="above", parts=[
        dict(id="P12",name="rear door",side="left",visible=visible,evidence="Seam beside rear wheel."),
        dict(id="P18",name="unchanged",side="right",visible="full",evidence="Lamp next to grille.")])


def row():
    return dict(id="P12", label="front door", reason="A small localized dent.",
                points=dict(area=23,dislocation=0,count=10))


def evaluate(data, review):
    camera, checks = a.parse_review(data, {"photo_review":review})
    rows = a.decide(data, [row()], checks=checks)
    return a.finish_review(dict(recommendations=rows), data, camera)


@pytest.mark.parametrize("visible,estimate,area", [
    ("quarter", 10, 23), ("half", 20, 60), ("full", 40, 60), ("unknown", None, 23)])
def test_partial_door_retains_visual_judgment(visible,estimate,area):
    _,_,_,data,_,_ = sample()
    before = deepcopy(data)
    report = evaluate(data, reviewed(visible))
    assert data == before
    lamp, door = report["recommendations"]
    assert (door["id"],door["label"],door["detected_label"]) == ("P12","left rear door","front door")
    assert (door["coverage_pct"],door.get("estimated_coverage_pct")) == (40,estimate)
    assert door["points"] == dict(area=area,dislocation=0,count=10)
    assert door["total"] == area+10
    assert door["action"] == ("repair" if area==23 else "replace")
    assert report["photo_review"] == dict(view_hint="front-right",view="left",elevation="above")
    assert lamp["label"]=="right headlight" and lamp["damage_confidence"]=={"F26":"high"}
    assert lamp["action"]=="replace" and lamp["total"] is None
    assert lamp["findings"] == {"F26":"broken headlight"}


def test_exact_pixels_not_rounded_coverage():
    _,_,_,data,_,_ = sample(cutoff=10)
    t = data["targets"][0]
    t.update(visible_pixels=100000, affected_pixels=39999)
    door = evaluate(data,reviewed())["recommendations"][1]
    assert door["estimated_coverage_pct"]==10 and door["points"]["area"]==23
    t.update(affected_pixels=40000)
    assert evaluate(data,reviewed())["recommendations"][1]["points"]["area"]==60


@pytest.mark.parametrize("field,value", [("id","P999"), ("id","P18"), ("name","car audio"),
                                           ("visible","2%"), ("side","driver")])
def test_reject_unknown_ids_duplicates_and_invented_labels(field,value):
    _,_,_,data,_,_ = sample()
    reply=reviewed()
    reply["parts"][0][field]=value
    with pytest.raises(ValueError):
        evaluate(data,reply)


def test_no_unsubstantiated_or_cross_policy_rename():
    _,_,_,data,_,_ = sample()
    review=reviewed()
    review["parts"][0]["name"]="headlight"
    review["parts"][1]["name"]="front door"
    lamp,door=evaluate(data,review)["recommendations"]
    assert (lamp["label"],lamp["action"],door["label"])==("headlight","replace","front door")
    assert lamp["identity_warning"] and door["identity_warning"]
    review["parts"][0].update(name="hood",side="left")
    assert evaluate(data,review)["recommendations"][1]["label"]=="hood"
    review["parts"][0].update(name="rear door",evidence="")
    assert evaluate(data,review)["recommendations"][1]["label"]=="front door"


def test_single_call_persists_review_and_preserves_masks(tmp_path):
    source,photo,overlay,data,_,_ = sample()
    calls=[]
    def send(body,*args):
        calls.append(body)
        assert len(body["input"][0]["content"])==3
        evidence=json.loads(body["input"][0]["content"][0]["text"])
        assert evidence["context"]["view_hint"]=="front-right"
        assert set(evidence["panel_boxes"])=={"P12","P18"}
        assert "photo_review" in body["text"]["format"]["schema"]["required"]
        payload=dict(rows=[row()],photo_review=reviewed())
        return dict(status="completed",output=[dict(type="message",content=[
            dict(type="output_text",text=json.dumps(payload))])])
    args=tmp_path,source,data,(photo,overlay),"fixture",send
    report=a.assess(*args)
    assert report==a.assess(*args) and len(calls)==1
    assert report["recommendations"][1]["label"]=="left rear door"
    assert report["recommendations"][1]["total"]==33
    local=a.local_report(source,data,"network")
    assert "photo_review" not in local
    assert local["recommendations"][1]["label"]=="front door"
    assert local["recommendations"][1]["points"]["area"]==60


@pytest.mark.parametrize("automatic_only", [False,True])
def test_parallel_visibility_uses_scoring_reply_and_no_extra_call(monkeypatch,automatic_only):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"assessment-async"))
    import bridge
    source,photo,_,_,parts,damage=sample(automatic_only)
    monkeypatch.setattr(a, "load_archive", lambda path:(source,photo,parts,damage))
    prepared=bridge.prepare(dict(inspection="example",test=True,view="front-left"))
    assert prepared["data"]["context"]["view_hint"]=="front-left"
    assert len(prepared["bodies"])==(1 if automatic_only else 2)
    answers=[b["fixture"] for b in prepared["bodies"]]
    identity=bridge.unpack(answers[0])
    identity["photo_review"]=reviewed("full")
    if automatic_only:
        identity["photo_review"]["parts"].pop(0)
    else:
        score=bridge.unpack(answers[1])
        score["P12"].update(visible="quarter",points=row()["points"])
        answers[1]["output"][0]["content"][0]["text"]=json.dumps(score)
    answers[0]["output"][0]["content"][0]["text"]=json.dumps(identity)
    report=bridge.finish(dict(prepared,answers=answers,live=False))
    assert report["recommendations"][0]["label"]=="right headlight"
    if not automatic_only:
        door=report["recommendations"][1]
        assert door["label"]=="left rear door" and door["total"]==33
