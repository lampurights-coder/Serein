import json
import pytest
from PIL import Image
import assess as engine


def archive():
    parts = {"parts/P1.json": dict(label="front door",segment=[[0,0,12]]),
             "parts/P2.json": dict(label="rear door",segment=[[0,9,20]])}
    marks = {"F1":dict(label="dent",part="parts/P1.json",segment=[[0,8,13]],provisional=["P1","P2"])}
    return "test/",Image.new("RGB",(20,20)),parts,marks


def test_correction_validates_new_owner_and_recalculates_area(tmp_path,monkeypatch):
    source,image,parts,damage=archive()
    data,overlay=engine.prepare(image,parts,damage)
    assert data["provisional"]["F1"]["current"]=="P1"
    monkeypatch.setattr(engine,"load_archive",lambda _:archive())
    move=dict(finding_id="F1",part_id="P2",reason="panel edge")
    result,updates=engine.revised_targets(source,data,[move])
    target,=result["targets"]
    assert target["id"]=="P2" and target["affected_pixels"]==4
    assert updates["F1"][1]["segment"]==damage["F1"]["segment"]
    for invalid in ([move,move],[dict(move,part_id="P9")],[dict(move,finding_id="F3")]):
        with pytest.raises(ValueError):
            engine.revised_targets(source,data,invalid)
    bad=dict(rows=[],moves=[move])
    def send(*args):
        return dict(status="completed",output=[dict(type="message",content=[
            dict(type="output_text",text=json.dumps(bad))])])
    with pytest.raises(ValueError):
        engine.assess(tmp_path,source,data,(image,overlay),"test",send)
    assert not (tmp_path/"pending-links.json").exists()
    assert not (tmp_path/"result.json").exists()


def test_resume_does_not_call_provider_again(monkeypatch, tmp_path):
    import io
    source,image,parts,damage=archive()
    data,overlay=engine.prepare(image,parts,damage)
    monkeypatch.setattr(engine,"load_archive",lambda _:archive())
    calls=[]
    class Store:
        content=json.dumps(damage["F1"]).encode()
        def get_object(self,*args):
            response=io.BytesIO(self.content)
            response.headers={"ETag":"old"}
            response.release_conn=lambda:None
            return response
        def stat_object(self,bucket,key):
            assert key == "parts/P2.json"
        def _execute(self,method,bucket,key,body,headers):
            assert headers["If-Match"]=="old"
            self.content=body
            raise OSError("response lost after write")
    store=Store()
    monkeypatch.setattr(engine,"archive_client",lambda _: (store,"test",""))
    def send(*args):
        calls.append(1)
        response=dict(moves=[dict(finding_id="F1",part_id="P2",reason="edge")],
                      rows=[dict(id="P2",label="rear door",reason="dent",
                                 points=dict(area=30,count=10,dislocation=0))])
        return dict(status="completed",output=[dict(type="message",content=[
            dict(type="output_text",text=json.dumps(response))])])
    with pytest.raises(OSError):
        engine.assess(tmp_path,source,data,(image,overlay),"test",send)
    report=engine.assess(tmp_path,source,data,(image,overlay),None,send)
    assert calls==[1] and report["recommendations"][0]["id"]=="P2"
    assert not (tmp_path/"pending-links.json").exists()

