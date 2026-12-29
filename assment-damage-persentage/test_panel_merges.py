import copy
import json

import pytest
from PIL import Image
import assess as e


def example():
    parts = {"parts/P6.json": dict(label="rear quarter panel", segment=[[1,0,96]]),
             "parts/P9.json": dict(label="trunk lid", segment=[[1,0,100]])}
    damage = {"F6": dict(label="dislocation", part="parts/P6.json", segment=[[1,1,6]]),
              "F7": dict(label="dislocation", part="parts/P9.json", segment=[[1,1,6]]),
              "F9": dict(label="dent", part="parts/P9.json", segment=[[1,10,30]])}
    return "test/", Image.new("RGB",(120,80)), parts, damage


MERGE = dict(keep="P6", drop="P9", reason="Side panel above rear wheel")


def test_pre_score_regroup_and_reopen(monkeypatch):
    src, image, parts, damage = example()
    data, overlay = e.prepare(image, parts, damage)
    assert data["conflicts"][0]["if_kept"]["P6"]["affected_pixels"] == 25
    for route in e.PROVIDERS:
        schema = e.request_body(data, (image, overlay), route=route)["text"]["format"]["schema"]
        assert "merges" in schema["required"]
    monkeypatch.setattr(e, "load_archive", lambda _:example())
    after, updates = e.revised_targets(src, data, [], [MERGE])
    target, = after["targets"]
    assert target["id"] == "P6" and target["damage_count"] == 2
    assert target["full_area_points"] and target["visible_pixels"] == 96
    assert updates["F7"][1]["part"] == "parts/P6.json"
    assert updates["F7"][1]["duplicate_of"] == "F6"
    assert updates["F9"][1]["segment"] == damage["F9"]["segment"]
    for key, (old, new) in updates.items():
        if key.startswith("P"):
            parts[f"parts/{key}.json"] = new
        else:
            damage[key] = new
    reopened, _ = e.prepare(image, parts, damage)
    assert after == reopened and "conflicts" not in after
    assert "P9" not in after["visible_parts"]


@pytest.mark.parametrize("name,other,span", [
    ("headlight","front fender",100), ("rear door","front door",40),
    ("left rear door","right rear door",96), ("rear wheel","rear quarter panel",96),
    ("rear windshield","trunk lid",96), ("rear door","rear door",89)])
def test_protected_neighbors(name,other,span):
    _, image, parts, damage = example()
    parts["parts/P6.json"].update(label=name,segment=[[1,0,span]])
    parts["parts/P9.json"]["label"]=other
    assert "conflicts" not in e.prepare(image,parts,damage)[0]


def test_reject_invalid_or_stale_and_no_writes(monkeypatch,tmp_path):
    src, image, parts, damage = example()
    data, overlay = e.prepare(image, parts, damage)
    monkeypatch.setattr(e,"load_archive",lambda _:example())
    for bad in [[MERGE,MERGE],[dict(MERGE, keep="P0")],[dict(MERGE,reason="")],
                [dict(MERGE, drop="P6")]]:
        with pytest.raises(ValueError):
            e.revised_targets(src,data,[],bad)
    stale = copy.deepcopy(data)
    stale["visible_parts"]["P6"]="hood"
    with pytest.raises(ValueError):
        e.revised_targets(src,stale,[],[MERGE])
    def invalid(*args):
        return dict(status="completed",output=[dict(type="message",content=[
            dict(type="output_text", text=json.dumps(dict(merges=[MERGE],rows=[])))])])
    with pytest.raises(ValueError):
        e.assess(tmp_path,src,data,(image,overlay),"test",invalid)
    assert not (tmp_path/"pending-links.json").exists()
    assert not (tmp_path/"result.json").exists()

def test_single_call_and_resumable_merge(monkeypatch,tmp_path):
    import io
    source,image,parts,damage=example()
    data,overlay=e.prepare(image,parts,damage)
    monkeypatch.setattr(e,'load_archive',lambda _:example())
    objects={**parts,**{"damage/"+k+".json":v for k,v in damage.items()}}
    calls=[]
    class Store:
        def get_object(self,bucket,key):
            resp=io.BytesIO(json.dumps(objects[key]).encode())
            resp.headers={"ETag":"etag"}
            resp.release_conn=lambda:None
            return resp
        def stat_object(self,bucket,key):
            assert key in parts
        def _execute(self,method,bucket,key,body,headers):
            assert headers["If-Match"]=="etag"
            objects[key]=json.loads(body)
            if key=="damage/F7.json":
                raise IOError("interrupted")
    monkeypatch.setattr(e,'archive_client',lambda _:(Store(),"test",""))
    def send(*args):
        calls.append(1)
        answer=dict(merges=[MERGE],rows=[dict(id="P6",label="rear quarter panel",reason="large",
                                             points=dict(area=60,count=20,dislocation=0))])
        return dict(status="completed",output=[dict(type="message",content=[
            dict(type="output_text",text=json.dumps(answer))])])
    with pytest.raises(IOError):
        e.assess(tmp_path,source,data,(image,overlay),"fake",send)
    assert not (tmp_path/"result.json").exists()
    result=e.assess(tmp_path,source,data,(image,overlay),None,send)
    assert len(calls)==1 and result["recommendations"][0]["total"]==80
    assert objects["parts/P9.json"]["merged_into"]=="parts/P6.json"
    assert objects["damage/F9.json"]["part"]=="parts/P6.json"


def test_no_merge_keeps_both_and_reverse_choice_is_valid(monkeypatch):
    src, image, parts, damage = example()
    data, overlay = e.prepare(image, parts, damage)
    monkeypatch.setattr(e,'load_archive',lambda _:example())
    same, edits = e.revised_targets(src,data,[],[])
    assert same == data and not edits
    after, edits = e.revised_targets(src,data,[],[dict(MERGE,keep="P9",drop="P6")])
    assert [row["id"] for row in after["targets"]] == ["P9"]
    assert edits["F6"][1]["duplicate_of"]=="F7"

