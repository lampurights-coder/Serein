from fastapi.testclient import TestClient
from PIL import Image

from serein.api.access import OwnerAccess
from serein.api.app import create_app
from serein.storage.repository import Repository
from serein.matching.snapshot import build
from .fixtures import SHAPE,rectangle
from .test_foundation import jpeg


def test_unassigned_has_damage_layer_and_unavailable_overlap(tmp_path):
    repo = Repository(tmp_path/"isolated.sqlite")
    repo.setup()

    async def predictor(raw,name,settings):
        image = Image.new("RGB",SHAPE[::-1])
        row = dict(damage="scratch",score=.95,box_xywh=[0,0,*image.size])
        saved,upright = build(image,({},[],{"damage_sam":[(row,rectangle(60,20,4,2))]}),raw,0)
        return {"fixture":"baseline"},saved,upright

    client=TestClient(create_app(repo,OwnerAccess("x"*32,secure=False),predictor))
    origin={"origin":"http://testserver"}
    session=client.post("/v3/session",json={"key":"x"*32},headers=origin)
    origin["X-Serein-CSRF"]=session.json()["csrf"]
    result=client.post("/v3/inspections",files={"file":("a.jpg",jpeg())},headers=origin)
    assert result.status_code==200
    report=result.json()
    assert report["local"]["findings"][0]["assignment"]["share"] is None
    url="/v3/inspections/"+report["inspection_id"]+"/findings/F1/image"
    assert client.get(url,params={"layer":"damage"}).status_code==200
    assert client.get(url,params={"layer":"intersection"}).status_code==204
    assert client.get(url,params={"layer":"part"}).status_code==204
