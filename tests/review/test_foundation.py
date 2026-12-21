import io
import sys

from fastapi.testclient import TestClient
from PIL import Image

from serein.api.access import OwnerAccess
from serein.api.app import create_app
from serein.storage.repository import Repository
from serein.matching.snapshot import build
from .fixtures import SHAPE,two_doors


def jpeg():
    raw = io.BytesIO()
    Image.new("RGB",SHAPE[::-1],(42,82,99)).save(raw,format="JPEG")
    return raw.getvalue()


def test_offline_inference_and_owner_routes(tmp_path):
    repository = Repository(tmp_path / "inspection.sqlite")
    repository.setup()
    key = "k"*32
    access = OwnerAccess(key,secure=False)
    calls = []

    async def predict(data,name,settings):
        calls.append(name)
        parts,scratch = two_doors()
        image = Image.new("RGB",SHAPE[::-1],(42,82,99))
        damage = (dict(damage="scratch",score=.94,box_xywh=[0,0,*image.size]),scratch)
        reviewed,upright = build(image,({"parts_sam":parts},parts,{"damage_sam":[damage],"swin":[damage]}),data,0)
        return {"old_report":"unchanged"},reviewed,upright

    client = TestClient(create_app(repository,access,predict))
    origin = {"origin":"http://testserver"}
    assert client.post("/v3/inspections",files={"file":("fixture.jpg",jpeg())},headers=origin).status_code == 401
    login = client.post("/v3/session",json={"key":key},headers=origin)
    assert login.status_code == 200
    origin["X-Serein-CSRF"] = login.json()["csrf"]
    first = client.post("/v3/inspections",files={"file":("fixture.jpg",jpeg())},data={"review_mode":"local"},headers=origin)
    assert first.status_code == 200, first.text
    row = first.json()
    from .test_inspection_contract import validator_and_example
    validator_and_example()[0].validate(row)
    assert row["reason"] == "local_only"
    assert len(row["local"]["findings"]) == 2
    assert client.get(row["baseline_url"]).json() == {"old_report":"unchanged"}
    assert client.get(row["original_url"]).content == jpeg()
    assert client.get(f'/v3/inspections/{row["inspection_id"]}/findings/F1/image?layer=intersection').headers["content-type"] == "image/png"
    again = client.post("/v3/inspections",files={"file":("renamed.jpg",jpeg())},headers=origin)
    assert again.json()["reused"] and again.json()["inspection_id"] == row["inspection_id"]
    assert calls == ["fixture.jpg"]
    assert "torch" not in sys.modules
