from fastapi.testclient import TestClient
from PIL import Image

from serein.api.access import OwnerAccess
from serein.api.app import create_app
from serein.review.policy import Policy
from serein.storage.repository import Repository
from serein.matching.snapshot import build
from serein.review.workflow import Workflow
from .fixtures import two_doors, SHAPE
from .test_attempts import FakeProvider
from .test_foundation import jpeg


def test_local_only_and_settings_identity(tmp_path):
    repo=Repository(tmp_path/"isolated.sqlite")
    repo.setup()
    provider=FakeProvider()
    wf=Workflow(repo,Policy(owner="owner",enabled=True,approval_reference="fixture"),provider)
    wf.setup()
    calls=[]
    async def predictor(raw,name,settings):
        calls.append(settings)
        parts,mask=two_doors()
        im=Image.new("RGB",SHAPE[::-1])
        item=dict(damage="scratch",score=.97,box_xywh=[0,0,*im.size])
        snapshot,upright=build(im,({"parts_sam":parts},parts,{"damage_sam":[(item,mask)]}),raw,0)
        return {"fixture":"legacy report"},snapshot,upright
    client=TestClient(create_app(repo,OwnerAccess("k"*32,secure=False),predictor,workflow=wf))
    origin={"origin":"http://testserver"}
    login=client.post("/v3/session",json={"key":"k"*32},headers=origin)
    origin["X-Serein-CSRF"]=login.json()["csrf"]
    def upload(conf):
        return client.post("/v3/inspections",files={"file":("one.jpg",jpeg())},
                           data={"review_mode":"local","rotation":0,"parts_conf":conf},headers=origin)
    first=upload(.30)
    assert first.status_code==200 and first.json()["reason"]=="local_only"
    assert upload(.30).json()["inspection_id"]==first.json()["inspection_id"]
    assert upload(.35).json()["inspection_id"]!=first.json()["inspection_id"]
    assert not provider.calls and len(calls)==2
    client.cookies.clear()
    assert client.get(first.json()["baseline_url"]).status_code==401
    assert client.get(first.json()["original_url"]).status_code==401


def test_part_view_isolates_door_using_saved_masks(tmp_path):
    from io import BytesIO

    import numpy as np

    from .fixtures import rectangle

    repo = Repository(tmp_path / "door.sqlite")
    repo.setup()
    door = rectangle(10, 10, 26, 45)
    window = rectangle(13, 12, 17, 15)
    mirror = rectangle(30, 24, 8, 6)
    nearby_glass = rectangle(35, 12, 21, 15)
    opposite_glass = rectangle(15, 32, 6, 6)
    scratch = rectangle(16, 42, 10, 10)
    parts = [("sam", "right front door", .96, door)]
    raw_parts = parts + [
        ("sam", "front side window", .90, window),
        ("sam", "right side mirror", .85, mirror),
        ("sam", "front side window", .88, nearby_glass),
        ("sam", "left front side window", .89, opposite_glass),
    ]

    async def predictor(raw, name, settings):
        image = Image.new("RGB", SHAPE[::-1])
        item = dict(damage="scratch", score=.97, box_xywh=[0, 0, *image.size])
        snapshot, upright = build(
            image, ({"parts_sam": raw_parts}, parts, {"damage_sam": [(item, scratch)]}), raw, 0
        )
        return {}, snapshot, upright

    with TestClient(create_app(repo, OwnerAccess("k" * 32, secure=False), predictor)) as client:
        headers = {"Origin": "http://testserver"}
        login = client.post("/v3/session", json={"key": "k" * 32}, headers=headers)
        headers["X-Serein-CSRF"] = login.json()["csrf"]
        report = client.post("/v3/inspections", files={"file": ("door.jpg", jpeg())},
                             data={"review_mode": "local", "rotation": 0}, headers=headers).json()
        finding, = report["local"]["findings"]
        assert finding["assignment"]["name"] == "front_door"
        url = f"/v3/inspections/{report['inspection_id']}/findings/{finding['id']}/image"
        for layer, expected in (
            ("part", door & ~window & ~mirror),
            ("damage", scratch),
            ("intersection", scratch),
        ):
            response = client.get(url, params={"layer": layer})
            assert response.status_code == 200
            with Image.open(BytesIO(response.content)) as overlay:
                highlighted = np.asarray(overlay.convert("RGB")).any(axis=2)
            np.testing.assert_array_equal(highlighted, expected)
