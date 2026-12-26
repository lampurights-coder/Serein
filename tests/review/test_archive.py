import time
import json

import numpy as np

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from serein.api.access import OwnerAccess
from serein.api.routes import make_router
from serein.matching.snapshot import build
from serein.storage.archive import InspectionArchive, pixel_spans, span_mask
from serein.matching.evidence import pack
from serein.storage.repository import Repository
from .fixtures import SHAPE, rectangle
from .test_foundation import jpeg


class ObjectStore:
    bucket = "test-inspections"

    def __init__(self):
        self.blobs = {}
        self.fail_write = None
        self.unavailable = False

    def put(self, key, body, content_type):
        if self.fail_write and key.endswith(self.fail_write):
            raise OSError("simulated interrupted upload")
        self.blobs[key] = body

    def get(self, key):
        if self.unavailable:
            raise OSError("simulated MinIO outage")
        return self.blobs[key]


def test_archive_preserves_inspection_and_retries_partial_copy(tmp_path, monkeypatch):
    repository = Repository(tmp_path / "archive.sqlite", archive_enabled=True)
    repository.setup()
    objects = ObjectStore()
    archive = InspectionArchive(repository, objects)
    key = "a" * 32
    calls = []

    async def predict(data, name, settings):
        calls.append(name)
        part = ("SAM", "front bumper", .96, rectangle(5, 5, 70, 45))
        region = (dict(damage="dent", score=.92, box_xywh=[0, 0, *SHAPE[::-1]]), rectangle(20, 20, 8, 9))
        snapshot, upright = build(
            Image.new("RGB", SHAPE[::-1]), ({"parts_sam": [part]}, [part], {"swin": [region]}), data, 0
        )
        return {"name": name}, snapshot, upright

    app = FastAPI()
    app.include_router(make_router(repository, OwnerAccess(key, secure=False), predict, {}, archive=archive))
    c = TestClient(app)
    headers = {"Origin": "http://testserver"}
    login = c.post("/v3/session", json={"key": key}, headers=headers)
    headers["X-Serein-CSRF"] = login.json()["csrf"]
    uploaded = c.post("/v3/inspections", files={"file": ("sample.jpg", jpeg())}, headers=headers)
    assert uploaded.status_code == 200
    report = uploaded.json()
    base = f"/v3/inspections/{report['inspection_id']}"
    tiles_path = base + "/panels/P1/tiles"
    old_tiles = c.get(tiles_path).json()
    assert old_tiles[0]["name"] == "dent"
    assert c.get(base + "/archive").json()["status"] == "queued"
    assert TestClient(app).get(base + "/archive").status_code == 401

    objects.fail_write = "/image.png"
    assert archive.process_one()
    assert c.get(base + "/archive").json()["status"] == "retrying"
    assert c.get(base + "/archive/metadata").status_code == 404
    assert c.get(base + "/original").content == jpeg()

    objects.fail_write = None
    current_time = time.time()
    monkeypatch.setattr("serein.storage.repository.time.time", lambda: current_time + 5)
    assert archive.process_one()
    assert not archive.process_one()
    assert c.post(base + "/archive", headers=headers).json()["status"] == "complete"
    assert not archive.process_one()
    assert calls == ["sample.jpg"]
    manifest = c.get(base + "/archive/metadata").json()
    reference = manifest["reference_image"]
    prefix = reference.removesuffix("/image.png")
    assert {key.removeprefix(prefix + "/") for key in objects.blobs} == {
        "image.png", "parts/P1.json", "damage/F1.json",
    }
    assert objects.blobs[reference].startswith(b"\x89PNG")
    part = json.loads(objects.blobs[prefix + "/parts/P1.json"])
    damage = json.loads(objects.blobs[prefix + "/damage/F1.json"])
    assert set(part) == {"label", "segment"} and part["label"] == "front bumper"
    assert set(damage) == {"label", "part", "segment"}
    assert damage["label"] == "dent" and damage["part"] == "parts/P1.json"
    assert span_mask(damage["segment"], SHAPE[::-1]).sum() == 72
    tiles = c.get(tiles_path)
    assert tiles.headers["X-Serein-Storage"] == "minio"
    assert tiles.json() == old_tiles
    assert c.get(base + "/original").content == jpeg()
    assert c.get(base + "/findings/F1/image?layer=damage").headers["X-Serein-Storage"] == "minio"
    objects.unavailable = True
    assert c.get(tiles_path).headers["X-Serein-Storage"] == "sqlite"
    assert c.get(tiles_path).json() == old_tiles

def test_numeric_spans_keep_holes_and_separate_regions():
    mask = rectangle(4, 3, 14, 13) | rectangle(44, 30, 5, 7)
    mask &= ~rectangle(6, 4, 3, 4)
    spans = pixel_spans(pack(mask))
    assert spans[0] == [3, 4, 18]
    assert np.array_equal(span_mask(spans, SHAPE[::-1]), mask)


def test_local_api_merge_exposes_one_route_and_returns_archive_path(tmp_path):
    repository = Repository(tmp_path / "local.sqlite", archive_enabled=True)
    repository.setup()
    archive = InspectionArchive(repository, ObjectStore())
    key = "z" * 32

    async def predict(data, name, settings):
        image = Image.new("RGB", SHAPE[::-1])
        snapshot, upright = build(image, ({}, [], {}), data, 0)
        return {"name": name}, snapshot, upright

    app = FastAPI()
    app.include_router(make_router(
        repository, OwnerAccess(key, secure=False), predict, {}, archive=archive, local_only=True,
    ))
    paths = app.openapi()["paths"]
    assert set(paths) == {"/merge-car-damage-part"}
    assert "parameters" not in paths["/merge-car-damage-part"]["post"]
    client = TestClient(app)
    headers = {"Origin": "http://testserver"}
    login = client.post("/v3/session", json={"key": key}, headers=headers)
    headers["X-Serein-CSRF"] = login.json()["csrf"]
    files = {"file": ("vehicle.jpg", jpeg())}
    assert client.post("/merge-car-damage-part", files=files, headers={"Origin": "http://testserver"}).status_code == 403
    trusted = TestClient(app, client=("192.168.20.16", 30000))
    assert trusted.post("/merge-car-damage-part", files=files, headers={"Origin": "http://other.test"}).status_code == 403
    response = trusted.post("/merge-car-damage-part", files=files)
    assert response.status_code == 202
    report = response.json()
    assert report["archive_status"] == "queued"
    assert report["minio_path"].startswith("s3://test-inspections/")
    assert report["minio_path"].endswith("/" + report["inspection_id"] + "/")
    assert report["dashboard_url"].endswith(report["inspection_id"])
    assert client.get(report["archive_status_url"]).json()["status"] == "queued"
    assert client.get(report["archive_status_url"].removesuffix("/archive") + "/luna-preview").status_code == 404
    assert archive.process_one()
    assert client.get(report["archive_status_url"]).json()["status"] == "complete"
