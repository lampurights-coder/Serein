import asyncio

import httpx
from fastapi import FastAPI

from serein.api import routes
from serein.api.access import OwnerAccess
from serein.storage.archive import InspectionArchive
from serein.storage.repository import Repository
from .test_archive import ObjectStore
from .test_foundation import jpeg


def test_upload_and_merge_share_record_without_blocking_loop(tmp_path, monkeypatch):
    repo = Repository(tmp_path / "async.sqlite", archive_enabled=True)
    repo.setup()
    archive = InspectionArchive(repo, ObjectStore())
    calls, blocking, reads = [], [], []
    monkeypatch.setattr(routes, "is_trusted", lambda request: True)

    def watch(target, name):
        original = getattr(target, name)

        def checked(*args, **kwargs):
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                pass
            else:
                blocking.append(name)
            if name == "read_report":
                reads.append(name)
            return original(*args, **kwargs)

        monkeypatch.setattr(target, name, checked)

    for method in ("matching", "save", "archive_status"):
        watch(repo, method)

    async def predict(data, name, settings):
        calls.append(name)
        return {}, {"local": {"findings": [], "joints": []}}, data

    app = FastAPI()
    access = OwnerAccess("a" * 32, secure=False)
    app.include_router(routes.make_router(repo, access, predict, {}, archive=archive, local_only=True))
    monkeypatch.setattr(routes, "read_report", lambda raw: ({"local": {"findings": [], "joints": []}}, set()))
    watch(routes, "read_report")

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            headers = {"Origin": "http://testserver"}
            login = await client.post("/v3/session", json={"key": "a" * 32}, headers=headers)
            headers["X-Serein-CSRF"] = login.json()["csrf"]
            files = {"file": ("sample.jpg", jpeg())}
            upload = await client.post("/v3/inspections", files=files, headers=headers)
            assert upload.status_code == 200
            assert not blocking
            assert len(reads) == 1
            assert archive.wakeup.is_set()
            monkeypatch.setattr(repo, "archive_status", lambda iid: {"manifest_key": "image.png"})
            merged = await client.post("/merge-car-damage-part", files=files)
            assert merged.status_code == 200
            assert merged.json()["inspection_id"] == upload.json()["inspection_id"]
            assert len(reads) == 1
            assert calls == ["sample.jpg"]

    asyncio.run(run())
