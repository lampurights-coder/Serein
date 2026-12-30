"""Integration checks for an isolated 3090 instance. Requires a new, temporary bucket."""

import asyncio
import io
import json
import os
from pathlib import Path
import time
import secrets
import subprocess
import httpx
from PIL import Image
from serein.storage.archive import MinioObjects

host = "http://127.0.0.1:18765"
images = sorted(Path("photos").glob("*.jpg"))


def upload(path):
    return {"file": (path.name, path.read_bytes(), "image/jpeg")}


async def test_parallel(session):
    """Four first attempts must succeed, even while the worker is occupied."""
    assert len(images) >= 8, "Use the 12-photo validation directory"
    archives = set()
    async with httpx.AsyncClient(
        base_url=host, trust_env=False, timeout=40,
        headers={"Origin": host, "X-Serein-CSRF": session.headers["X-Serein-CSRF"]},
        cookies=session.cookies,
    ) as client:
        for path, photos in [
            ("/car-part", images[:4]),
            ("/car-damage", images[:4]),
            ("/merge-car-damage-part", images[:4]),
            ("/v3/inspections", images[4:8]),
        ]:
            jobs = [asyncio.create_task(client.post(path, files=upload(p))) for p in photos]
            await asyncio.sleep(0.1)
            health = await client.get("/health")
            assert health.json()["ready"] and "x-serein-queue-ms" not in health.headers
            results = await asyncio.gather(*jobs)
            ids = set()
            waits = []
            for photo, result in zip(photos, results, strict=True):
                assert result.status_code == 200 or (
                    path == "/merge-car-damage-part" and result.status_code == 202
                ), (path, photo.name, result.status_code)
                waits.append(int(result.headers["x-serein-queue-ms"]))
                report = result.json()
                if path in ("/car-part", "/car-damage"):
                    ids.add(report["id"])
                else:
                    inspection = report["inspection_id"]
                    ids.add(inspection)
                    archives.add(inspection)
                    saved = await client.get(f"/v3/inspections/{inspection}/baseline")
                    assert saved.status_code == 200
                    report = saved.json()
                assert report["name"] == photo.name
            assert len(ids) == 4 and max(waits) > 0
            print(path, "4 unique results, queue waits (ms)", waits)

        # A refusal must reach a client that is still sending multipart data.
        burst = await asyncio.gather(*(
            client.post("/car-part", files=upload(images[i % len(images)]))
            for i in range(9)
        ))
        assert sum(r.status_code == 200 for r in burst) >= 8
        for result in burst:
            if result.status_code != 200:
                assert result.status_code == 429 and result.headers["Retry-After"] == "1"
        assert (await client.post("/car-part", files=upload(images[0]))).status_code == 200

    return archives


def check_archives(client, inspections, bucket):
    # One background writer publishes many JSON objects per image on the HDD.
    # Check every accepted job independently of the HTTP inference deadline.
    start = time.monotonic()
    pending = set(inspections)
    while pending:
        for iid in tuple(pending):
            r = client.get(f"/v3/inspections/{iid}/archive")
            assert r.status_code == 200, (iid, r.status_code)
            row = r.json()
            assert row["bucket"] == bucket and row["status"] in ("queued", "complete"), row
            if row["status"] == "complete":
                assert row["image_key"].endswith(f"/{iid}/image.png")
                pending.remove(iid)
        elapsed = time.monotonic() - start
        assert elapsed < 120, ("MinIO jobs still pending", pending)
        if pending:
            time.sleep(1)
    print(f"All {len(inspections)} archives complete after {elapsed:.1f} s polling")


def verify(client, bucket):
    assert client.get("/config").json()["minio"]["bucket"] == bucket
    assert client.get("/health").json()["ready"]
    for uri in [
        "/serein/compare",
        "/serein/comparison.js",
        "/docs",
        "/metrics",
        "/openapi.json",
        "/monitoring",
    ]:
        r = client.get(uri)
        assert r.status_code == 200, (uri, r.status_code)
        if uri == "/metrics":
            assert "serein_triton_grpc_success_total" in r.text
    print("dashboard, docs, config, metrics, health and monitoring OK")
    assert client.post("/test-image", files=upload(images[0])).status_code == 200
    assert (
        client.post(
            "/car-part", files={"file": ("x.jpg", b"broken", "image/jpeg")}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/car-damage", files=upload(images[0]), data={"damage_conf": 2}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/car-damage",
            files=upload(images[0]),
            headers={"Origin": "http://example.invalid"},
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/test-image",
            files={"file": ("x.jpg", b"0" * (17 * 1024**2), "image/jpeg")},
        ).status_code
        == 413
    )
    for route in ["car-damage", "car-part"]:
        r = client.post("/" + route, files=upload(images[0]), data={"output": "image"})
        assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg"
        Image.open(io.BytesIO(r.content)).verify()
    print("invalid JPEG, settings, origin and size rejected; both overlay JPEGs OK")
    archives = asyncio.run(test_parallel(client))
    assert len(archives) == 8
    photo = Path("photos/040493.jpg")
    r = client.post("/merge-car-damage-part", files=upload(photo))
    assert r.status_code in (200, 202), r.status_code
    receipt = r.json()
    assert receipt["minio_path"].startswith("s3://" + bucket + "/")
    assert receipt["inspection_id"] in archives
    check_archives(client, archives, bucket)
    assert client.get(receipt["archive_status_url"]).json()["status"] == "complete"
    base = "/v3/inspections/" + receipt["inspection_id"]
    assert client.get(receipt["dashboard_url"]).status_code == 200
    assert client.get(base).status_code == 200
    assert client.get(base + "/archive/metadata").status_code == 200
    assert client.get(base + "/original").status_code == 200
    objects = MinioObjects.configured()
    prefix = receipt["minio_path"].split(bucket + "/", 1)[1]
    names = [
        o.object_name
        for o in objects.client.list_objects(bucket, prefix=prefix, recursive=True)
    ]
    assert prefix + "image.png" in names
    parts = [key for key in names if "/parts/" in key]
    marks = [key for key in names if "/damage/" in key]
    assert parts and marks and len(names) == 1 + len(parts) + len(marks)
    for key in marks:
        obj = json.loads(MinioObjects(objects.client, bucket).get(key))
        assert obj["label"] and (not obj["part"] or prefix + obj["part"] in parts)
    print("Saved + reopened", len(parts), "parts", len(marks), "damage links, 1 image")
    dupe = client.post("/merge-car-damage-part", files=upload(photo)).json()
    assert dupe["inspection_id"] == receipt["inspection_id"]
    print("repeated archive reused same ID")


def dashboard():
    """Use a real browser only on the temporary instance and its private bucket."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True)
        page = browser.new_page()
        page.set_default_timeout(12000)
        page.route(
            "**/*",
            lambda r: (
                r.continue_() if r.request.url.startswith(host + "/") else r.abort()
            ),
        )
        errors = []
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        assert page.request.post(
            host + "/v3/session",
            data={"key": os.environ["SEREIN_REVIEW_OWNER_KEY"]},
            headers={"Origin": host},
        ).ok
        page.goto(host + "/serein/compare")
        page.locator("input[type=file]").set_input_files("photos/004197.jpg")
        page.locator("#inspectLocal").click()
        page.get_by_text("Local findings ready").wait_for()
        choice = page.locator('button[data-assigned="true"]').first
        choice.click()
        for layer in ["damage", "part", "intersection"]:
            with page.expect_response(
                lambda r: ("/image?" in r.url or "/image/" in r.url) and r.status == 200
            ):
                page.locator('[data-layer="' + layer + '"]').click()
            page.wait_for_function(
                "() => { const i=document.getElementById('photo'); return i.complete && i.naturalWidth > 0 && !i.hasAttribute('aria-busy'); }"
            )
        page.reload()
        page.get_by_text("Local findings ready").wait_for()
        assert choice.is_visible() and not errors, errors
        print("Chromium upload, finding selection, damage, part, overlap and reopen OK")
        browser.close()


def main():
    data = MinioObjects.configured()
    assert data and data.client.bucket_exists(data.bucket)
    bucket = "serein-test-" + secrets.token_hex(12)
    data.client.make_bucket(bucket)
    manifest = Path(__file__).resolve().parents[2] / "docker-compose.yml"
    dc = ["docker", "compose", "-f", str(manifest)]

    def compose(*args):
        subprocess.run(dc + list(args), check=True, stdin=subprocess.DEVNULL)

    try:
        compose("stop", "api")
        name = "serein-test-" + secrets.token_hex(8)
        testdir = Path("replay-" + name).resolve()
        testdir.mkdir(mode=0o700)
        env = dict(os.environ, SEREIN_STATE=str(testdir))
        subprocess.run(
            dc
            + [
                "run",
                "--name",
                name,
                "--no-deps",
                "--rm",
                "-d",
                "-e",
                "SEREIN_MINIO_BUCKET=" + bucket,
                "-e",
                "SEREIN_REVIEW_OWNER_KEY",
                "api",
            ],
            env=env,
            check=True,
            stdin=subprocess.DEVNULL,
        )
        try:
            with httpx.Client(
                base_url=host, timeout=18, trust_env=False, headers={"Origin": host}
            ) as client:
                for _ in range(60):
                    try:
                        r = client.get("/health")
                        if r.status_code == 200:
                            break
                    except httpx.RequestError:
                        pass
                    time.sleep(0.5)
                session = client.post(
                    "/v3/session", json={"key": os.environ["SEREIN_REVIEW_OWNER_KEY"]}
                )
                assert session.status_code == 200
                client.headers["X-Serein-CSRF"] = session.json()["csrf"]
                verify(client, bucket)
                if os.environ.get("SEREIN_BROWSER_CHECK") == "1":
                    dashboard()
        finally:
            subprocess.run(["docker", "stop", name], check=True)
    finally:
        compose("up", "-d", "--no-build", "--pull", "never", "api")
        assert bucket.startswith("serein-test-") and bucket != data.bucket
        for o in data.client.list_objects(bucket, recursive=True):
            data.client.remove_object(bucket, o.object_name)
        data.client.remove_bucket(bucket)
        print("removed only the disposable test bucket")


if __name__ == "__main__":
    main()
