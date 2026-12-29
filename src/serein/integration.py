"""Connect comparison routes to the existing resident GPU worker."""

from contextlib import asynccontextmanager
from hashlib import sha256
import asyncio
import os

from fastapi.responses import FileResponse
from serein.matching.policy import rules

from serein.api.access import OwnerAccess
from serein.review import attempts
from serein.review.legacy import LegacyLedger
from serein.review.policy import Policy
from serein.review.provider import Provider
from serein.storage.archive import InspectionArchive, MinioObjects
from serein.storage.repository import Repository
from serein.api.routes import make_router
from serein.matching.snapshot import build
from serein.matching.parts import part_family
from serein.review.workflow import Workflow


def register(app, root, engine, storage, luna, predict, assemble, telemetry, *, local_only=False):
    """Register once, without reading weights or opening the database at import."""
    original_lifespan = app.router.lifespan_context
    access = OwnerAccess.configured() if os.environ.get("SEREIN_REVIEW_V3") == "1" else None
    objects = MinioObjects.configured() if access else None
    repo = Repository(storage.DB, archive_enabled=objects is not None)
    archive = InspectionArchive(repo, objects) if objects is not None else None
    workflow = (
        Workflow(
            repo, Policy.configured(access.owner), Provider(luna), observe=telemetry.observe_comparison
        )
        if access and not local_only
        else None
    )

    @asynccontextmanager
    async def lifespan(instance):
        storage.setup()
        repo.setup()
        if archive:
            repo.requeue_legacy_archives()
        if not local_only:
            attempts.setup(repo)
            luna.ledger = LegacyLedger(repo)
        async with original_lifespan(instance):
            if workflow:
                await workflow.recover()
            stop_archive = asyncio.Event()
            archive_task = asyncio.create_task(archive.run(stop_archive)) if archive else None
            try:
                yield
            finally:
                if archive_task:
                    stop_archive.set()
                    archive.wakeup.set()
                    await archive_task
                if workflow and workflow.jobs:
                    await asyncio.gather(*list(workflow.jobs), return_exceptions=True)

    app.router.lifespan_context = lifespan
    if not access:
        return

    config_manifest = root / "models/manifest.json"
    manifest = (
        sha256(config_manifest.read_bytes()).hexdigest() if config_manifest.is_file() else "unavailable"
    )

    async def run_local(raw, name, settings):
        from serein.api.routes import error

        await asyncio.to_thread(storage.space)
        if engine.lock.locked():
            raise error(429, "gpu_busy", "Another inspection is using the GPU")
        async with engine.lock:
            result = await asyncio.get_running_loop().run_in_executor(
                engine.pool,
                predict,
                raw,
                "car-damage",
                settings["damage_conf"],
                settings["parts_conf"],
                settings["adaptive"],
                settings["rotation"],
                False,
                True,
            )
        image, capture = result.pop("_review_capture")
        family = engine.resident.fusion.part_family
        # Both jobs consume independent evidence after the GPU lock is released.
        (snapshot, upright), (baseline, _, _) = await asyncio.gather(
            asyncio.to_thread(build, image, capture, raw, result["rotation"], family, settings["damage_conf"]),
            asyncio.to_thread(assemble, result, "car-damage", name, settings["damage_conf"], settings["parts_conf"]),
        )
        labels = set(engine.resident.sam.prompts) | set(engine.resident.yolo.names)
        snapshot["taxonomy"] = sorted({part_family(label, family)[0] for label in labels})
        telemetry.observe(baseline | {"mode": "comparison-local"})
        return baseline, snapshot, upright

    app.include_router(
        make_router(
            repo,
            access,
            run_local,
            {
                "manifest": manifest, "geometry": f"connected-v{rules.version}",
                "sam_parts": "nms-0.50", "scratch_seams": 1, "part_adjacency": 4, "provisional_owners": 1,
            },
            workflow,
            lan_guests=True,
            archive=archive,
            local_only=local_only,
            concurrent_inspections=getattr(engine, "concurrent_inspections", False) is True,
        )
    )
    app.add_api_route(
        "/serein/compare", lambda: FileResponse(root / "web/comparison.html"), include_in_schema=False
    )
    app.add_api_route(
        "/serein/comparison.js",
        lambda: FileResponse(root / "web/comparison.js", media_type="text/javascript"),
        include_in_schema=False,
    )
    if not local_only:
        app.add_api_route(
            "/serein/luna-photo.js",
            lambda: FileResponse(root / "web/luna-photo.js", media_type="text/javascript"),
            include_in_schema=False,
        )
