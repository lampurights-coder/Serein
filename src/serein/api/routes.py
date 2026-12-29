"""Owner-scoped routes. All model and transport dependencies are injected."""

import asyncio
import io
import json
from pathlib import PurePosixPath
from typing import Literal
from uuid import uuid4
from weakref import WeakValueDictionary

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from serein.api.access import COOKIE
from serein.api.guard import is_lan, is_trusted
from serein.rendering.layers import visible_panel, render
from serein.rendering.groups import combined, display_groups, is_seam_link, summary
from serein.models import Snapshot, canonical, digest
from serein.storage.repository import now
from serein.storage.archive import object_prefix
from fastapi.responses import JSONResponse
from serein.matching.snapshot import incompatible_dent, paint_damage_on_unpainted_part, read_report, retain_findings

MAX = 16 * 1024**2


class SignIn(BaseModel):
    key: str = Field(min_length=1, max_length=512)


class ApproveReview(BaseModel):
    preview_id: str = Field(pattern=r"^[0-9a-f]{64}$")


def inspect_photo(content, *, decode=False):
    try:
        with Image.open(io.BytesIO(content), formats=("JPEG", "PNG", "WEBP")) as image:
            w, h = image.size
            if min(w, h) < 16 or max(w, h) > 12000 or w * h > 24_000_000 or max(w, h) > 8 * min(w, h):
                raise ValueError("Unsupported image dimensions")
            media = Image.MIME[image.format]
            if decode:
                image.load()
            else:
                image.verify()
            return {"width": w, "height": h, "media_type": media}
    except (
        UnidentifiedImageError,
        Image.DecompressionBombError,
        OSError,
        ValueError,
        SyntaxError,
    ) as exc:
        raise HTTPException(
            422, detail={"code": "invalid_photo", "message": "Use a JPEG, PNG or WebP photo up to 24 MP"}
        ) from exc


def error(status, code, message):
    return HTTPException(status, detail={"code": code, "message": message})


class ComparisonRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def with_safe_errors(request):
            try:
                return await handle(request)
            except RequestValidationError as exc:
                raise error(
                    422, "invalid_fields", "Check the required photo and inspection settings"
                ) from exc
            except HTTPException as exc:
                if isinstance(exc.detail, str):
                    code = {
                        413: "photo_size",
                        422: "invalid_photo",
                        429: "local_busy",
                        507: "low_storage",
                    }.get(exc.status_code, "inspection_failed")
                    raise error(exc.status_code, code, exc.detail) from exc
                raise

        return with_safe_errors


def make_router(
    repository, access, predictor, versions, workflow=None, *,
    lan_guests=False, archive=None, local_only=False, concurrent_inspections=False,
):
    router = APIRouter(prefix="/v3", tags=["Comparison"], route_class=ComparisonRoute)
    local_slot = asyncio.Lock()
    # Hold a strong reference only while an upload is running or waiting.
    # A duplicate must see the first save before consulting the cache again.
    in_flight = WeakValueDictionary()
    if local_only:
        versions = {**versions, "vacancy_remainder": 1}

    def is_guest(request):
        return lan_guests and is_lan(request) and not is_trusted(request)

    def inspection_owner(request: Request):
        if is_guest(request):
            return access.guest_for(request)
        return access.owner_for(request)

    @router.post("/session")
    def session(body: SignIn, request: Request, response: Response):
        access.same_origin(request)
        token = access.issue(body.key)
        response.set_cookie(
            COOKIE,
            token,
            max_age=access.duration,
            httponly=True,
            secure=access.secure,
            samesite="strict",
        )
        return {"status": "ready", "csrf": access.request_token(token)}

    @router.get("/session")
    def current_session(request: Request, response: Response):
        response.headers["Cache-Control"] = "no-store"
        if is_guest(request):
            return access.guest_session(request, response)
        access.owner_for(request)
        return {"status": "ready", "csrf": access.request_token(request.cookies[COOKIE])}

    def display_report(record):
        snapshot, changed = read_report(record.snapshot_json)
        if archive:
            archive.apply_reviewed_parts(record, snapshot)
        return snapshot, changed

    def document(record, *, attempt_id=None, reason=None, reused=False, initial=False):
        snapshot, repaired = display_report(record)
        local = snapshot["local"]
        base = f"/v3/inspections/{record.inspection_id}"
        if workflow and not record.owner.startswith("lan-guest:"):
            status, selected, attempts, comparison, stored_reason = workflow.report(record, attempt_id)
        else:
            status, selected, attempts, comparison, stored_reason = "unnecessary", None, [], None, None
            if attempt_id:
                raise error(404, "attempt_missing", "Review attempt not found")
        if comparison:
            retain_findings(comparison, snapshot["layers"])
        if comparison and repaired:
            local_findings = {f["id"]: f for f in local["findings"]}
            for finding in comparison["findings"]:
                if finding["id"] in repaired:
                    corrected = local_findings[finding["id"]]
                    finding.update(
                        assignment=corrected["assignment"], ownership_state=corrected["ownership_state"]
                    )
                    if finding["review"] == "proposed":
                        finding["reason"] = corrected["reason"]
            comparison["unassigned"] = [fid for fid in comparison["unassigned"] if fid not in repaired]
        if comparison:
            # A stored Luna rename or assignment can differ from the local finding.
            visible = {f["id"] for f in comparison["findings"] if not paint_damage_on_unpainted_part(f) and not incompatible_dent(f)}
            retain_findings(comparison, visible)
        if initial and reason is None:
            reason = "preview_required" if local["findings"] or local["joints"] else "no_eligible_damage"
        if reason and selected is None:
            stored_reason = reason
            status = (
                "unnecessary"
                if reason in {"local_only", "no_eligible_damage", "preview_required"}
                else "unreviewed"
            )
        return dict(
            version="3",
            inspection_id=record.inspection_id,
            baseline_url=base + "/baseline",
            original_url=base + "/original",
            authority="shadow",
            review_status=status,
            reason=stored_reason,
            reused=reused,
            selected_attempt_id=selected,
            attempts=attempts,
            local=local,
            comparison=comparison,
        )

    @router.post("/inspections")
    async def upload(
        request: Request,
        response: Response,
        file: UploadFile = File(...),
        parts_conf: float = Form(0.30, ge=0.1, le=1),
        damage_conf: float = Form(0.30, ge=0.1, le=1),
        adaptive: Literal["off", "balanced", "speed"] = Form("balanced"),
        rotation: int = Form(-1),
        review_mode: Literal["auto", "local"] = Form("auto"),
        owner: str = Depends(inspection_owner),
    ):
        record, existing = await inspect_record(file, parts_conf, damage_conf, adaptive, rotation, owner)
        reason = "local_only" if local_only or is_guest(request) or review_mode == "local" else None
        result = await asyncio.to_thread(document, record, initial=True, reason=reason, reused=existing)
        polling(response, result)
        return result

    async def inspect_record(file, parts_conf, damage_conf, adaptive, rotation, owner):
        if rotation not in {-1, 0, 90, 180, 270}:
            raise error(422, "rotation", "Invalid rotation")
        content = await file.read(MAX + 1)
        if len(content) > MAX:
            raise error(413, "photo_size", "Maximum upload size is 16 MiB")
        settings = dict(
            parts_conf=parts_conf, damage_conf=damage_conf, adaptive=adaptive, rotation=rotation
        )
        settings_json = canonical({"settings": settings, "versions": versions})

        def lookup():
            inspect_photo(content)
            checksum = digest(content)
            return checksum, repository.matching(owner, checksum, settings_json)

        def reserve():
            with repository.write(2 * len(content)):
                pass

        def save(baseline, snapshot, upright):
            record = Snapshot(
                uuid4().hex, owner, checksum, settings_json, canonical(baseline), canonical(snapshot), now()
            )
            return repository.save(record, content, upright)

        checksum, record = await asyncio.to_thread(lookup)
        existing = record is not None
        if record is None:
            slot = local_slot
            if concurrent_inspections:
                slot = in_flight.setdefault((owner, checksum, settings_json), asyncio.Lock())
            elif slot.locked():
                raise error(429, "local_busy", "Another inspection is running")
            async with slot:
                if concurrent_inspections:
                    cached = await asyncio.to_thread(repository.matching, owner, checksum, settings_json)
                    if cached is not None:
                        return cached, True
                await asyncio.to_thread(reserve)
                name = PurePosixPath((file.filename or "photo").replace(chr(92), "/")).name[:160]
                baseline, snapshot, upright = await predictor(content, name, settings)
                record = await asyncio.to_thread(save, baseline, snapshot, upright)
            if archive:
                archive.wakeup.set()
        elif archive and await asyncio.to_thread(repository.archive_status, record.inspection_id) is None:
            await asyncio.to_thread(repository.enqueue_archive, record.inspection_id)
            archive.wakeup.set()
        return record, existing

    def polling(response, result):
        if result["review_status"] in {"queued", "running"}:
            response.status_code = 202
            response.headers["Location"] = "/v3/inspections/" + result["inspection_id"]
            response.headers["Retry-After"] = "1"

    @router.get("/inspections/{inspection_id}/luna-preview")
    def preview(inspection_id: str, response: Response, owner: str = Depends(access.owner_for)):
        if workflow is None:
            raise error(409, "external_review_disabled", "Luna preview is unavailable")
        response.headers["Cache-Control"] = "no-store"
        return workflow.preview(repository.read(owner, inspection_id))

    @router.post("/inspections/{inspection_id}/luna-preview")
    async def approve(
        inspection_id: str,
        body: ApproveReview,
        response: Response,
        owner: str = Depends(access.owner_for),
    ):
        if workflow is None:
            raise error(409, "external_review_disabled", "External review is disabled")
        row = repository.read(owner, inspection_id)
        selected = await workflow.approve(row, body.preview_id)
        result = document(row, attempt_id=selected)
        polling(response, result)
        return result

    @router.post("/inspections/{inspection_id}/reanalyze")
    async def reanalyze(inspection_id: str, owner: str = Depends(access.owner_for)):
        repository.read(owner, inspection_id)
        raise error(409, "preview_required", "Open the Luna preview before approving another review")

    @router.get("/inspections/{inspection_id}")
    def status(
        inspection_id: str, attempt_id: str | None = None, owner: str = Depends(inspection_owner)
    ):
        return document(repository.read(owner, inspection_id), attempt_id=attempt_id)

    def describe_archive(record):
        job = repository.archive_status(record.inspection_id)
        if job is None:
            return {"status": "not_archived"}
        key = job["manifest_key"]
        return {
            "status": "complete" if key else ("retrying" if job["attempts"] else "queued"),
            "bucket": archive.objects.bucket,
            "image_key": key,
            "metadata_url": f"/v3/inspections/{record.inspection_id}/archive/metadata" if key else None,
        }

    @router.post("/inspections/{inspection_id}/archive", status_code=202)
    async def request_archive(inspection_id: str, owner: str = Depends(inspection_owner)):
        record = await asyncio.to_thread(repository.read, owner, inspection_id)
        if archive is None:
            raise error(503, "archive_disabled", "Inspection archive is unavailable")
        await asyncio.to_thread(repository.enqueue_archive, record.inspection_id)
        archive.wakeup.set()
        return await asyncio.to_thread(describe_archive, record)

    @router.get("/inspections/{inspection_id}/archive")
    def archive_status(inspection_id: str, owner: str = Depends(inspection_owner)):
        record = repository.read(owner, inspection_id)
        if archive is None:
            raise error(503, "archive_disabled", "Inspection archive is unavailable")
        return describe_archive(record)

    @router.get("/inspections/{inspection_id}/archive/metadata")
    def archive_metadata(inspection_id: str, owner: str = Depends(inspection_owner)):
        record = repository.read(owner, inspection_id)
        if archive is None:
            raise error(503, "archive_disabled", "Inspection archive is unavailable")
        data = archive.manifest(record)
        if data is None:
            raise error(404, "archive_metadata_unavailable", "Archive metadata is unavailable")
        return data

    def inspection_image(owner, inspection_id, kind):
        if archive:
            record = repository.read(owner, inspection_id)
            archived = archive.image(record, kind)
            if archived is not None:
                return archived, "minio"
        return repository.read(owner, inspection_id, image=kind), "sqlite"

    @router.get("/inspections/{inspection_id}/baseline")
    def baseline(inspection_id: str, owner: str = Depends(inspection_owner)):
        return json.loads(repository.read(owner, inspection_id).baseline_json)

    @router.get("/inspections/{inspection_id}/original")
    def original(inspection_id: str, owner: str = Depends(inspection_owner)):
        raw, source = inspection_image(owner, inspection_id, "original")
        with Image.open(io.BytesIO(raw)) as image:
            media = Image.MIME[image.format]
        return Response(
            raw, media_type=media,
            headers={"X-Content-Type-Options": "nosniff", "X-Serein-Storage": source},
        )

    @router.get("/inspections/{inspection_id}/model-comparison")
    def model_comparison(inspection_id: str, owner: str = Depends(inspection_owner)):
        from serein.rendering.source_comparison import render_source_comparison

        record = repository.read(owner, inspection_id)
        snapshot = json.loads(record.snapshot_json)
        settings = json.loads(record.settings_json).get("settings", {})
        raw, source = inspection_image(owner, inspection_id, "upright")
        try:
            image = render_source_comparison(raw, snapshot, settings.get("damage_conf", .30))
        except ValueError as exc:
            raise error(422, "evidence_mismatch", str(exc)) from None
        return Response(image, media_type="image/png",
                        headers={"X-Serein-Storage": source, "Cache-Control": "no-store"})

    @router.get("/inspections/{inspection_id}/evidence")
    def evidence(inspection_id: str, owner: str = Depends(inspection_owner)):
        saved, _ = display_report(repository.read(owner, inspection_id))
        return {k: saved[k] for k in ("evidence", "disposition", "transform")}

    @router.get("/inspections/{inspection_id}/panels/{part_id}/tiles")
    def panel_tiles(inspection_id: str, part_id: str, owner: str = Depends(inspection_owner)):
        from serein.rendering.panel_damage import panel_masks, mask_tiles

        record = repository.read(owner, inspection_id)
        snapshot, _ = display_report(record)
        if archive:
            tiles = archive.tiles(record, part_id, snapshot)
            if tiles is not None:
                return JSONResponse(tiles, headers={"X-Serein-Storage": "minio"})
        _, masks = panel_masks(snapshot, part_id)
        if not masks:
            raise error(404, "no_panel_damage", "No visible damage mask on this part")
        return JSONResponse(mask_tiles(masks), headers={"X-Serein-Storage": "sqlite"})

    @router.get("/inspections/{inspection_id}/panels/{part_id}/damage")
    def panel_damage(
        inspection_id: str, part_id: str, kind: str | None = None, owner: str = Depends(inspection_owner)
    ):
        from serein.rendering.panel_damage import panel_masks, overlay, color

        snapshot, _ = display_report(repository.read(owner, inspection_id))
        panel, masks = panel_masks(snapshot, part_id)
        if not masks or (kind is not None and kind not in masks):
            raise error(404, "no_panel_damage", "No visible damage of this type on the selected panel")
        raw, source = inspection_image(owner, inspection_id, "upright")
        legend = json.dumps({label: color(label) for label in masks}, ensure_ascii=True)
        return Response(
            overlay(raw, panel, masks, kind),
            media_type="image/png",
            headers={"Cache-Control": "private, no-store", "X-Damage-Colors": legend,
                     "X-Serein-Storage": source},
        )

    @router.get("/inspections/{inspection_id}/pick")
    def pick(inspection_id: str, x: int, y: int, owner: str = Depends(inspection_owner)):
        from serein.matching.evidence import unpack

        snapshot, _ = display_report(repository.read(owner, inspection_id))
        hits = []
        for row in snapshot["local"]["findings"]:
            layers = snapshot["layers"][row["id"]]
            part = layers.get("part")
            if not part:
                continue
            damage = layers["damage"]
            if is_seam_link(row):
                x0, y0, width, height = damage["box"]
                if x0 <= x < x0 + width and y0 <= y < y0 + height and unpack(damage)[y, x]:
                    hits.append((False, part["area"], damage["area"], row["id"]))
                    continue
            left, top, w, h = part["box"]
            if not (left <= x < left + w and top <= y < top + h):
                continue
            panel = visible_panel(part, row["assignment"], snapshot.get("evidence", []))
            if unpack(panel)[y, x]:
                hits.append((not bool(unpack(damage)[y, x]), panel["area"], damage["area"], row["id"]))
        return {"ids": [r[-1] for r in sorted(hits)]}

    @router.get("/inspections/{inspection_id}/groups")
    def groups(
        inspection_id: str, attempt_id: str | None = None, owner: str = Depends(inspection_owner)
    ):
        record = repository.read(owner, inspection_id)
        snapshot, _ = display_report(record)
        doc = document(record, attempt_id=attempt_id)
        return {
            view: summary(doc[view]["findings"], snapshot["layers"])
            for view in ("local", "comparison")
            if doc.get(view)
        }

    @router.get("/inspections/{inspection_id}/findings/{finding_id}/image")
    def layer(
        inspection_id: str,
        finding_id: str,
        layer: Literal["part", "damage", "intersection"],
        grouped: bool = False,
        view: Literal["local", "comparison"] = "local",
        attempt_id: str | None = None,
        owner: str = Depends(inspection_owner),
    ):
        record = repository.read(owner, inspection_id)
        snapshot, _ = display_report(record)
        shown = (
            snapshot["local"]
            if view == "local"
            else document(record, attempt_id=attempt_id)["comparison"]
        )
        if shown is None:
            raise error(404, "comparison_missing", "No reviewed comparison for this attempt")
        if finding_id not in snapshot["layers"]:
            raise error(404, "finding_missing", "Finding not found")
        packed = snapshot["layers"][finding_id].get(layer)
        seam_group = False
        if grouped:
            group = next(
                (g for g in display_groups(shown["findings"], snapshot["layers"])
                 if any(r["id"] == finding_id for r in g)),
                None,
            )
            if group:
                seam_group = len(group) > 1 and is_seam_link(group[0])
                if layer != "part" or seam_group:
                    packed = combined(group, snapshot["layers"], layer)
        if not packed:
            return Response(status_code=204)
        if layer == "part" and not seam_group:
            finding = next(
                (row for row in snapshot["local"]["findings"] if row["id"] == finding_id), None
            )
            if finding:
                packed = visible_panel(packed, finding["assignment"], snapshot.get("evidence", []))
        raw, source = inspection_image(owner, inspection_id, "upright")
        return Response(render(raw, packed, layer), media_type="image/png",
                        headers={"X-Serein-Storage": source})

    if not local_only:
        return router

    retired = {"preview", "approve", "reanalyze"}
    router.routes = [route for route in router.routes if route.name not in retired]
    public = APIRouter(route_class=ComparisonRoute)
    public.include_router(router, include_in_schema=False)

    @public.post("/merge-car-damage-part", tags=["Inspection"], summary="Inspect and archive parts and damage")
    async def merge(
        request: Request,
        response: Response,
        file: UploadFile = File(...),
        parts_conf: float = Form(0.30, ge=0.1, le=1),
        damage_conf: float = Form(0.30, ge=0.1, le=1),
        adaptive: Literal["off", "balanced", "speed"] = Form("balanced"),
        rotation: int = Form(-1),
    ):
        if request.headers.get("sec-fetch-site") == "cross-site":
            raise error(403, "origin", "Use a same-origin request")
        if request.headers.get("origin"):
            access.same_origin(request)
        # Like parts and damage, the owner workstation can run local inference
        # directly. A browser cookie does not authorize this path.
        owner = access.owner if is_trusted(request) else inspection_owner(request)
        if archive is None:
            raise error(503, "archive_disabled", "Inspection archive is unavailable")
        record, _ = await inspect_record(file, parts_conf, damage_conf, adaptive, rotation, owner)
        job = await asyncio.to_thread(describe_archive, record)
        for _ in range(8):
            if job["status"] == "complete":
                break
            await asyncio.sleep(0.25)
            job = await asyncio.to_thread(describe_archive, record)
        if job["status"] != "complete":
            response.status_code = 202
            response.headers["Retry-After"] = "2"
        inspection_id = record.inspection_id
        return {
            "inspection_id": inspection_id,
            "dashboard_url": f"/serein/compare?inspection={inspection_id}",
            "minio_path": f"s3://{archive.objects.bucket}/{object_prefix(record)}/",
            "archive_status": job["status"],
            "archive_status_url": f"/v3/inspections/{inspection_id}/archive",
            "archive_metadata_url": job["metadata_url"],
        }

    return public
