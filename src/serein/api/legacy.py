"""Original parts and fusion endpoints on the same single-worker runtime."""

import asyncio
import logging
from fastapi import APIRouter, Request, File, UploadFile, HTTPException, Form
from fastapi.responses import FileResponse, HTMLResponse
from serein.api.guard import is_trusted
from serein.inference import worker
from serein.inference.worker import (
    HERE,
    MAX,
    lock,
    pool,
    orient_and_run,
    segment,
    bundle,
    FUSION,
    run_original,
)

router = APIRouter()


@router.get("/parts", include_in_schema=False)
def home():
    return FileResponse(HERE / "index.html")


@router.get("/legacy-health", include_in_schema=False)
async def health(request: Request):
    return {
        "ready": True,
        "vehicle_filter": "MobileCLIP-S0 TRT FP16",
        "orientation": "TinyLens TRT FP16",
        "gpu": request.app.state.gpu,
        "prompts": worker.model.prompts,
        "batch": 7,
        "damage": worker.resident.swin.model_name,
        "damage_models": {
            "swin": worker.resident.swin.model_name,
            "sam": worker.resident.damage.model_name,
        },
        "sam_damage_prompts": worker.resident.damage.net.prompts,
        "damage_prompts": worker.resident.swin.net.prompts,
        "swin_prompts": worker.resident.swin.net.prompts,
        "viewpoint": "AutoInspect ResNet18 TRT FP16",
        "fusion": "resident",
        "yolo": "YOLO26x INT8",
        "yolo_classes": len(worker.resident.yolo.names),
    }


@router.post("/predict")
async def predict(
    file: UploadFile = File(...),
    threshold: float = Form(0.30, ge=0.10, le=1.0),
    rotation: int = Form(-1, description="Auto (-1) or explicit clockwise degrees after EXIF"),
    adaptive: str = Form("balanced"),
    force: bool = Form(False, description="Bypass the car filter for a close-up"),
):
    """Upload a JPEG, PNG or WebP. Auto by default, explicit clockwise rotation after EXIF. Returns pixel boxes and binary masks."""
    if rotation not in (-1, 0, 90, 180, 270):
        raise HTTPException(422, "Rotation must be -1, 0, 90, 180 or 270.")
    if lock.locked():
        raise HTTPException(429, "The GPU is busy. Try again in a moment.")
    async with lock:
        data = await file.read(MAX + 1)
        if len(data) > MAX:
            raise HTTPException(413, "Maximum upload is 16 MiB.")
        try:
            return await asyncio.get_running_loop().run_in_executor(
                pool, orient_and_run, segment, data, rotation, force, adaptive, threshold
            )
        except HTTPException:
            raise
        except Exception:
            logging.exception("Prediction failed")
            raise HTTPException(500, "Prediction failed. Try a smaller photo or higher confidence.")


@router.get("/fusion", include_in_schema=False)
def fusion_page(request: Request):
    template = HERE / "fusion.html"
    if is_trusted(request):
        return FileResponse(template)
    page = template.read_text(encoding="utf-8")
    # The legacy page expects these controls in the DOM even when unavailable.
    page = page.replace(
        "</head>",
        "<style>#lunaRun,#lunaNote,.modes{display:none!important}</style></head>",
        1,
    )
    page = page.replace('href="/">SAM only', 'href="/parts">SAM only', 1)
    page = "\n".join(
        line for line in page.splitlines() if not line.startswith("fetch('/fusion/condition-example')")
    )
    return HTMLResponse(page)


@router.get("/fusion/condition-example", include_in_schema=False)
def condition_example():
    return FileResponse(HERE / "condition-sample.json", media_type="application/json")


@router.get("/fusion/example")
def example():
    return bundle(FUSION.parent / "fusion-sided-sam030-yolo030-five" / "010952")


@router.post("/predict/fusion")
async def predict_fusion(
    request: Request,
    luna: bool = Form(False),
    damage_model: str = Form("swin", pattern="^(swin|sam|both)$"),
    mode: str = Form("resident"),
    damage: bool = Form(True),
    damage_conf: float = Form(0.30, ge=0.1, le=1),
    rules: bool = Form(True),
    file: UploadFile = File(...),
    sam_conf: float = Form(0.30, ge=0.1, le=1),
    yolo_conf: float = Form(0.30, ge=0.1, le=1),
    rotation: int = Form(-1, description="Auto (-1) or explicit clockwise degrees after EXIF"),
    adaptive: str = Form("balanced"),
    force: bool = Form(False, description="Bypass the car filter for a close-up"),
):
    """Use mode resident for both TensorRT engines, or original for the checkpoint script. Returns its three-panel JPEG (base64) and decision report."""
    if not is_trusted(request) and (luna or mode != "resident"):
        raise HTTPException(403, "LAN guests can run local TensorRT inspections only.")
    if rotation not in (-1, 0, 90, 180, 270):
        raise HTTPException(422, "Invalid rotation.")
    if lock.locked():
        raise HTTPException(429, "Another image is running. Please try again shortly.")
    async with lock:
        data = await file.read(MAX + 1)
        if len(data) > MAX:
            raise HTTPException(413, "Maximum upload is 16 MiB.")
        if mode not in ("resident", "original"):
            raise HTTPException(422, "Choose resident or original.")
        from functools import partial

        if luna and (mode != "resident" or not damage or damage_model != "both"):
            raise HTTPException(422, "Luna requires both damage engines in Fast mode.")
        runner = (
            partial(
                worker.resident.predict,
                rules=rules,
                damage=damage,
                damage_conf=damage_conf,
                damage_model=damage_model,
            )
            if mode == "resident"
            else run_original
        )
        try:
            result = await asyncio.get_running_loop().run_in_executor(
                pool, orient_and_run, runner, data, rotation, force, adaptive, sam_conf, yolo_conf
            )
        except HTTPException:
            raise
        except Exception:
            logging.exception("Fusion failed")
            raise HTTPException(500, "Fusion failed. Try a smaller photo or a higher threshold.")

    from serein.review.car_report import complete

    return await asyncio.to_thread(complete, result, luna)
