"""Local inspection endpoints and operational status."""

import asyncio
import json
import math
import os
import time
from typing import Literal
from urllib.parse import urlencode
from urllib.request import urlopen

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import RedirectResponse

from serein import telemetry
from serein.matching.selection import SPECIAL_CONF
from serein.api import legacy
from serein.api.routes import inspect_photo
from serein.inference import gpu, worker
from serein.inspections import handle

router = APIRouter()


@router.get("/", include_in_schema=False)
def index():
    return RedirectResponse("/serein/compare")


@router.get("/health", tags=["Service"])
async def health(request: Request):
    result = await legacy.health(request)
    return result | {"service": "Serein", "monitoring": "/monitoring", "gpu_live": await asyncio.to_thread(gpu.read)}


@router.get("/config", tags=["Service"])
async def config(request: Request):
    result = await legacy.health(request)
    return {
        "upload": {"formats": ["image/jpeg", "image/png", "image/webp"], "max_mib": 16, "max_megapixels": 24},
        "defaults": {"parts_conf": 0.30, "damage_conf": 0.30,
                     "dislocation_conf": SPECIAL_CONF, "missing_part_conf": SPECIAL_CONF, "rotation": -1, "adaptive": "balanced"},
        "models": {
            "vehicle_classifier": result["vehicle_filter"],
            "rotation": result["orientation"],
            "parts": ["SAM 3", "YOLO26x"],
            "damage": result["damage_models"],
        },
        "minio": {"enabled": bool(os.environ.get("SEREIN_MINIO_ENDPOINT")),
                  "bucket": os.environ.get("SEREIN_MINIO_BUCKET"), "layout": "YYYY/MM/DD/<inspection_id>/"},
        "monitoring": {"collector": "Prometheus", "deployment": "docker", "metrics_url": "/metrics"},
    }


@router.post("/test-image", tags=["Inspection"], summary="Validate an image upload without inference")
async def test_image(file: UploadFile = File(...)):
    data = await file.read(worker.MAX + 1)
    if len(data) > worker.MAX:
        raise HTTPException(413, "Maximum 16 MiB.")
    return {"valid": True, "bytes": len(data), **await asyncio.to_thread(inspect_photo, data, decode=True)}


router.get("/metrics", include_in_schema=False)(telemetry.metrics)


def endpoint(mode, summary):
    @router.post(
        "/" + mode, tags=["Inspection"], summary=summary, operation_id=mode.replace("-", "_"),
        responses={200: {"content": {"image/jpeg": {"schema": {"type": "string", "format": "binary"}}}}},
    )
    async def run(
        file: UploadFile = File(...),
        damage_conf: float = Form(0.3, ge=0.1, le=1),
        parts_conf: float = Form(0.3, ge=0.1, le=1),
        adaptive: str = Form("balanced"),
        rotation: int = Form(-1),
        force: bool = Form(False),
        output: Literal["json", "image"] = Form("json", description="Return report JSON or a marked JPEG"),
    ):
        return await handle(mode, file, damage_conf, parts_conf, adaptive, rotation, force, output)


endpoint("car-part", "Draw car parts with SAM and YOLO")
endpoint("car-damage", "Draw damage with Swin-L and SAM")


@router.get("/monitoring", tags=["Service"])
def monitoring():
    """Recent GPU, inference and storage metrics from Docker Prometheus."""
    now = int(time.time())
    query = (
        '{__name__=~"up|serein_gpu_process_bytes|serein_gpu_util_pct|serein_gpu_power_w|'
        'serein_last_image_inference_seconds|serein_gpu_free_bytes|serein_storage_free_bytes|'
        'serein_sqlite_bytes",job="serein"}'
    )
    params = urlencode(dict(query=query, start=now - 1800, end=now, step=10))
    try:
        with urlopen("http://127.0.0.1:9090/api/v1/query_range?" + params, timeout=3) as res:
            data = json.load(res)["data"]["result"]
        series = []
        for item in data:
            name = item["metric"]["__name__"]
            vals = [[t, float(v)] for t, v in item["values"] if math.isfinite(float(v))]
            if vals:
                series.append({"name": name, "endpoint": item["metric"].get("endpoint"), "values": vals})
        return {"collector": "prometheus", "deployment": "docker", "series": series, "window_minutes": 30}
    except Exception as exc:
        raise HTTPException(503, "Prometheus unavailable") from exc
