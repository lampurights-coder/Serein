"""Inspection, history, service status and monitoring endpoints."""

import json
import os
import time
from fastapi import APIRouter, Request, File, Form, UploadFile, HTTPException
from fastapi.responses import FileResponse, Response
from serein.settings import ROOT
from serein.api import legacy
from serein.inspections import handle
from serein.inference import gpu
from serein.storage import history as storage
from serein.review import luna
from serein import telemetry

router = APIRouter()


@router.get("/", include_in_schema=False)
@router.get("/serein", include_in_schema=False)
def index():
    return FileResponse(ROOT / "web/index.html")


@router.get("/logo.png", include_in_schema=False)
def logo():
    return FileResponse(ROOT / "web/logo.png")


@router.get("/health", tags=["Service"])
async def health(request: Request):
    h = await legacy.health(request)
    h.update(
        service="Serein",
        luna_configured=luna.KEY.is_file(),
        monitoring="/metrics",
        gpu_live=gpu.read(),
        rust=True,
    )
    return h


@router.get("/config", tags=["Service"])
def config():
    return dict(
        confidence=0.30,
        match_iou=0.30,
        view="balanced",
        max_mib=16,
        model=luna.model,
        rate_usd_per_million=dict(input=0.10, cached=0.01, output=0.50),
        comparison_enabled=os.environ.get("SEREIN_REVIEW_V3") == "1"
        and bool(os.environ.get("SEREIN_REVIEW_OWNER_KEY")),
        cost_basis="OpenAI standard token estimate only. Local GPU electricity and overhead excluded.",
        image_storage="SQLite on the RTX 3090",
        luna_transport="direct HTTPS",
    )


router.get("/metrics", include_in_schema=False)(telemetry.metrics)
router.get("/inspections", tags=["History"])(storage.history)


@router.get("/inspections/{key}", tags=["History"])
def report(key: str):
    return storage.fetch(key)


@router.get("/inspections/{key}/image/{kind}", include_in_schema=False)
def image(key: str, kind: str):
    if kind not in ("clean", "marked", "original"):
        raise HTTPException(404)
    raw = storage.fetch(key, kind)
    if kind == "original":
        return Response(
            raw,
            media_type="application/octet-stream",
            headers={"Content-Disposition": 'attachment; filename="original-image"'},
        )
    return Response(raw, media_type="image/jpeg")


def endpoint(mode, summary):
    @router.post("/" + mode, tags=["Inspection"], summary=summary, operation_id=mode.replace("-", "_"))
    async def run(
        file: UploadFile = File(...),
        damage_conf: float = Form(0.3, ge=0.1, le=1),
        parts_conf: float = Form(0.3, ge=0.1, le=1),
        adaptive: str = Form("balanced"),
        rotation: int = Form(-1),
        force: bool = Form(False),
    ):
        return await handle(mode, file, damage_conf, parts_conf, adaptive, rotation, force)


endpoint("car-part", "Locate parts with SAM and YOLO, without damage detection")
endpoint("car-damage", "Report damaged parts using Swin-L and SAM locally")
endpoint(
    "vlm-call", "Review a local damage report directly with OpenAI Luna (one paid call when eligible)"
)


@router.get("/demo", include_in_schema=False)
def demo():
    return storage.fetch((ROOT / "data/sample-id").read_text().strip())


from urllib.request import urlopen
from urllib.parse import urlencode
import math


@router.get("/monitoring", tags=["Service"])
def monitoring():
    """Fixed queries against the private Prometheus instance. Times shown in UTC."""
    now = int(time.time())
    query = '{__name__=~"serein_gpu_process_bytes|serein_gpu_util_pct|serein_gpu_power_w|serein_last_image_inference_seconds|serein_last_image_api_cost_usd|serein_gpu_free_bytes",job="serein"}'
    params = urlencode(dict(query=query, start=now - 1800, end=now, step=10))
    try:
        with urlopen("http://127.0.0.1:9090/api/v1/query_range?" + params, timeout=3) as res:
            data = json.load(res)["data"]["result"]
        series = []
        for item in data:
            name = item["metric"]["__name__"]
            vals = [[t, float(v)] for t, v in item["values"] if math.isfinite(float(v))]
            if vals:
                series.append(dict(name=name, endpoint=item["metric"].get("endpoint"), values=vals))
        return dict(series=series, window_minutes=30)
    except Exception:
        raise HTTPException(503, "Prometheus unavailable")
