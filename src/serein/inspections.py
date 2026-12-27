"""Run one inspection and persist the report without holding the GPU during review."""

import asyncio
import base64
import time
from functools import partial
from pathlib import Path
from uuid import uuid4
from fastapi import HTTPException, Response
from serein.inference import worker, gpu
from serein.storage import history as storage
from serein.review import luna
from serein import telemetry


def ms(t):
    return round((time.perf_counter() - t) * 1000, 2)


def predict(data, mode, conf, parts_conf, adaptive, rotation, force, capture_review=False):
    ispart = mode == "car-part"
    runner = partial(
        worker.resident.predict,
        damage=not ispart,
        damage_model="both",
        damage_conf=conf,
        compact=True,
        capture_review=capture_review,
    )
    with gpu.Peak() as peak:
        result = worker.orient_and_run(runner, data, rotation, force, adaptive, parts_conf, parts_conf)
    result["gpu"] = peak.result()
    return result


def assemble(result, mode, name, conf, parts_conf, record_id=None):
    from serein.review.car_report import complete, encode

    info = dict(attempted=False, cost_usd=0.0)
    started = time.perf_counter()
    timings = result["timings_ms"]
    local = timings["total"]
    rec = dict(
        mode=mode,
        name=name,
        shape=list(result["input_size"]),
        view=result["viewpoint"]["view"],
        rotation=result["rotation"],
        gpu=result["gpu"],
        usage=info,
        damage_threshold=conf,
        parts_threshold=parts_conf,
    )
    if mode == "car-part":
        scene, rec["parts"] = result.pop("_scene")
    else:
        token = luna.usage.set(info)
        link = luna.inspection_id.set(record_id)
        try:
            result = complete(result, mode == "vlm-call", True)
        finally:
            luna.usage.reset(token)
            luna.inspection_id.reset(link)
        rec["inspection"] = result["report"]["inspection"]
        scene = result.pop("_scene")
        for key in ("damage", "sam_damage"):
            timings["swin" if key == "damage" else "sam_damage"] = result["report"][key]["inference_ms"]
    clean, marked = [base64.b64decode(encode(x)) for x in scene]
    timings["vlm"] = info.get("vlm_ms", 0)
    timings["inference_ms"] = local
    timings["total"] = round(local + ms(started), 2)
    timings["postprocess"] = round(max(0, timings["total"] - local - timings["vlm"]), 2)
    timings.pop("report", None)
    rec["timings"] = timings
    if record_id is not None:
        rec["id"] = record_id
    return rec, clean, marked


# Bound the amount of image data retained while remote reviews wait.
pending = asyncio.Semaphore(3)
review_lock = asyncio.Lock()


async def handle(mode, file, conf, parts_conf, adaptive, rotation, force, output="json"):
    if rotation not in (-1, 0, 90, 180, 270) or adaptive not in ("off", "balanced", "speed"):
        raise HTTPException(422, "Invalid rotation or prompt setting")
    if pending.locked() or worker.lock.locked() or (mode == "vlm-call" and review_lock.locked()):
        raise HTTPException(429, "Another inspection is running. Try again shortly.")
    async with pending:
        if mode == "vlm-call":
            await review_lock.acquire()
        try:
            await asyncio.to_thread(storage.space)
            data = await file.read(worker.MAX + 1)
            if len(data) > worker.MAX:
                raise HTTPException(413, "Maximum 16 MiB.")
            name = Path((file.filename or "photo").replace(chr(92), "/")).name[:160]
            async with worker.lock:
                result = await asyncio.get_running_loop().run_in_executor(
                    worker.pool, predict, data, mode, conf, parts_conf, adaptive, rotation, force
                )
            rec, clean, marked = await asyncio.to_thread(
                assemble, result, mode, name, conf, parts_conf, uuid4().hex
            )
            telemetry.observe(rec)
            saved = await asyncio.to_thread(storage.save, rec, data, clean, marked)
            if output == "image":
                return Response(marked, media_type="image/jpeg", headers={"X-Inspection-ID": saved["id"]})
            return saved
        except HTTPException as exc:
            telemetry.errors.labels(mode, str(exc.status_code)).inc()
            raise
        except Exception:
            telemetry.errors.labels(mode, "500").inc()
            raise
        finally:
            if mode == "vlm-call":
                review_lock.release()
