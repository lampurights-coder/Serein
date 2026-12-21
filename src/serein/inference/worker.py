"""Local-only SAM 3.1 service for the viewpoint-aware parts engine."""

from pathlib import Path
import sys
import time
import io
import base64
import asyncio
from concurrent.futures import ThreadPoolExecutor
from fastapi import HTTPException
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
import torch

from serein import native
from serein.settings import paths, MAX_UPLOAD_BYTES

HERE = paths.parts_api
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent.parent / "optimized"))
import car_parts  # noqa: F401  Pin the optimized parts backend before loading the damage adapter.

MAX = MAX_UPLOAD_BYTES
pool = ThreadPoolExecutor(max_workers=1)
lock = asyncio.Lock()
model = None
palette = "ff79bc 416aff 23cee8 ffb929 9dd946 ff365f 00d5a3 fffff4 ffe52e a272ff 51d75b f77e32 cd70ff 228bee 8b82ff f97296 22b3ce d2d8ec 17cf96 ff7430 c274fa".split()


def setup():
    global model, resident, orientation, gate
    gate = init_gate()
    orientation = init_orientation()
    torch.set_num_threads(6)
    from routing import Router

    model = Router()
    assert model.batch_size == 7 and len(model.prompts) == 21
    model.predict(Image.new("RGB", (640, 480)), 0.30)
    torch.cuda.synchronize()
    sys.path.insert(0, str(HERE.parent / "fusion-int8-scqtxkxi"))
    from serein.inference.resident_fast import Resident

    resident = Resident(model, FUSION, ORIGINAL_SHA, engine="selective")
    from serein.inference.damage_runtime import SwinSpecialist, Damage

    resident.swin = SwinSpecialist()
    resident.damage = Damage()
    sample = FUSION.parent / "images" / "010952.jpg"
    if sample.is_file():
        resident.predict(sample.read_bytes(), 0.30, 0.30, 0)
    return torch.cuda.get_device_name(0)


def segment(data, threshold, rotation):
    img = data
    if rotation:
        img = img.transpose(
            {
                90: Image.Transpose.ROTATE_270,
                180: Image.Transpose.ROTATE_180,
                270: Image.Transpose.ROTATE_90,
            }[rotation]
        )
    img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    torch.cuda.synchronize()
    t = time.perf_counter()
    preds = model.predict(img, threshold)
    torch.cuda.synchronize()
    latency = round((time.perf_counter() - t) * 1000, 1)
    detections = []
    for idx, (name, (boxes, scores, masks)) in enumerate(preds.items()):
        for box, score, m in zip(boxes.tolist(), scores.tolist(), masks[:, 0].numpy()):
            rows = np.flatnonzero(m.any(1))
            cols = np.flatnonzero(m.any(0))
            x, y, w, h = 0, 0, 0, 0
            if rows.size:
                x, y = int(cols[0]), int(rows[0])
                w, h = int(cols[-1]) + 1 - x, int(rows[-1]) + 1 - y
            crop = m[y : y + h, x : x + w]
            packed = base64.b64encode(np.packbits(crop, axis=None).tobytes()).decode("ascii")
            detections.append(
                dict(
                    label=name,
                    score=score,
                    box=box,
                    color=palette[idx],
                    rect=[x, y, w, h],
                    area=int(crop.sum()),
                    mask=packed,
                )
            )
    detections.sort(key=lambda d: -d["score"])
    return dict(
        width=img.width,
        height=img.height,
        rotation=rotation,
        threshold=threshold,
        latency_ms=latency,
        mask_format="Base64 packed bits, row-major MSB first, cropped to rect [x,y,width,height]",
        detections=detections,
    )


# The original command owns inference, fusion, preservation checks, and rendering.
import hashlib
import json
import os
import signal
import subprocess
import tempfile

FUSION = paths.fusion
ORIGINAL_SHA = "0c05db92903584037d4964c75ca6121f3c06da47448ae2595f3925234849526f"


def bundle(stem):
    return {
        "report": json.loads(stem.with_suffix(".json").read_bytes()),
        "comparison_jpeg": base64.b64encode(stem.with_suffix(".jpg").read_bytes()).decode("ascii"),
    }


def run_original(data, sam_conf, yolo_conf, rotation):
    if hashlib.sha256(FUSION.read_bytes()).hexdigest() != ORIGINAL_SHA:
        raise HTTPException(503, "The original fusion source has changed. Verify it before running.")
    with tempfile.TemporaryDirectory(prefix="upload-", dir=HERE) as td:
        work = Path(td)
        image = work / "input.png"
        try:
            with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as src:
                if (
                    src.width * src.height > 24000000
                    or min(src.size) < 16
                    or max(src.size) > 12000
                    or max(src.size) > 8 * min(src.size)
                ):
                    raise HTTPException(
                        422, "Choose a vehicle photo under 24 MP and within an 8:1 aspect ratio."
                    )
                im = ImageOps.exif_transpose(src).convert("RGB")
                if rotation:
                    im = im.transpose(
                        {
                            90: Image.Transpose.ROTATE_270,
                            180: Image.Transpose.ROTATE_180,
                            270: Image.Transpose.ROTATE_90,
                        }[rotation]
                    )
                im.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
                im.save(image, compress_level=1)
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, UnidentifiedImageError):
            raise HTTPException(422, "Choose a valid JPEG, PNG or WebP photo.")
        if torch.cuda.mem_get_info()[0] < 8 * 1024**3:
            raise HTTPException(503, "GPU memory is busy. Try again later.")
        env = dict(
            os.environ,
            PYTHONPATH="/home/talie/arshia/sam3:/home/talie/.local/lib/python3.12/site-packages",
            PYTHONDONTWRITEBYTECODE="1",
            TMPDIR=td,
            YOLO_OFFLINE="true",
            YOLO_AUTOINSTALL="false",
            HF_HUB_OFFLINE="1",
        )
        args = [
            sys.executable,
            "-Bu",
            str(FUSION),
            "--out",
            td,
            "--sam-conf",
            str(sam_conf),
            "--yolo-conf",
            str(yolo_conf),
            str(image),
        ]
        start = time.perf_counter()
        process = subprocess.Popen(
            args, cwd=td, env=env, start_new_session=True, stdin=subprocess.DEVNULL
        )
        try:
            rc = process.wait(timeout=180)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()
            raise HTTPException(504, "Fusion exceeded three minutes. Try a smaller photo.")
        if rc:
            raise HTTPException(500, "The original fusion run failed. Check the GPU and service log.")
        return {
            **bundle(work / "input"),
            "elapsed_s": round(time.perf_counter() - start, 2),
            "sam_conf": sam_conf,
            "yolo_conf": yolo_conf,
            "rotation": rotation,
            "input_size": im.size,
            "script_sha256": ORIGINAL_SHA,
        }


import onnxruntime as ort  # noqa: F401  Initialize the runtime before clip_filter.


def init_orientation():
    from small_engine import SmallEngine

    return SmallEngine("tilt16")


from clip_filter import VehicleFilter


def init_gate():
    return VehicleFilter()


def screen(img):
    result = gate.check(img)
    if result["noncar"]:
        raise HTTPException(
            422,
            detail=dict(
                code="non_car",
                message=f"MobileCLIP classified this image as {result['label']}. Segmentation was skipped. Choose Process anyway if this is a car photo.",
                **result,
            ),
        )
    return result


def orient_and_run(runner, data, requested, force, adaptive, *settings):
    started = time.perf_counter()
    angle = requested
    confidence = None
    gate_result = dict(status="bypassed")
    if requested == -1 or not force or runner != run_original:
        try:
            with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as src:
                if src.width * src.height > 24000000 or max(src.size) > 12000 or min(src.size) < 16:
                    raise HTTPException(
                        422,
                        "Choose a photo up to 24 megapixels with sides between 16 and 12,000 pixels.",
                    )
                img = native.decode(src, data)
            if not force:
                gate_result = screen(img)
            if requested == -1:
                scale = 224 / max(img.size)
                thumb = img.resize(
                    tuple(max(1, round(d * scale)) for d in img.size), Image.Resampling.BICUBIC
                )
                square = Image.new("RGB", (224, 224), (128, 128, 128))
                square.paste(thumb, ((224 - thumb.width) // 2, (224 - thumb.height) // 2))
                x = (np.asarray(square, np.float32) / 255).transpose(2, 0, 1)[None]
                probs = orientation.run(None, {"pixel_values": x})[0][0]
                # Network output describes clockwise tilt. Our API takes clockwise correction.
                angle = (-90 * int(probs.argmax())) % 360
                confidence = float(probs.max())
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError, UnidentifiedImageError):
            raise HTTPException(422, "Choose a valid JPEG, PNG or WebP photo.")
    ms = round((time.perf_counter() - started) * 1000, 2)
    if adaptive not in ("off", "balanced", "speed"):
        raise HTTPException(422, "Choose off, balanced, or speed.")
    model.enabled = adaptive if adaptive != "off" and runner != run_original else False
    model.closeup = force
    obj = runner(data if runner == run_original else img, *settings, angle)
    if runner != run_original:
        obj["viewpoint"] = model.last.copy()
    obj.update(
        vehicle_filter=gate_result,
        rotation=angle,
        auto_rotated=requested == -1,
        orientation_confidence=confidence,
        orientation_ms=round(max(0, ms - gate_result.get("ms", 0)), 2),
    )
    if "timings_ms" in obj:
        obj["timings_ms"].update(
            vehicle_filter=gate_result.get("ms", 0),
            orientation=obj["orientation_ms"],
            total=round((time.perf_counter() - started) * 1000, 2),
        )
    if "elapsed_s" in obj:
        obj["elapsed_s"] = round(time.perf_counter() - started, 3)
    return obj
