"""Compatibility adapter for the exact Serein policy, archive, and UI during migration.

Runs in-process. No socket to the live API, no device access and no engine files.
The request always uses its own prediction, even when another upload starts.
"""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar, copy_context
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import threading
import time
import traceback
import types
from types import SimpleNamespace
from urllib.parse import unquote

from fastapi import HTTPException
import inference
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch

from serein.settings import paths, ROOT

sys.path[:0] = [str(ROOT / "tools/deps"), str(paths.parts_api)]
torch.set_num_threads(6)
from prometheus_client import Gauge


def call(method, *args):
    try:
        return method(*args)
    except RuntimeError as exc:
        if str(exc) == "GPU queue wait timed out":
            raise HTTPException(503, str(exc), headers={"Retry-After": "1"}) from exc
        print("GPU RPC:", str(exc), file=sys.stderr, flush=True)
        raise HTTPException(503, "Triton is unavailable") from exc


resize_active = Gauge(
    "serein_cuda_resize_enabled", "Custom CUDA preprocessing enabled in the GPU service"
)
graphs_active = Gauge(
    "serein_extra_graphs_enabled", "YOLO and Swin CUDA graphs enabled"
)
resize_count = Gauge(
    "serein_cuda_resize_frames",
    "Completed CUDA preprocessing operations since model load",
    ["model"],
)


paired = Gauge("serein_dual_stream_frames", "Damage turns with SAM and Swin on independent streams")
overlap = Gauge("serein_dual_stream_enabled", "Swin side stream available")


def metadata():
    data = json.loads(call(inference.metadata))
    resize_active.set(int(data["cuda_resize"]))
    paired.set(data.get("side_count", 0))
    overlap.set(int(data.get("overlap", False)))
    graphs_active.set(int(data["extra_graphs"]))
    for model in ("yolo", "swin"):
        resize_count.labels(model).set(data["resize_count"][model])
    return data


def no_local_engine(*args, **kwargs):
    raise RuntimeError("GPU engines belong to the Triton container")


# The old API imports the CUDA modules eagerly. Provide only the CPU interface.
for name, members in [
    ("serein.inference.gpu", dict(read=lambda: metadata()["live"])),
    ("car_parts", dict(Engine=no_local_engine)),
    ("clip_filter", dict(VehicleFilter=no_local_engine)),
]:
    mod = types.ModuleType(name)
    vars(mod).update(members)
    sys.modules[name] = mod

import native_rules

native_rules.install()
from serein.inference import worker
from serein import inspections, native
from serein.inference.resident_fast import Resident
from serein.inference.damage_runtime import SwinSpecialist, Damage
from serein.matching.selection import SPECIAL_CONF


def setup():
    global meta, fusion
    meta = metadata()
    if hashlib.sha256(paths.fusion.read_bytes()).hexdigest() != worker.ORIGINAL_SHA:
        raise RuntimeError("Unexpected fusion script")
    spec = importlib.util.spec_from_file_location("original_fusion", paths.fusion)
    fusion = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fusion)
    fusion.fuse = lambda y, s, shape: native_rules.fuse(fusion, y, s, shape)
    worker.model = SimpleNamespace(prompts=meta["prompts"])
    worker.resident = SimpleNamespace(
        fusion=fusion,
        sam=worker.model,
        yolo=SimpleNamespace(names=meta["yolo"]),
        swin=SimpleNamespace(
            model_name=SwinSpecialist.model_name,
            net=SimpleNamespace(prompts=meta["swin"]),
        ),
        damage=SimpleNamespace(
            model_name=Damage.model_name, net=SimpleNamespace(prompts=meta["damage"])
        ),
    )
    return meta["gpu"]


def arrays(info, data, im):
    """Unpack directly into one contiguous block per label, preserving source order."""
    grouped = {k: {} for k in ("sam", "damage", "swin")}
    yolo = []
    offset = 0
    for source, label, score, x, y, r, d in info["masks"]:
        size = (r - x) * (d - y)
        bits = np.frombuffer(data, dtype=np.uint8, count=(size + 7) // 8, offset=offset)
        offset += len(bits)
        if source == "yolo":
            mask = np.zeros((im.height, im.width), dtype=np.bool_)
            mask[y:d, x:r] = np.unpackbits(bits, count=size).reshape(d - y, r - x)
            yolo.append(("YOLO", label, score, mask))
        else:
            grouped[source].setdefault(label, []).append((score, bits, x, y, r, d))
    ready = {k: {} for k in grouped}
    for source, entries in grouped.items():
        for label, rows in entries.items():
            block = np.zeros((len(rows), 1, im.height, im.width), dtype=np.bool_)
            for i, (_, bits, x, y, r, d) in enumerate(rows):
                block[i, 0, y:d, x:r] = np.unpackbits(
                    bits, count=(d - y) * (r - x)
                ).reshape(d - y, r - x)
            ready[source][label] = (
                None,
                torch.tensor([r[0] for r in rows], dtype=torch.float64),
                torch.from_numpy(block),
            )
    return ready, yolo


def evidence(info, data, im, pending):
    ready, yolo = arrays(info, data, im)

    def finish_stages():
        nonlocal pending
        if pending is None:
            return
        results = call(pending.finish)
        pending = None
        for raw, packed in results:
            stage = json.loads(raw)
            decoded, boxes = arrays(stage, packed, im)
            if "yolo" in stage["timing"]:
                yolo.extend(boxes)
            else:
                ready.update(swin=decoded["swin"], damage=decoded["damage"])
                obj.swin.net.last_canvas = stage["canvas"]
            info["timing"].update(stage["timing"])
            first, second = info["gpu"], stage["gpu"]
            for k in ("peak_device_bytes", "peak_process_bytes"):
                first[k] = max(
                    (v for v in (first[k], second[k]) if v is not None), default=None
                )
            first["samples"] += second["samples"]
            values = [first["energy_j"], second["energy_j"]]
            first["energy_j"] = sum(values) if None not in values else None

    def await_damage(key):
        finish_stages()
        return ready[key]

    def specialist(cls, key):
        item = cls.__new__(cls)
        item.net = SimpleNamespace(
            prompts=meta[key], last_canvas=None, predict=lambda *a: await_damage(key)
        )
        return item

    obj = Resident.__new__(Resident)
    obj.sha = worker.ORIGINAL_SHA
    obj.sam = SimpleNamespace(predict=lambda *a: ready["sam"], last=info["view"])
    obj.yolo = SimpleNamespace(predict=lambda *a: yolo)
    obj.swin = specialist(SwinSpecialist, "swin")
    obj.damage = specialist(Damage, "damage")
    obj.fusion = fusion
    if 'yolo' not in info['timing']:
        finish_stages()
    return obj


def predict(
    data, mode, conf, parts_conf, adaptive, rotation, force, capture_review=False
):
    start = time.perf_counter()
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG", "PNG", "WEBP")) as src:
            if (
                min(src.size) < 16
                or max(src.size) > 12000
                or src.width * src.height > 24000000
            ):
                raise HTTPException(
                    422,
                    "Choose a photo up to 24 megapixels with sides between 16 and 12,000 pixels.",
                )
            img = native.decode(src, data)
    except (
        OSError,
        ValueError,
        SyntaxError,
        Image.DecompressionBombError,
        UnidentifiedImageError,
    ):
        raise HTTPException(422, "Choose a valid JPEG, PNG or WebP photo.")
    first = json.loads(
        call(inference.preflight, img.tobytes(), img.width, img.height, force, rotation, request_meter.get())
    )
    gate = first["gate"]
    if gate.get("noncar"):
        raise HTTPException(
            422,
            dict(
                code="non_car",
                message=f"MobileCLIP classified this image as {gate['label']}. Segmentation was skipped. Choose Process anyway if this is a car photo.",
                **gate,
            ),
        )
    if max(img.size) > 8 * min(img.size):
        raise HTTPException(422, "Maximum aspect ratio is 8:1.")
    orientation = round(
        max(0, 1000 * (time.perf_counter() - start) - gate.get("ms", 0)), 2
    )
    angle = first["tilt"]["angle"]
    if angle:
        img = img.transpose(
            {
                90: Image.Transpose.ROTATE_270,
                180: Image.Transpose.ROTATE_180,
                270: Image.Transpose.ROTATE_90,
            }[angle]
        )
    img.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
    damage = mode != "car-part"
    tx = time.perf_counter()
    metadata_json, bits, pending = call(
        inference.segment,
        img.tobytes(),
        img.width,
        img.height,
        json.dumps(
            dict(
                parts=parts_conf,
                damage=min(conf, SPECIAL_CONF),
                adaptive=adaptive,
                force=force,
                with_damage=damage,
                split_parts=meta.get("split_parts", False),
            )
        ),
        request_meter.get(),
    )
    info = json.loads(metadata_json)
    rpc_ms = 1000 * (time.perf_counter() - tx)
    resident = evidence(info, bits, img, pending)
    result = resident.predict(
        img,
        parts_conf,
        parts_conf,
        0,
        damage=damage,
        damage_model="both",
        damage_conf=conf,
        compact=True,
        capture_review=capture_review,
    )
    total = round((time.perf_counter() - start) * 1000, 2)
    result.update(
        rotation=angle,
        auto_rotated=rotation == -1,
        orientation_confidence=first["tilt"]["confidence"],
        orientation_ms=orientation,
        viewpoint=info["view"],
        vehicle_filter=gate,
        gpu=info["gpu"],
        elapsed_s=round(total / 1000, 3),
    )
    times = info["timing"]
    result["timings_ms"].update(
        vehicle_filter=gate.get("ms", 0),
        orientation=orientation,
        total=total,
        sam=times["sam"],
        yolo=times["yolo"],
        grpc_parts=round(rpc_ms, 2),
        damage=times.get("pair_ms", times.get("swin", 0) + times.get("damage", 0)),
    )
    if damage:
        for name, key in [("damage", "swin"), ("sam_damage", "damage")]:
            report = result["report"][name]
            report["total_ms"] += times[key] - report["inference_ms"]
            report["inference_ms"] = times[key]
    return result


# Only this adapter has Rust admission and a GPU turn per RPC. Ordinary
# Python deployments keep their single resident worker and lock.
request_meter = ContextVar("serein_gpu_wait")


class InspectionPool(ThreadPoolExecutor):
    def submit(self, fn, /, *args, **kwargs):
        return super().submit(copy_context().run, fn, *args, **kwargs)


capacity = inference.capacity()
worker.pool.shutdown()
worker.pool = InspectionPool(max_workers=capacity)
worker.lock = asyncio.Semaphore(capacity)
worker.concurrent_inspections = True
inspections.pending = asyncio.Semaphore(capacity)
worker.setup = setup
inspections.predict = predict
from serein.app import app

loop = asyncio.new_event_loop()
thread = threading.Thread(target=loop.run_forever, daemon=True)
context = app.router.lifespan_context(app)


def start():
    thread.start()
    asyncio.run_coroutine_threadsafe(context.__aenter__(), loop).result(timeout=60)


def stop():
    asyncio.run_coroutine_threadsafe(context.__aexit__(None, None, None), loop).result(
        timeout=30
    )
    loop.call_soon_threadsafe(loop.stop)
    thread.join(3)


async def invoke(method, path, query, client, port, headers, data, meter):
    request_meter.set(meter)
    response = {}
    chunks = []
    received = False
    done = asyncio.Event()

    async def send(message):
        if message["type"] == "http.response.start":
            response.update(message)
        if message["type"] == "http.response.body":
            chunks.append(message.get("body", b""))
            if not message.get("more_body"):
                done.set()

    async def receive():
        nonlocal received
        if not received:
            received = True
            return dict(type="http.request", body=data, more_body=False)
        await done.wait()
        return dict(type="http.disconnect")

    scope = dict(
        type="http",
        asgi={"version": "3.0", "spec_version": "2.4"},
        http_version="1.1",
        method=method,
        scheme="http",
        path=unquote(path),
        raw_path=path.encode(),
        root_path="",
        query_string=query.encode(),
        headers=headers,
        client=(client, port),
        server=("127.0.0.1", 18765),
        state={},
    )
    try:
        await app(scope, receive, send)
    except Exception:
        traceback.print_exc()
        if "status" not in response:
            return 500, [], b"Inspection failed"
    return response["status"], response["headers"], b"".join(chunks)


def dispatch(*args):
    fut = asyncio.run_coroutine_threadsafe(invoke(*args), loop)
    try:
        return fut.result(timeout=100)
    except TimeoutError:
        fut.cancel()
        return 504, [], b"Request timed out"
