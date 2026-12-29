"""Triton 26.11 adapter for the existing TensorRT 10.2 CUDA graph bindings."""

import importlib.util
import json
import math
from pathlib import Path
import sys
import os
import time
import traceback
import numpy as np
from PIL import Image
import triton_python_backend_utils as pb
import torch

BASE = Path("/bindings")
sys.path[:0] = [str(BASE / x) for x in ("optimized", "parts-api", "fusion")]
from routing import Router
from yolo_runtime import Yolo, cv2
from small_engine import SmallEngine
from swin_runtime import SwinDamage
from gpu import Peak, read


def elapsed(t):
    return round((time.perf_counter() - t) * 1000, 3)


def encode(rows, packs, name, result):
    """Copy only masks which have visible pixels, preserving query and class order."""
    if name == "yolo":
        stream = ((k, s, m) for _, k, s, m in result)
    else:
        stream = (
            (k, s, m)
            for k, (_, scores, masks) in result.items()
            for s, m in zip(scores.tolist(), masks[:, 0].numpy())
        )
    for label, score, mask in stream:
        if not math.isfinite(score):
            raise ValueError("nonfinite model output")
        x, y, width, height = cv2.boundingRect(mask.view(np.uint8))
        if width == 0 or height == 0:
            continue
        r, d = x + width, y + height
        packs.append(np.packbits(mask[y:d, x:r]))
        rows.append([name, label, score, x, y, r, d])


class TritonPythonModel:
    def initialize(self, args):
        torch.set_num_threads(6)
        torch.cuda.set_device(int(args["model_instance_device_id"]))
        self.cuda_resize = os.environ.get("SEREIN_CUDA_RESIZE", "1") == "1"
        self.resize_count = {"yolo": 0, "swin": 0}
        self.extra_graphs = os.environ.get("SEREIN_EXTRA_GRAPHS", "1") == "1"
        if self.cuda_resize:
            import gpu_resize

            self.resize = gpu_resize
        self.clip = SmallEngine("clip16")
        self.tilt = SmallEngine("tilt16")
        with np.load(BASE / "parts-api/vehicle_labels.npz") as f:
            self.labels, self.accept, self.features = (
                f["labels"],
                f["accept"],
                f["features"],
            )
        self.sam = Router()
        self.yolo = Yolo("selective")
        self.swin = SwinDamage(
            BASE / "swin",
            [(800, 1088), (800, 1216), (1216, 800), (1088, 800), (768, 1344)],
        )
        if self.extra_graphs:
            from replay import FixedGraph

            self.yolo.engine = FixedGraph(self.yolo.engine, self.yolo.tensor)
            self.swin.engines = {k: FixedGraph(v) for k, v in self.swin.engines.items()}
        spec = importlib.util.spec_from_file_location(
            "damage_net", BASE / "damage/car_parts.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.damage = mod.CarParts()
        if (
            len(self.sam.prompts) != 21
            or self.sam.batch_size != 7
            or self.damage.batch_size != 3
        ):
            raise RuntimeError("incompatible prompt plans")
        img = Image.new("RGB", (640, 480))
        for net in (self.sam, self.yolo, self.swin, self.damage):
            net.predict(img, 0.30)
        with torch.inference_mode():
            if self.cuda_resize:
                rgb = torch.from_numpy(np.array(img)).to("cuda")
                self.resize.yolo_predict(self.yolo, rgb, 0.30)
                self.resize.swin_predict(self.swin, rgb, img, 0.30)
        torch.cuda.synchronize()
        # Keep one engine set. Only the independent Swin graph runs on the
        # side stream. The SAM bindings retain their original stream.
        self.side = None
        self.side_count = 0
        if self.cuda_resize and self.extra_graphs and os.getenv("SEREIN_OVERLAP", "1") == "1":
            self.side = torch.cuda.Stream()
            self.host = torch.empty(2048 * 2048 * 3, dtype=torch.uint8, pin_memory=True)
            self.events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        print(
            f"Serein ready, CUDA resize={self.cuda_resize}, extra graphs={self.extra_graphs}",
            flush=True,
        )

    def damage_pair(self, frame, im, conf, timings):
        # Submit the Swin graph asynchronously, then run SAM while it is
        # in flight. Drain on errors too: fixed bindings are reused next turn.
        begin, end = self.events
        host = self.host[:frame.size].view(frame.shape)
        host.copy_(torch.from_numpy(frame))
        try:
            with torch.cuda.stream(self.side):
                begin.record()
                rgb = host.to("cuda", non_blocking=True)
                finish = self.resize.enqueue_swin(self.swin, rgb, im, conf)
                end.record()
            start = time.perf_counter()
            damage = self.damage.predict(im, conf)
            timings["damage"] = elapsed(start)
            with torch.cuda.stream(self.side):
                end.synchronize()
                start = time.perf_counter()
                swin = finish()
                timings["swin"] = round(begin.elapsed_time(end) + elapsed(start), 3)
        finally:
            self.side.synchronize()
        self.side_count += 1
        return (("swin", swin), ("damage", damage))

    def run(self, pixels, options, packs):
        op = options["op"]
        if op == "metadata":
            return dict(
                gpu=torch.cuda.get_device_name(0),
                prompts=self.sam.prompts,
                yolo=self.yolo.names,
                swin=self.swin.prompts,
                damage=self.damage.prompts,
                live=read(),
                cuda_resize=self.cuda_resize,
                extra_graphs=self.extra_graphs,
                split_parts=True,
                overlap=self.side is not None,
                side_count=self.side_count,
                resize_count=self.resize_count,
            )
        if op in ("vehicle", "orientation"):
            start = time.perf_counter()
            side = 256 if op == "vehicle" else 224
            x = pixels.reshape(side, side, 3).astype(np.float32)
            x = (x / 255).transpose(2, 0, 1)[None]
            if op == "orientation":
                p = self.tilt.run(None, {"pixel_values": x})[0][0]
                return dict(
                    angle=(-90 * int(p.argmax())) % 360, confidence=float(p.max())
                )
            v = self.clip.run(["image_embeds"], {"pixel_values": x})[0][0]
            scores = self.features @ (v / np.linalg.norm(v))
            if not np.isfinite(scores).all():
                raise ValueError("invalid vehicle scores")
            i = int(scores.argmax())
            ok = bool(self.accept[i])
            return dict(
                model="MobileCLIP-S0",
                status="passed" if ok else "blocked",
                label=str(self.labels[i]),
                noncar=not ok,
                similarity=round(float(scores[i]), 4),
                ms=elapsed(start),
            )
        if op not in ("segment", "sam", "yolo", "damage"):
            raise ValueError("unknown operation")
        h, w = options["height"], options["width"]
        pc, dc = options["parts"], options["damage"]
        if not (
            0 < min(w, h) and max(w, h) <= 2048 and 0.1 <= pc <= 1 and 0.1 <= dc <= 1
        ):
            raise ValueError("invalid tensor or threshold")
        frame = pixels.reshape(h, w, 3)
        im = Image.fromarray(frame)
        pair = op == "damage" and self.side is not None
        upload = self.cuda_resize and op != "sam" and not pair
        rgb = torch.from_numpy(frame).to("cuda") if upload else None
        adaptive = options["adaptive"]
        if adaptive not in ("balanced", "speed", "off"):
            raise ValueError("invalid prompt route")
        self.sam.enabled = adaptive if adaptive != "off" else False
        self.sam.closeup = options["force"]
        rows, timings = [], {}
        nets = []
        if op in ("sam", "segment"):
            nets.append(("sam", self.sam, pc))
        if op in ("yolo", "segment"):
            nets.append(("yolo", self.yolo, pc))
        if op == "damage" and not pair:
            nets = [("swin", self.swin, dc), ("damage", self.damage, dc)]
        with Peak() as peak:
            if pair:
                start = time.perf_counter()
                preds = self.damage_pair(frame, im, dc, timings)
                timings["pair_ms"] = elapsed(start)
                for tag, pred in preds:
                    encode(rows, packs, tag, pred)
                self.resize_count["swin"] += 1
            for tag, net, conf in nets:
                start = time.perf_counter()
                if self.cuda_resize and tag == "yolo":
                    pred = self.resize.yolo_predict(net, rgb, conf)
                elif self.cuda_resize and tag == "swin":
                    pred = self.resize.swin_predict(net, rgb, im, conf)
                else:
                    pred = net.predict(im, conf)
                timings[tag] = elapsed(start)
                encode(rows, packs, tag, pred)
                if self.cuda_resize and tag in self.resize_count:
                    self.resize_count[tag] += 1
        return dict(
            view=self.sam.last if op in ("segment", "sam") else None,
            masks=rows,
            gpu=peak.result(),
            timing=timings,
            canvas=self.swin.last_canvas if op == "damage" else None,
        )

    @torch.inference_mode()
    def execute(self, requests):
        result = []
        for req in requests:
            try:
                payload = pb.get_input_tensor_by_name(req, "PIXELS").as_numpy()
                opts = pb.get_input_tensor_by_name(req, "OPTIONS").as_numpy()
                if opts.size > 2048:
                    raise ValueError("oversized options")
                packs = []
                info = self.run(payload, json.loads(opts.tobytes()), packs)
                raw = json.dumps(info, allow_nan=False, separators=(",", ":")).encode()
                result.append(
                    pb.InferenceResponse(
                        output_tensors=[
                            pb.Tensor("INFO", np.frombuffer(raw, np.uint8).copy()),
                            pb.Tensor(
                                "BITS",
                                (
                                    np.concatenate(packs)
                                    if packs
                                    else np.zeros(1, np.uint8)
                                ),
                            ),
                        ]
                    )
                )
            except Exception:
                traceback.print_exc()
                result.append(
                    pb.InferenceResponse(
                        error=pb.TritonError("Serein inference failed")
                    )
                )
        return result
