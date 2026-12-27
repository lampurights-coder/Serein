"""CarDD specialist on the upright RGB image. Associate masks without changing part coverage."""

import io
import base64
import time
import importlib.util
from serein.settings import paths
from serein.matching.selection import SPECIAL_CONF, selected_masks
from serein.matching.parts import part_family
from serein.matching.snapshot import LIGHT_DAMAGE_PARTS
import numpy as np
from PIL import Image
import torch
from yolo_runtime import cv2

COLORS = {
    "dent": (255, 122, 40),
    "scratch": (255, 39, 99),
    "crack": (157, 93, 255),
    "glass shatter": (0, 193, 247),
    "lamp broken": (255, 212, 35),
    "tire flat": (55, 220, 140),
}

COLORS.update(
    {
        "missing part": (0, 215, 201),
        "broken headlight": (255, 195, 40),
        "hole / puncture": (177, 115, 255),
        "paint damage": (48, 138, 255),
        "broken glass": (60, 216, 129),
    }
)


COLORS["dislocation"] = (255, 141, 35)


class Damage:
    model_name = "CarDD SAM 3.1 epoch 2"

    def __init__(self):
        root = paths.parts_api / "damage_engine"
        spec = importlib.util.spec_from_file_location("damage_runtime", root / "car_parts.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.net = mod.CarParts()
        assert (
            set(self.net.prompts)
            == {"dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"}
            and self.net.batch_size == 3
        )
        self.net.predict(Image.new("RGB", (640, 480)), 0.30)
        torch.cuda.synchronize()

    def predict(self, image, parts, threshold, capture=None, compact=False, review_capture=None):
        started = time.perf_counter()
        pred = self.net.predict(image, min(threshold, SPECIAL_CONF))
        inferred = time.perf_counter()
        rgb = None if compact else np.array(image)
        rows = []
        masks = sorted(
            selected_masks(pred, parts, threshold),
            key=lambda t: -t[0],
        )
        for score, k, m in masks:
            x, y, w, h = cv2.boundingRect(m.view(np.uint8))
            sl = np.s_[y : y + h, x : x + w]
            crop = m[sl]
            area = int(np.count_nonzero(crop))
            overlap = {}
            for _, label, _, pm in parts:
                cnt = int(np.count_nonzero(pm[sl] & crop))
                if cnt:
                    overlap[label] = max(cnt, overlap.get(label, 0))
            matches = [
                {"part": label, "fraction": round(cnt / area, 3)}
                for label, cnt in sorted(overlap.items(), key=lambda item: -item[1])
                if cnt >= 0.10 * area
            ]
            if k in {"lamp broken", "broken headlight"}:
                allowed = LIGHT_DAMAGE_PARTS["broken lamp"]
                matches = [m for m in matches if part_family(m["part"])[0] in allowed][:1]
            rows.append(
                dict(
                    id=len(rows) + 1,
                    damage=k,
                    score=round(score, 4),
                    area=area,
                    box_xywh=[x, y, w, h],
                    color="#%02x%02x%02x" % COLORS[k],
                    parts=matches,
                )
            )
            if capture is not None:
                capture.append((rows[-1], crop.copy()))
            if review_capture is not None:
                saved_crop = capture[-1][1] if capture is not None else crop.copy()
                # Comparison uses the fused masks to recheck seam ownership.
                native = "scratch" if k == "dislocation" else k
                review_capture.append((dict(rows[-1], damage=native, _review_score=score), saved_crop))
        if compact:
            return dict(
                model=self.model_name,
                threshold=threshold,
                instances=rows,
                inference_ms=round(1000 * (inferred - started), 2),
                total_ms=round(1000 * (time.perf_counter() - started), 2),
            ), None
        for (_, k, m), row in reversed(list(zip(masks, rows))):
            x, y, w, h = row["box_xywh"]
            sl = np.s_[y : y + h, x : x + w]
            roi = rgb[sl]
            mask = m[sl]
            roi[mask] = (roi[mask] * 0.48 + np.array(COLORS[k]) * 0.52).astype(np.uint8)
            contours, _ = cv2.findContours(
                mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(
                roi, contours, -1, COLORS[k], max(1, round(min(image.size) / 540)), cv2.LINE_AA
            )
        radius = max(9, min(24, round(min(image.size) / 45)))
        for row in reversed(rows):
            x, y, w, h = row["box_xywh"]
            pt = (max(radius, min(image.width - radius, x)), max(radius, min(image.height - radius, y)))
            cv2.circle(rgb, pt, radius, (16, 29, 42), -1, cv2.LINE_AA)
            cv2.circle(rgb, pt, radius, COLORS[row["damage"]], 2, cv2.LINE_AA)
            num = str(row["id"])
            scale = radius / (25 if len(num) < 2 else 30)
            (tw, th), _ = cv2.getTextSize(num, 0, scale, 1)
            cv2.putText(
                rgb, num, (pt[0] - tw // 2, pt[1] + th // 2), 0, scale, (255, 255, 255), 1, cv2.LINE_AA
            )
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=93)
        jpg = base64.b64encode(buf.getvalue()).decode("ascii")
        return dict(
            model=self.model_name,
            threshold=threshold,
            instances=rows,
            inference_ms=round(1000 * (inferred - started), 2),
            total_ms=round(1000 * (time.perf_counter() - started), 2),
        ), jpg


class SwinSpecialist(Damage):
    model_name = "Mask2Former Swin-L / TensorRT INT8/FP16"

    def __init__(self):
        from swin_runtime import SwinDamage

        root = paths.parts_api / "swin_engine" / "int8-v1"
        self.net = SwinDamage(root, [(800, 1088), (800, 1216), (1216, 800), (1088, 800), (768, 1344)])
        self.net.predict(Image.new("RGB", (640, 480)), 0.30)
        torch.cuda.synchronize()
