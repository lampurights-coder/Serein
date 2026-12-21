import numpy as np
from yolo_runtime import cv2
from serein.native import shade


def render(base, mask):
    marked = shade(base, mask)
    for num, color in [(1, (246, 156, 17)), (2, (245, 76, 50)), (3, (0, 178, 170))]:
        if num not in mask:
            continue
        edges = cv2.findContours(
            (mask == num).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )[0]
        cv2.drawContours(marked, edges, -1, color, 2, cv2.LINE_AA)
    return (base, marked)


def part_scene(im, parts):
    scale = min(1.0, 1280 / max(im.size))
    size = tuple(round(n * scale) for n in im.size)
    base = np.array(im.resize(size))
    paint = np.zeros(base.shape[:2], np.uint8)
    items = []
    for source, label, _, mask in parts:
        m = mask.astype(np.uint8)
        if not m.any():
            continue
        paint[cv2.resize(m, size, interpolation=cv2.INTER_NEAREST) > 0] = 3
        items.append(dict(part=label, source=source, box_xywh=list(cv2.boundingRect(m))))
    return render(base, paint), items


def damage_scene(base, kept, scale):
    paint = np.zeros(base.shape[:2], np.uint8)
    h, w = paint.shape
    for row, members in reversed(kept):
        for src, crop in members:
            x, y, cw, ch = src["box_xywh"]
            l, t = round(x * scale), round(y * scale)
            rw, rh = min(w - l, max(1, round(cw * scale))), min(h - t, max(1, round(ch * scale)))
            if min(rw, rh) < 1:
                continue
            hit = cv2.resize(crop.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST)
            roi = paint[t : t + rh, l : l + rw]
            np.maximum(roi, hit * (2 if row["level"] == "High" else 1), out=roi)
    return render(base, paint)
