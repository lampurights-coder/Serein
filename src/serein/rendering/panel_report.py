"""Part-first photographic findings. All areas are unions on original upright pixels."""

import numpy as np
from yolo_runtime import cv2


def packed_parts(parts, active, shape):
    out = {}
    for _, label, _, mask in parts:
        if label not in active:
            continue
        if mask.shape != shape:
            raise ValueError("Part / damage frame mismatch")
        bits = np.packbits(mask != 0)
        if label in out:
            out[label] |= bits
        else:
            out[label] = bits
    return shape, out


def position(mask, bounds):
    x, y, w, h = bounds
    m = cv2.moments(mask, True)
    if not m["m00"]:
        return None
    dx = (m["m10"] / m["m00"] - x + 0.5) / w
    dy = (m["m01"] / m["m00"] - y + 0.5) / h
    return (
        ["upper", "middle", "lower"][min(2, int(3 * dy))]
        + " "
        + ["left", "center", "right"][min(2, int(3 * dx))]
    )


def crop_image(img, rect, scale, encode):
    x, y, w, h = rect
    pad = max(22, int(0.22 * max(w, h)))
    roi = img[
        max(0, int((y - pad) * scale)) : int((y + h + pad) * scale) + 1,
        max(0, int((x - pad) * scale)) : int((x + w + pad) * scale) + 1,
    ]
    if not roi.size:
        return None
    f = min(1.0, 420 / max(roi.shape[:2]))
    if f < 1:
        roi = cv2.resize(
            roi,
            (max(1, round(roi.shape[1] * f)), max(1, round(roi.shape[0] * f))),
            interpolation=cv2.INTER_AREA,
        )
    return encode(roi)


def summarize(base, kept, native, scale, encode):
    shape, packed = native
    groups = {}
    for row, members in kept:
        groups.setdefault(row["part"], {}).setdefault(row["label"], []).append((row, members))
    panels = []
    photos = {}
    for part, types in groups.items():
        pm = (
            np.unpackbits(packed[part], count=shape[0] * shape[1]).reshape(shape)
            if part in packed
            else None
        )
        visible = int(pm.sum()) if pm is not None else 0
        bounds = cv2.boundingRect(pm) if visible else None
        union = np.zeros(shape, np.uint8)
        lines = []
        for label, regions in types.items():
            mask = np.zeros(shape, np.uint8)
            evidence = []
            for row, members in regions:
                for src, crop in members:
                    x, y, w, h = src["box_xywh"]
                    mask[y : y + h, x : x + w] |= crop.astype(np.uint8, copy=False)
                evidence.append(
                    dict(
                        id=row["id"],
                        agreement=row["level"],
                        best_iou=max((m["iou"] for m in row["matches"]), default=None),
                    )
                )
            overlap = mask & pm if visible else None
            area = int(overlap.sum()) if visible else 0
            located = area > 0
            rect = cv2.boundingRect(overlap if located else mask)
            if located:
                union |= overlap
            photo_id = str(len(photos) + 1) if len(photos) < 24 else None
            if photo_id:
                photos[photo_id] = crop_image(base, rect, scale, encode)
            labels = list(dict.fromkeys(t for r, _ in regions for t in r["damage"]))
            share = area / max(1, int(mask.sum()))
            lines.append(
                dict(
                    damage=label,
                    alternatives=labels if len(labels) > 1 else [],
                    position=position(overlap, bounds) if located else None,
                    visible_area_pct=round(100 * area / visible, 3) if located else None,
                    affected_pixels=area if located else None,
                    part_review=share < 0.5,
                    evidence=evidence,
                    crop=photo_id,
                    box_xywh=list(rect),
                    severity=None,
                )
            )
        panels.append(
            dict(
                part=part,
                visible_pixels=visible or None,
                visible_area_pct=round(100 * int(union.sum()) / visible, 3)
                if visible and union.any()
                else None,
                damage_types=lines,
            )
        )
    return panels, photos
