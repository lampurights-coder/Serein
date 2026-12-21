"""Lossless cropped row-major masks and stable observation identities."""

import base64
import zlib

import numpy as np

from serein.models import canonical, digest


def pack(mask, origin=(0, 0), frame=None):
    mask = np.asarray(mask, dtype=bool)
    if mask.ndim != 2 or not mask.any():
        raise ValueError("Expected one nonempty mask")
    x = np.flatnonzero(mask.any(axis=0))
    y = np.flatnonzero(mask.any(axis=1))
    frame = tuple(frame or (mask.shape[1], mask.shape[0]))
    x0, x1, y0, y1 = int(x.min()), int(x.max()) + 1, int(y.min()), int(y.max()) + 1
    pixels = mask[y0:y1, x0:x1].ravel()
    boundaries = np.flatnonzero(pixels[1:] != pixels[:-1]) + 1
    runs = np.diff(np.r_[0, boundaries, pixels.size])
    if pixels[0]:
        runs = np.r_[0, runs]
    box = [origin[0] + x0, origin[1] + y0, x1 - x0, y1 - y0]
    if min(box[:2]) < 0 or box[0] + box[2] > frame[0] or box[1] + box[3] > frame[1]:
        raise ValueError("Mask outside its frame")
    return {
        "box": box,
        "frame": list(frame),
        "area": int(pixels.sum()),
        "runs": base64.b64encode(zlib.compress(runs.astype("<u4").tobytes(), 3)).decode("ascii"),
    }


def unpack(data):
    x, y, w, h = data["box"]
    fw, fh = data["frame"]
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > fw or y + h > fh or fw * fh > 2048**2:
        raise ValueError("Invalid crop")
    stream = zlib.decompressobj()
    counts = stream.decompress(base64.b64decode(data["runs"], validate=True), 4 * (w * h + 1) + 1)
    if not stream.eof or stream.unused_data or len(counts) % 4:
        raise ValueError("Invalid mask encoding")
    runs = np.frombuffer(counts, dtype="<u4")
    if (
        runs.sum() != w * h
        or runs[1::2].sum() != data["area"]
        or not data["area"]
        or np.any(runs[1:] == 0)
    ):
        raise ValueError("Mask counts do not match")
    mask = np.zeros((fh, fw), dtype=bool)
    mask[y : y + h, x : x + w] = np.repeat(np.arange(len(runs)) % 2, runs).reshape(h, w)
    return mask


def observations(source_role, rows, size):
    result = []
    for ordinal, (label, score, mask, origin) in enumerate(rows):
        packed = pack(mask, origin, size)
        result.append(
            dict(
                source_role=source_role,
                source_ordinal=ordinal,
                native_class=str(label),
                full_score=float(score),
                binary_mask=packed,
                bounding_box=packed["box"],
                pixel_count=packed["area"],
                source_frame=list(size),
            )
        )
    result.sort(
        key=lambda row: (
            row["native_class"],
            row["bounding_box"],
            -row["full_score"],
            digest(canonical(row["binary_mask"]).encode()),
        )
    )
    for i, row in enumerate(result):
        row["id"] = f"{source_role}-{i+1}"
    return result
