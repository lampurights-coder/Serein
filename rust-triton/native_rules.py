"""Use Rust functions without changing callers in the reference checkout."""

import numpy as np
import inference
from serein.matching import assignment, edges
from serein.inference import part_masks
from serein.matching.policy import rules


def view(mask):
    return np.ascontiguousarray(mask, dtype=np.bool_).view(np.uint8)


def direct_portions(
    mask, parts, threshold=rules.minimum_part_share, *, damage_type=None
):
    found, reason = inference.portions(
        view(mask),
        [view(m) for _, m in parts],
        [
            (
                p.get("name") or "",
                p.get("side") or "",
                bool(p.get("label_corroborated")),
                p.get("score", 0.0),
            )
            for p, _ in parts
        ],
        threshold,
        damage_type == "dent",
        (rules.duplicate_door_share, rules.duplicate_door_iou),
    )
    return [(parts[i][0], mask & parts[i][1], share) for i, share in found], reason


def near_seam(mark, panel, radius):
    return np.frombuffer(
        inference.nearby(view(mark), view(panel), radius), dtype=np.bool_
    )


def select_sam_parts(items):
    kept = inference.select(
        [view(x[3]) for x in items], [x[1] for x in items], [x[2] for x in items]
    )
    return [items[i] for i in kept]


def install():
    from serein.matching import evidence, parts

    evidence.pack = parts.pack = pack
    evidence.unpack = parts.unpack = unpack
    assignment.direct_portions = direct_portions
    edges.near_seam = near_seam
    part_masks.select_sam_parts = select_sam_parts


def pack(mask, origin=(0, 0), frame=None):
    import base64, zlib

    mask = view(mask)
    (x, y, w, h), area, runs = inference.encode_runs(mask)
    frame = tuple(frame or (mask.shape[1], mask.shape[0]))
    x, y = origin[0] + x, origin[1] + y
    if x < 0 or y < 0 or x + w > frame[0] or y + h > frame[1]:
        raise ValueError("Mask outside its frame")
    return dict(
        box=[x, y, w, h],
        frame=list(frame),
        area=area,
        runs=base64.b64encode(zlib.compress(runs, 3)).decode("ascii"),
    )


def unpack(data):
    import base64, zlib

    x, y, w, h = data["box"]
    fw, fh = data["frame"]
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > fw or y + h > fh or fw * fh > 2048**2:
        raise ValueError("Invalid crop")
    obj = zlib.decompressobj()
    counts = obj.decompress(
        base64.b64decode(data["runs"], validate=True), 4 * (w * h + 1) + 1
    )
    if not obj.eof or obj.unused_data or len(counts) % 4 or data["area"] <= 0:
        raise ValueError("Invalid mask encoding")
    buf = inference.decode_runs(counts, (x, y, w, h), (fw, fh), data["area"])
    return np.frombuffer(buf, dtype=np.bool_).reshape(fh, fw)


def fuse(module, yolo, sam, shape):
    import json

    rows = list(sam) + list(yolo)

    def packed(item):
        _, label, score, mask = item
        if mask.shape != tuple(shape):
            raise ValueError("Mismatched source frame")
        family = module.part_family(label)
        return (
            label,
            label.casefold(),
            family,
            float(score),
            family in module.SIDED_PARTS,
            np.packbits(mask, bitorder="little").tobytes(),
        )

    result, log, added = inference.fuse(
        [packed(i) for i in rows],
        len(sam),
        tuple(shape),
        (module.MATCH_IOU, module.NEW_PART_UNCOVERED, module.EXTENSION_FRACTION),
    )

    def expand(raw):
        flat = np.unpackbits(
            np.frombuffer(raw, np.uint8), count=shape[0] * shape[1], bitorder="little"
        )
        return flat.view(np.bool_).reshape(shape)

    merged = []
    for i, joined, data in result:
        source, label, score, mask = rows[i]
        merged.append(
            (
                "SAM+YOLO" if joined else source,
                label,
                score,
                mask if data is None else expand(data),
            )
        )
    decisions = json.loads(log)
    for row in decisions:
        if "mask_pixels" in row:
            row["confidence"] = round(row["confidence"], 4)
        if "closest_sam_iou" in row:
            row["closest_sam_iou"] = round(row["closest_sam_iou"], 4)
    return merged, decisions, expand(added)
