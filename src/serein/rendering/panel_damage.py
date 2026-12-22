"""Render the visible intersections of all damage on one physical part."""

from io import BytesIO
import hashlib
import colorsys
import numpy as np
from PIL import Image
from scipy import ndimage
from serein.matching.edges import seam_region
from serein.matching.evidence import unpack
from serein.rendering.groups import is_seam_link
from serein.rendering.layers import visible_panel

PALETTE = {
    "scratch": "#00E5FF",
    "dent": "#FF316D",
    "crack": "#FFDC19",
    "hole / puncture": "#A879FF",
    "paint damage": "#64FF38",
    "missing part": "#FF842B",
    "broken lamp": "#FF75EF",
    "broken headlight": "#FF75EF",
    "broken taillight": "#FF75EF",
    "broken glass": "#4893FF",
    "flat tire": "#00FFB0",
    "dislocation": "#FF842B",
}


def color(label):
    if label in PALETTE:
        return PALETTE[label]
    hue = int(hashlib.sha256(label.encode()).hexdigest()[:6], 16) / 16777216
    return "#%02X%02X%02X" % tuple(round(255 * v) for v in colorsys.hsv_to_rgb(hue, 0.85, 1))


def panel_masks(snapshot, pid):
    masks = {}
    panel = None
    for row in snapshot["local"]["findings"]:
        if not pid or row["assignment"]["part_id"] != pid:
            continue
        layer = snapshot["layers"][row["id"]]
        seam = is_seam_link(row)
        if not layer.get("part") or (not seam and not layer.get("intersection")):
            continue
        if panel is None:
            panel = unpack(visible_panel(layer["part"], row["assignment"], snapshot.get("evidence", [])))
        if seam:
            mark = seam_region(unpack(layer["damage"]), panel)
        else:
            mark = unpack(layer["intersection"]) & panel
        if mark.any():
            kind = row["damage_type"]
            if kind in masks:
                masks[kind] |= mark
            else:
                masks[kind] = mark
    return panel, dict(sorted(masks.items()))


def overlay(upright, panel, masks, kind=None):
    with Image.open(BytesIO(upright)) as photo:
        rgb = np.array(photo.convert("RGB"))
    rgb[~panel] = rgb[~panel] * 0.51
    edge = panel & ~ndimage.binary_erosion(panel, iterations=max(1, min(panel.shape) // 540))
    rgb[edge] = 240
    active = {kind: masks[kind]} if kind else masks
    count = sum((m.astype(np.uint16) for m in active.values()))
    y, x = np.nonzero(count)
    total = count[y, x]
    # Stripes alternate only among classes actually present at each pixel.
    band = max(3, max(panel.shape) // 280)
    slot = ((x + y) // band) % total
    rank = np.zeros_like(total)
    for label, m in active.items():
        here = m[y, x]
        pick = here & (rank == slot)
        rank += here
        yy, xx = y[pick], x[pick]
        tint = np.array(tuple(bytes.fromhex(color(label)[1:])))
        rim = m & ~ndimage.binary_erosion(m, iterations=max(1, min(panel.shape) // 650))
        alpha = np.where(rim[yy, xx], 1.0, 0.78)[:, None]
        rgb[yy, xx] = np.rint(rgb[yy, xx] * (1 - alpha) + tint * alpha).astype(np.uint8)
    buf = BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", compress_level=2)
    return buf.getvalue()


def mask_tiles(masks):
    """Send only the cropped transparent highlights. The browser has the photo."""
    import base64

    result = []
    for name, mask in masks.items():
        y, x = np.nonzero(mask)
        left, top = int(x.min()), int(y.min())
        region = mask[top : int(y.max()) + 1, left : int(x.max()) + 1]
        tint = color(name)
        pixels = np.zeros((*region.shape, 4), dtype=np.uint8)
        pixels[region, :3] = tuple(bytes.fromhex(tint[1:]))
        pixels[region, 3] = 94
        rim = region & ~ndimage.binary_erosion(region, iterations=max(1, round(max(region.shape) / 200)))
        pixels[rim, 3] = 255
        stream = BytesIO()
        Image.fromarray(pixels).save(stream, format="PNG")
        result.append(
            dict(
                name=name,
                color=tint,
                left=left,
                top=top,
                png=base64.b64encode(stream.getvalue()).decode("ascii"),
            )
        )
    return result
