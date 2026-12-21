"""Compose a single, compact review sheet from saved, aligned part and damage masks."""

import base64
import io
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from serein.matching.evidence import unpack
from serein.rendering.layers import door_panel


SHEET_TILE = 256
HEADER = 39
PANEL = (41, 211, 231)
DAMAGE = (255, 193, 64)


def target_box(question, snapshot, size):
    if "finding_id" in question:
        packed = snapshot["layers"][question["finding_id"]]["damage"]
        x, y, w, h = packed["box"]
        scale_x, scale_y = size[0] / packed["frame"][0], size[1] / packed["frame"][1]
        return x * scale_x, y * scale_y, (x + w) * scale_x, (y + h) * scale_y
    joint = next(j for j in snapshot["local"]["joints"] if j["id"] == question["joint_id"])
    x, y, w, h = joint["box"]
    sw, sh = snapshot["transform"]["working"]
    return x * size[0] / sw, y * size[1] / sh, (x + w) * size[0] / sw, (y + h) * size[1] / sh


def font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def outlined(rgb, mask, crop, color):
    if not mask:
        return
    left, top, right, bottom = crop
    pixels = unpack(mask)[top:bottom, left:right]
    resized = Image.fromarray(pixels).resize((rgb.shape[1], rgb.shape[0]), Image.Resampling.NEAREST)
    area = np.asarray(resized, dtype=bool)
    rim = area & ~ndimage.binary_erosion(area)
    rgb[rim] = color


def compose(clean, snapshot, questions):
    selected = [q for q in questions if not q["omitted_reason"]]
    if not selected:
        raise ValueError("No review targets")
    groups = {}
    for question in selected:
        key = question.get("finding_id") or question["joint_id"]
        groups.setdefault(key, []).append(question)
    if len(groups) > 4:
        raise ValueError("Review sheet supports up to four regions")

    columns = min(2, len(groups))
    sheet = Image.new("RGB", (columns * SHEET_TILE, ((len(groups) + 1) // 2) * SHEET_TILE), "#111c27")
    sheet_draw = ImageDraw.Draw(sheet)
    findings = {f["id"]: f for f in snapshot["local"]["findings"]}
    parts = {p["id"]: p["name"] for p in snapshot["local"]["parts"]}
    targets = []
    for index, (key, group) in enumerate(groups.items()):
        left, top = (index % columns) * SHEET_TILE, (index // columns) * SHEET_TILE
        a, b, c, d = target_box(group[0], snapshot, clean.size)
        padx, pady = max(20, (c - a) * 0.25), max(20, (d - b) * 0.25)
        crop = (
            int(max(0, a - padx)),
            int(max(0, b - pady)),
            int(min(clean.width, c + padx + 0.999)),
            int(min(clean.height, d + pady + 0.999)),
        )
        detail = clean.crop(crop)
        detail.thumbnail((SHEET_TILE - 10, SHEET_TILE - HEADER - 5), Image.Resampling.LANCZOS)
        patch = np.array(detail)
        finding = findings.get(key)
        content = {}
        if finding:
            layer = snapshot["layers"][key]
            part = layer.get("part")
            if part:
                part = door_panel(part, finding["assignment"], snapshot.get("evidence", []))
            outlined(patch, part, crop, PANEL)
            outlined(patch, layer["damage"], crop, DAMAGE)
            part_name = finding["assignment"]["name"] or "unassigned"
            heading = part_name.replace("_", " ") + " / " + finding["damage_type"]
        else:
            members = dict(zip(("a", "b"), (parts.get(pid, pid) for pid in group[0]["part_ids"])))
            content["members"] = members
            heading = "Joint: " + " / ".join(members.values()).replace("_", " ")
        x, y = (
            left + (SHEET_TILE - detail.width) // 2,
            top + HEADER + (SHEET_TILE - HEADER - detail.height) // 2,
        )
        sheet.paste(Image.fromarray(patch), (x, y))
        x0, y0, x1, y1 = crop
        region = [
            x + (a - x0) * detail.width / (x1 - x0),
            y + (b - y0) * detail.height / (y1 - y0),
            x + (c - x0) * detail.width / (x1 - x0),
            y + (d - y0) * detail.height / (y1 - y0),
        ]
        if not finding or min(region[2] - region[0], region[3] - region[1]) < 14:
            # Keep an easily visible locator for joints and very small masks.
            sheet_draw.rectangle(
                (
                    max(x, region[0] - 4),
                    max(y, region[1] - 4),
                    min(x + detail.width - 1, region[2] + 4),
                    min(y + detail.height - 1, region[3] + 4),
                ),
                outline=DAMAGE,
                width=1,
            )
        codes = ", ".join(q["target_id"] for q in group)
        sheet_draw.text((left + 6, top + 3), f"{key}  /  {codes}", fill="#8ff0fd", font=font(14))
        sheet_draw.text(
            (left + 6, top + 21),
            textwrap.shorten(heading, 34, placeholder="..."),
            fill="#f3f6f8",
            font=font(12),
        )
        relative = [round(p / sheet.size[i % 2], 6) for i, p in enumerate(region)]
        for question in group:
            fields = {
                k: v
                for k, v in question.items()
                if k not in {"priority", "omitted_reason", "finding_id", "joint_id", "part_ids"}
            }
            targets.append(fields | content | {"tile": index + 1, "sheet_box": relative})
    result = io.BytesIO()
    sheet.save(result, format="JPEG", quality=90)
    return (
        targets,
        ["data:image/jpeg;base64," + base64.b64encode(result.getvalue()).decode("ascii")],
        sheet.size,
    )
