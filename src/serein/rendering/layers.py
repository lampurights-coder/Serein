import io

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from serein.matching.evidence import pack, unpack
from serein.matching.parts import compatible_side, part_family

COLORS = {"part": (0, 225, 251), "damage": (255, 74, 126), "intersection": (255, 229, 0)}


DOOR_COMPONENTS = {
    "front_door": {"front_side_window", "front_door_glass", "side_mirror"},
    "rear_door": {"rear_side_window", "rear_door_glass"},
}


def door_panel(packed, assignment, evidence):
    """Isolate the visible door panel for display using saved component masks."""
    components = DOOR_COMPONENTS.get(assignment["name"])
    if not components:
        return packed
    door_mask = unpack(packed)
    panel = door_mask.copy()
    for observation in evidence:
        if not observation["source_role"].startswith("parts_"):
            continue
        name, side = part_family(observation["native_class"])
        if name not in components or not compatible_side(assignment["side"], side):
            continue
        component = observation["binary_mask"]
        if component["frame"] != packed["frame"] or component["area"] >= packed["area"]:
            continue
        component_mask = unpack(component)
        inside = np.count_nonzero(door_mask & component_mask)
        # Most of the component must belong to this door instance.
        if inside >= 0.6 * component["area"]:
            panel &= ~component_mask
    if not panel.any() or np.array_equal(door_mask, panel):
        return packed
    return pack(panel, frame=packed["frame"])


def visible_panel(packed, assignment, evidence):
    if assignment["name"] != "front_bumper":
        return door_panel(packed, assignment, evidence)

    bumper = unpack(packed)
    fenders = {"parts_sam": [], "parts_yolo": []}
    for observation in evidence:
        source = observation["source_role"]
        if source not in fenders or observation["full_score"] < 0.55:
            continue
        if part_family(observation["native_class"])[0] not in {"front_fender", "fender"}:
            continue
        mask = observation["binary_mask"]
        if mask["frame"] == packed["frame"]:
            fenders[source].append(unpack(mask))

    panel = bumper.copy()
    for sam in fenders["parts_sam"]:
        for yolo in fenders["parts_yolo"]:
            # Only remove a fender when both models establish the same outline.
            if np.count_nonzero(sam & yolo) < 0.8 * np.count_nonzero(sam | yolo):
                continue
            inside = bumper & sam
            if np.count_nonzero(inside) >= 0.8 * np.count_nonzero(sam):
                panel &= ~inside
    if not panel.any() or np.array_equal(bumper, panel):
        return packed
    return pack(panel, frame=packed["frame"])


def render(upright, packed, layer):
    mask = unpack(packed)
    with Image.open(io.BytesIO(upright)) as image:
        rgb = np.array(image.convert("RGB"))
    if rgb.shape[:2] != mask.shape:
        raise ValueError("Layer does not match the saved image")
    color = COLORS[layer]
    rgb[mask] = np.rint(rgb[mask] * 0.45 + np.array(color) * 0.55).astype(np.uint8)
    rim = mask & ~ndimage.binary_erosion(mask, iterations=max(1, min(mask.shape) // 500))
    rgb[rim] = color
    stream = io.BytesIO()
    overlay = Image.fromarray(rgb)
    if packed["area"] < 80:
        # Keep the exact filled pixels, with a readable locator for tiny masks.
        x, y, w, h = packed["box"]
        pad = max(8, min(rgb.shape[:2]) // 45)
        draw = ImageDraw.Draw(overlay)
        draw.rectangle(
            (
                max(0, x - pad),
                max(0, y - pad),
                min(rgb.shape[1] - 1, x + w - 1 + pad),
                min(rgb.shape[0] - 1, y + h - 1 + pad),
            ),
            outline=color,
            width=2,
        )
    overlay.save(stream, format="PNG")
    return stream.getvalue()
