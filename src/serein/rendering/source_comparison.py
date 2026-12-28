"""Draw the saved Swin-L mask split by SAM overlap on the upright photo."""

from collections import defaultdict
from dataclasses import dataclass
import io
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from serein.matching.evidence import unpack
from serein.matching.findings import build_findings
from serein.matching.front_panels import duplicate_front_panels
from serein.matching.parts import fuse_links
from serein.matching.rear_quarter import duplicate_fenders
from serein.matching.selection import SPECIAL_CONF
from serein.rendering.groups import combined, display_groups

SAM, SWIN = "damage_sam", "swin"
MODEL_NAMES = {SAM: "SAM", SWIN: "Swin-L"}
COLORS = {"shared": "#ff4d86", "swin": "#22e4ff"}
CONNECTIVITY = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class Annotation:
    kind: str
    model: str
    damage: str
    panel: str
    location: tuple[int, int]


def _part_inputs(snapshot, evidence, frame):
    part_sources = {row["id"]: row for row in evidence if row["source_role"].startswith("parts_")}
    masks = snapshot.get("part_masks", {})
    rows = []
    for part in snapshot.get("local", {}).get("parts", []):
        pid = part["id"]
        packed = masks.get(pid)
        if packed is None:
            continue
        related = [part_sources[eid] for eid in part.get("evidence_ids", []) if eid in part_sources]
        side = part["side"] if part["side"] in {"left", "right"} else ""
        label = " ".join(filter(None, (side, part["name"].replace("_", " "))))
        score = max((row["full_score"] for row in related), default=0.0)
        rows.append((pid, label, score, unpack(packed)))
    linked = fuse_links(rows, evidence, frame)
    for row, original in zip(linked, rows):
        row["id"] = original[0]
    return linked


def comparison_regions(snapshot, frame, damage_conf):
    """Return disjoint image masks and labels for the eligible grouped observations."""
    evidence = snapshot.get("evidence", [])
    if any(tuple(row["binary_mask"]["frame"]) != frame for row in evidence):
        raise ValueError("Saved evidence does not match the upright photo")
    parts = _part_inputs(snapshot, evidence, frame)
    duplicates = duplicate_fenders(parts) | duplicate_front_panels(parts)
    findings, layers, disposition = build_findings(
        evidence, parts, duplicate_parts=duplicates, damage_threshold=damage_conf
    )
    groups = display_groups(findings, layers)
    indices = {row["id"]: index for index, group in enumerate(groups) for row in group}
    by_id = {row["id"]: row for row in evidence}
    frame_shape = (frame[1], frame[0])
    by_model = {role: np.zeros(frame_shape, dtype=bool) for role in MODEL_NAMES}
    group_masks = defaultdict(dict)
    # Process one labeled source mask at a time. Keep source membership when
    # the display group combines detections or a defect touches multiple panels.
    links_by_source = defaultdict(list)
    for link in disposition:
        if link["state"] == "linked":
            links_by_source[link["evidence_id"]].append(link)
    for eid, links in links_by_source.items():
        row = by_id[eid]
        role = row["source_role"]
        components, _ = ndimage.label(unpack(row["binary_mask"]), structure=CONNECTIVITY)
        for link in links:
            component = components == link["component_index"]
            by_model[role] |= component
            for index in {indices[fid] for fid in link["links"]}:
                role_masks = group_masks[index]
                if role in role_masks:
                    role_masks[role] |= component
                else:
                    role_masks[role] = component.copy()

    shared = by_model[SAM] & by_model[SWIN]
    remainder = by_model[SWIN] & ~shared
    annotations = []
    for index, group in enumerate(groups):
        part = combined(group, layers, "part")
        panel = unpack(part) if part else None
        assignments = [row["assignment"] for row in group]
        panel_names = " / ".join(dict.fromkeys(_panel_name(a) for a in assignments))
        shared_sources = [role for role, mask in group_masks[index].items() if (mask & shared).any()]
        if shared_sources:
            mask = shared & np.logical_or.reduce([group_masks[index][role] for role in shared_sources])
            source = " + ".join(MODEL_NAMES[role] for role in (SAM, SWIN) if role in shared_sources)
            _annotate(annotations, "shared", source, group[0]["damage_type"], panel_names, mask, panel)
        swin_mask = group_masks[index].get(SWIN)
        if swin_mask is not None:
            _annotate(annotations, "swin", "Swin-L", group[0]["damage_type"],
                      panel_names, swin_mask & remainder, panel)
    return shared, remainder, annotations


def _panel_name(assignment):
    name = (assignment["name"] or "Unassigned").replace("_", " ")
    side = assignment["side"]
    return f"{side} {name}" if side in {"left", "right"} else name


def _annotate(rows, kind, model, damage, panel_name, region, panel):
    anchor = region if panel is None else region & panel
    if not anchor.any():
        return
    y, x = np.nonzero(anchor)
    # Pick a pixel from the center row of the region rather than putting the
    # marker at the centroid of a potentially concave mask.
    mid_y = y[len(y) // 2]
    xs = x[y == mid_y]
    rows.append(Annotation(kind, model, damage, panel_name, (int(xs[len(xs) // 2]), int(mid_y))))


def render_source_comparison(raw, snapshot, damage_conf):
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    shared, remainder, annotations = comparison_regions(snapshot, image.size, damage_conf)
    width, height = image.size
    for kind, mask in (("shared", shared), ("swin", remainder)):
        color = COLORS[kind]
        image.paste(color, (0, 0, width, height), Image.fromarray(mask.astype(np.uint8) * 115))
    for kind, mask in (("shared", shared), ("swin", remainder)):
        edge = mask & ~ndimage.binary_erosion(mask, iterations=2)
        image.paste(COLORS[kind], (0, 0, width, height), Image.fromarray(edge.astype(np.uint8) * 255))

    # Keep the legend readable even for small archived photos.
    scale = max(1, 760 / width)
    canvas_width = round(width * scale)
    canvas_height = round(height * scale)
    if scale != 1:
        image = image.resize((canvas_width, canvas_height))
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
    labels = ImageDraw.Draw(image)
    legend = []
    marker_positions = []
    for index, item in enumerate(annotations, 1):
        x, y = (round(coord * scale) for coord in item.location)
        x, y = min(max(x, 13), canvas_width-14), min(max(y, 13), canvas_height-14)
        px, py = _marker_position(x, y, canvas_width, canvas_height, marker_positions)
        marker_positions.append((px, py))
        color = COLORS[item.kind]
        if (x, y) != (px, py):
            labels.line((x, y, px, py), fill=color, width=2)
        labels.ellipse((px-12, py-12, px+12, py+12), fill="#13232f", outline=color, width=2)
        labels.text((px, py), str(index), fill="white", font=font, anchor="mm")
        text = f"{index}. {item.panel} / {item.damage} / {item.model}"
        legend.extend((color, line) for line in textwrap.wrap(text, width=(canvas_width-32)//10))

    captions = [
        (COLORS["shared"], f"Pink: shared SAM and Swin-L pixels ({int(shared.sum()):,})"),
        (COLORS["swin"], f"Cyan: Swin-L only ({int(remainder.sum()):,})"),
        ("white", f"Damage confidence {damage_conf:.2f} / Missing part and dislocation {min(damage_conf, SPECIAL_CONF):.3f}"),
    ]
    if not (shared.any() or remainder.any()):
        captions.append(("white", "No eligible Swin-L damage pixels in this inspection."))
    top = 44
    output = Image.new("RGB", (canvas_width, top+canvas_height+22*(len(captions)+len(legend))+20), "#13232f")
    write = ImageDraw.Draw(output)
    write.text((15, 12), "SAM and Swin-L damage comparison", font=font, fill="white")
    output.paste(image, (0, top))
    for index, (color, line) in enumerate(captions + legend):
        write.text((15, top+canvas_height+10+22*index), line, font=font, fill=color)
    buffer = io.BytesIO()
    output.save(buffer, format="PNG")
    return buffer.getvalue()


def _marker_position(x, y, width, height, placed):
    for radius in (0, 28, 56, 84, 112, 140):
        for dx, dy in ((radius, 0), (-radius, 0), (0, radius), (0, -radius)):
            px, py = x+dx, y+dy
            if not (13 <= px <= width-14 and 13 <= py <= height-14):
                continue
            if all((px-ax)**2+(py-ay)**2 >= 27**2 for ax, ay in placed):
                return px, py
    return x, y
