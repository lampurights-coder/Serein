from layout_rules import layout
import base64
import hashlib
import importlib.util
import io
import time
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError, ImageColor
import numpy as np
from fastapi import HTTPException
import torch
from yolo_runtime import Yolo, cv2
from serein.inference.part_adjacency import correct_part_layout
from serein.inference.part_masks import select_sam_parts

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
TITLE = ImageFont.truetype(FONT, 16)
SMALL = ImageFont.truetype(FONT, 13)
CROSS = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))


def panel(rgb, items, title, keys, subtitle, fusion, added=None):
    """Draw only the final output list, since sided aggregation can change SAM indices."""
    h, w = rgb.shape[:2]
    owner = np.zeros((h, w), np.uint16)

    def paint(i):
        mask = cv2.resize(items[i][3].view(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
        owner[mask != 0] = i + 1

    order = sorted(range(len(items)), key=lambda i: np.count_nonzero(items[i][3]), reverse=True)
    for i in order:
        paint(i)
    if added is not None:
        for i in order:
            if fusion.part_family(items[i][1]) in fusion.SIDED_PARTS:
                paint(i)
    lut = np.zeros((len(items) + 1, 3), np.uint8)
    badges = []
    for i, (source, label, _, _) in enumerate(items):
        number = keys[(source, label)]
        lut[i + 1] = ImageColor.getrgb(fusion.COLORS[(number - 1) % len(fusion.COLORS)])
        visible = (owner == i + 1).view(np.uint8)
        x, y, dw, dh = cv2.boundingRect(visible)
        if min(dw, dh) < 14:
            continue
        region = visible[max(y - 1, 0) : y + dh + 1, max(x - 1, 0) : x + dw + 1]
        dist = cv2.distanceTransform(region, cv2.DIST_L2, 5)
        _, peak, _, pt = cv2.minMaxLoc(dist)
        if peak >= 8:
            badges.append((max(x - 1, 0) + pt[0], max(y - 1, 0) + pt[1], number))
    base = rgb.copy()
    tint = cv2.addWeighted(rgb, 0.45, lut[owner], 0.55, 0)
    cv2.copyTo(tint, (owner != 0).view(np.uint8), base)
    rim = cv2.morphologyEx(
        owner, cv2.MORPH_GRADIENT, CROSS, borderType=cv2.BORDER_CONSTANT, borderValue=0
    )
    base[(rim != 0) & (owner != 0)] = 255
    if added is not None:
        y, x = np.ogrid[:h, :w]
        extra = cv2.resize(added.view(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST_EXACT)
        base[(extra != 0) & ((x + y) % 10 < 2)] = 255
    present = sorted({keys[(s, n)] for s, n, _, _ in items})
    out = Image.new("RGB", (w, 56 + h + 26 * ((len(present) + 1) // 2)), "#18212b")
    out.paste(Image.fromarray(base), (0, 56))
    d = ImageDraw.Draw(out)
    d.text((10, 7), title, font=TITLE, fill="white")
    d.text((10, 31), subtitle, font=SMALL, fill="#cbd5e1")
    for x, y, number in badges:
        d.text(
            (x, y + 56),
            str(number),
            anchor="mm",
            font=TITLE,
            fill="white",
            stroke_width=2,
            stroke_fill="black",
        )
    names = list(keys)
    for j, num in enumerate(present):
        source, label = names[num - 1]
        x, y = 6 + j % 2 * 260, 58 + h + 26 * (j // 2)
        d.rectangle((x, y + 3, x + 10, y + 15), fill=fusion.COLORS[(num - 1) % len(fusion.COLORS)])
        tag = {"SAM": "S", "YOLO": "Y", "SAM+YOLO": "S+Y"}[source]
        d.text((x + 15, y), f"{num} {tag} {label}", font=SMALL, fill="white")
    return out


class Resident:
    def __init__(self, sam_model, script, sha, engine="yolo"):
        assert hashlib.sha256(script.read_bytes()).hexdigest() == sha
        spec = importlib.util.spec_from_file_location("original_fusion", script)
        self.fusion = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.fusion)
        self.sam = sam_model
        self.yolo = Yolo(engine)
        self.sha = sha
        self.yolo.predict(Image.new("RGB", (640, 480)), 0.30)
        torch.cuda.synchronize()

    @torch.inference_mode()
    def predict(
        self,
        data,
        sam_conf,
        yolo_conf,
        rotation,
        rules=True,
        damage=True,
        damage_conf=0.30,
        damage_model="swin",
        compact=False,
        capture_review=False,
    ):
        t = time.perf_counter()
        if isinstance(data, Image.Image):
            im = data
            if max(im.size) > 8 * min(im.size):
                raise HTTPException(422, "Maximum aspect ratio is 8:1.")
            if rotation:
                im = im.transpose(
                    {
                        90: Image.Transpose.ROTATE_270,
                        180: Image.Transpose.ROTATE_180,
                        270: Image.Transpose.ROTATE_90,
                    }[rotation]
                )
            im.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
        else:
            try:
                with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as src:
                    if (
                        src.width * src.height > 24000000
                        or min(src.size) < 16
                        or max(src.size) > 12000
                        or max(src.size) > 8 * min(src.size)
                    ):
                        raise HTTPException(
                            422, "Choose a photo under 24 MP and within an 8:1 aspect ratio."
                        )
                    im = ImageOps.exif_transpose(src).convert("RGB")
                    if rotation:
                        im = im.transpose(
                            {
                                90: Image.Transpose.ROTATE_270,
                                180: Image.Transpose.ROTATE_180,
                                270: Image.Transpose.ROTATE_90,
                            }[rotation]
                        )
                    im.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
            except (
                OSError,
                ValueError,
                SyntaxError,
                Image.DecompressionBombError,
                UnidentifiedImageError,
            ):
                raise HTTPException(422, "Choose a valid JPEG, PNG or WebP photo.")
        t1 = time.perf_counter()
        preds = self.sam.predict(im, sam_conf)
        sam = [
            ("SAM", label, pr, m)
            for label, (_, scores, masks) in preds.items()
            for pr, m in zip(scores.tolist(), masks[:, 0].numpy())
            if m.any()
        ]
        sam = select_sam_parts(sam)
        t2 = time.perf_counter()
        yolo = self.yolo.predict(im, yolo_conf)
        t3 = time.perf_counter()
        fu = self.fusion
        fused, decisions, added = fu.fuse(yolo, sam, (im.height, im.width))
        families = {}
        for _, name, _, mask in fused:
            families.setdefault(fu.part_family(name), []).append(mask)
        for _, name, _, mask in sam:
            family = families[fu.part_family(name)]
            if any(mask is v for v in family):
                continue
            if np.any(mask & ~np.logical_or.reduce(family)):
                raise RuntimeError("Original SAM coverage lost")
        n = sum(row["action"] in ("added", "added_sided") for row in decisions)
        e = len({row["sam_instance"] for row in decisions if row["action"] == "extended"})
        a = sum(row["action"] == "aggregated" for row in decisions)
        report = dict(
            sam_masks_preserved=len(sam),
            yolo_candidates=len(yolo),
            new_parts=n,
            sam_masks_extended=e,
            yolo_pixels_added=int(np.count_nonzero(added)),
            sided_parts_aggregated=a,
            yolo_decisions=decisions,
        )
        if rules:
            fused, report["layout"] = layout(fused, yolo, self.sam.last, fu.part_family)
            started = time.perf_counter()
            fused, corrections = correct_part_layout(fused, sam, yolo, self.sam.last, fu.part_family)
            report["layout"]["adjacency_ms"] = round((time.perf_counter() - started) * 1000, 3)
            report["layout"]["corrections"].extend(corrections)
        else:
            report["layout"] = dict(status="disabled", checks=0, corrections=[], review=[], ms=0)
        t4 = time.perf_counter()
        damage_jpeg = sam_damage_jpeg = None
        paired = damage and damage_model == "both"
        a_masks, b_masks = ([], []) if paired else (None, None)
        report["damage_mode"] = damage_model if damage else "off"
        review_swin, review_sam = ([], []) if capture_review and paired else (None, None)
        if damage:
            if damage_model in ("swin", "both"):
                report["damage"], damage_jpeg = self.swin.predict(
                    im, fused, damage_conf, a_masks, compact, review_capture=review_swin
                )
                report["damage"]["canvas_hw"] = self.swin.net.last_canvas
            if damage_model == "sam":
                report["damage"], damage_jpeg = self.damage.predict(
                    im, fused, damage_conf, b_masks, compact, review_capture=review_sam
                )
            elif damage_model == "both":
                report["sam_damage"], sam_damage_jpeg = self.damage.predict(
                    im, fused, damage_conf, b_masks, compact, review_capture=review_sam
                )
        td = time.perf_counter()
        jpeg = None
        if not compact:
            labels = sorted({(s, l) for s, l, _, _ in sam + yolo + fused})
            keys = {key: i + 1 for i, key in enumerate(labels)}
            rgb = np.asarray(
                im.resize((520, max(1, round(im.height * 520 / im.width))), Image.Resampling.LANCZOS)
            )
            panels = [
                panel(rgb, sam, f"SAM 3  /  TensorRT  /  {sam_conf:.2f}", keys, f"{len(sam)} masks", fu),
                panel(
                    rgb,
                    yolo,
                    f"YOLO26x  /  INT8  /  {yolo_conf:.2f}",
                    keys,
                    f"{len(yolo)} candidates",
                    fu,
                ),
                panel(
                    rgb,
                    fused,
                    "SAM 3 + YOLO26x",
                    keys,
                    f'{a} aggregated, {n} added, {e} extended, {len(report["layout"]["corrections"])} layout fixes',
                    fu,
                    added,
                ),
            ]
            grid = Image.new("RGB", (1560, max(p.height for p in panels)), "#18212b")
            for i, p in enumerate(panels):
                grid.paste(p, (520 * i, 0))
            out = io.BytesIO()
            grid.save(out, format="JPEG", quality=94)
            jpeg = base64.b64encode(out.getvalue()).decode("ascii")
        from serein.review.car_report import prepare

        evidence = prepare(im, fused, a_masks, b_masks) if paired else None
        scene = None
        if compact and not damage:
            from serein.rendering.scene import part_scene

            scene = part_scene(im, fused)
        t5 = time.perf_counter()
        timings = {
            k: round(1000 * (v - u), 2)
            for k, u, v in [
                ("decode", t, t1),
                ("sam", t1, t2),
                ("yolo", t2, t3),
                ("fusion", t3, t4),
                ("damage", t4, td),
                ("render", td, t5),
                ("total", t, t5),
            ]
        }
        result = dict(
            _scene=scene,
            _evidence=evidence,
            report=report,
            sam_damage_jpeg=sam_damage_jpeg,
            damage_jpeg=damage_jpeg,
            comparison_jpeg=jpeg,
            elapsed_s=round(t5 - t, 3),
            timings_ms=timings,
            mode="resident",
            input_size=im.size,
            sam_conf=sam_conf,
            yolo_conf=yolo_conf,
            rotation=rotation,
            script_sha256=self.sha,
        )
        if capture_review and paired:
            result["_review_capture"] = (
                im,
                (
                    {"parts_sam": sam, "parts_yolo": yolo},
                    fused,
                    {"swin": review_swin, "damage_sam": review_sam},
                ),
            )
        return result
