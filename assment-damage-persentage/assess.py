"""Read one Serein archive. A paid request requires --run."""
import argparse
import base64
from decimal import Decimal
import io
import json
import os
from pathlib import Path
import re
import ssl
from shutil import copyfile
import uuid
from time import monotonic
import diagnostics
import httpx

from filelock import FileLock, Timeout as LockTimeout
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
CONFIG = Path.home() / ".config/serein"
MODEL = "gpt-6-luna"
LIMITS = {"area": 60, "dislocation": 10, "count": 30}
# Serein SAM prompts plus YOLO-only components. Never accept provider-invented names.
PARTS = ("side mirror|rear side window|front side window|front door|rear wheel|tail light|hood|"
         "license plate|headlight|grille|front wheel|front bumper|rear quarter panel|"
         "front windshield|roof|rear door|rear windshield|trunk lid|rear bumper|"
         "rocker panel|front fender|fog lamp|pillar").split("|")


def automatic(label):
    name = label.lower().replace("_", " ").replace("-", " ")
    return bool(re.search(r"\b(?:windshield|windscreen|head ?light|tail ?light|fog ?light|\w*lamp|light)\b", name))


def mask(rows, size):
    w, h = size
    result = np.zeros((h, w), dtype=bool)
    for y, start, end in rows:
        if not (0 <= y < h and 0 <= start < end <= w):
            raise ValueError("Invalid segment bounds")
        result[y, start:end] = True
    if not result.any():
        raise ValueError("Empty segment")
    return result


def archive_client(path):
    from dotenv import dotenv_values
    from minio import Minio
    env = {**dotenv_values(CONFIG / "minio.env"), **os.environ}
    bucket = env["SEREIN_MINIO_BUCKET"]
    prefix = path.removeprefix("s3://" + bucket + "/").rstrip("/") + "/"
    if not re.fullmatch(r"[0-9]{4}/[0-9]{2}/[0-9]{2}/[0-9a-f]{32}/", prefix):
        raise ValueError("Use the full minio_path or YYYY/MM/DD/inspection_id")
    client = Minio(env["SEREIN_MINIO_ENDPOINT"], secure=False, region="us-east-1",
                   access_key=env["MINIO_ROOT_USER"], secret_key=env["MINIO_ROOT_PASSWORD"])

    return client, bucket, prefix


def load_archive(path):
    client, bucket, prefix = archive_client(path)

    def get(key):
        response = client.get_object(bucket, prefix + key)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    image = Image.open(io.BytesIO(get("image.png"))).convert("RGB")
    parts, damage = {}, {}
    for obj in client.list_objects(bucket, prefix=prefix, recursive=True):
        key = obj.object_name[len(prefix):]
        if re.fullmatch(r"parts/P[0-9]+\.json", key):
            parts[key] = json.loads(get(key))
        elif re.fullmatch(r"damage/F[0-9]+(?:-P[0-9]+)?\.json", key):
            damage[Path(key).stem] = json.loads(get(key))
    return "s3://" + bucket + "/" + prefix, image, parts, damage


def area_cutoff(value=None):
    if value is None:
        value = json.loads((HERE / "assessment_config.json").read_text())["full_area_percent"]
    percent = Decimal(str(value))
    if not percent.is_finite() or not 0 < percent <= 100 or percent != percent.quantize(Decimal(".01")):
        raise ValueError("Set the full area threshold from 0.01 to 100 percent.")
    return percent


BUMPER_NEIGHBORS = {
    "rear bumper": {"rear quarter panel", "trunk lid", "tail light", "rear door", "rear wheel"},
    "front bumper": {"front fender", "hood", "headlight", "front door", "front wheel"},
}


def base_part(label):
    return re.sub(r"^(left|right) ", "", label.casefold().replace("_", " ").strip())


def compatible_panels(a, b):
    """Only interchangeable material groups. Never weaken automatic replacement rules."""
    groups = ({"front door","rear door","hood","trunk lid","roof","front bumper",
               "rear bumper","rear quarter panel","front fender","rocker panel","pillar"},
              {"front side window","rear side window"}, {"front wheel","rear wheel"},
              {"headlight","tail light","fog lamp"})
    if {a.split()[0], b.split()[0]} == {"left", "right"}:
        return False
    return any(base_part(a) in group and base_part(b) in group for group in groups)


def same_region(a, b):
    return 10 * int(np.count_nonzero(a & b)) >= 9 * max(int(a.sum()), int(b.sum()))


def conflict_options(parts, panels, canonical, groups, damage, regions, cutoff, overlay, font):
    """Offer only real, near-identical masks. Precompute both outcomes for one VLM call."""
    from itertools import combinations
    options = []
    active = {key for key in panels if key in groups}
    if not active:
        return options
    # Never propose chains or split an existing canonical bumper.
    refs = [k for k in panels if list(canonical.values()).count(k) == 1]
    sizes = {k:int(panels[k].sum()) for k in refs}
    for a, b in combinations(sorted(refs), 2):
        if a not in active and b not in active:
            continue
        if not compatible_panels(parts[a]["label"],parts[b]["label"]):
            continue
        if 10*min(sizes[a],sizes[b]) < 9*max(sizes[a],sizes[b]):
            continue
        common = int(np.count_nonzero(panels[a] & panels[b]))
        if 10*common < 9*max(sizes[a],sizes[b]):
            continue
        marks = {**groups.get(a,{}), **groups.get(b,{})}
        if "missing part" in marks.values():
            continue
        union = np.zeros_like(panels[a])
        unique = {}
        for fid, label in marks.items():
            key = (label, tuple(map(tuple,damage[fid]["segment"])))
            if key not in unique:
                unique[key] = fid
                union |= regions[fid]
        ids = [Path(k).stem for k in (a,b)]
        box = Image.fromarray(panels[a] | panels[b]).getbbox()
        keep = {}
        for ref,pid in zip((a,b),ids):
            hit = int(np.count_nonzero(union & panels[ref]))
            keep[pid] = dict(label=parts[ref]["label"], matched_pct=round(100*common/sizes[ref],2),
                             affected_pixels=hit,visible_pixels=sizes[ref],
                             coverage_pct=round(100*hit/sizes[ref],2),
                             full_area_points=100*hit >= cutoff*sizes[ref])
        options.append(dict(ids=ids,box_xyxy=list(box),if_kept=keep,
                            unique_findings={fid:marks[fid] for fid in unique.values()}))
        from PIL import ImageFilter, ImageChops
        joined = Image.fromarray((panels[a] | panels[b]).astype("uint8")*255)
        edge = ImageChops.subtract(joined,joined.filter(ImageFilter.MinFilter(5)))
        overlay.paste("#c166ff",(0,0,*overlay.size),edge)
        draw = ImageDraw.Draw(overlay)
        draw.text((box[0]+3,box[1]+3),"/".join(ids),font=font,fill="#e4acff",stroke_fill="black",stroke_width=2)
    return options


def approved_pairs(data, merges):
    offered = {frozenset(pair["ids"]) for pair in data.get("conflicts",[])}
    used = set()
    for decision in merges:
        a,b = decision["keep"],decision["drop"]
        if (frozenset((a,b)) not in offered or used.intersection((a,b))
                or not isinstance(decision.get("reason"),str) or not decision["reason"].strip()):
            raise ValueError("Invalid or overlapping panel merge")
        used.update((a,b))


def merge_records(parts, damage, merges, updates):
    """Keep raw part evidence and redirect every link. Mark exact duplicate damage."""
    for decision in merges:
        keep, drop = decision["keep"], decision["drop"]
        winner, loser = f"parts/{keep}.json", f"parts/{drop}.json"
        lookup = {}
        for fid, original in sorted(damage.items(), key=lambda item:item[1]["part"]!=winner):
            if original["part"] not in (winner, loser):
                continue
            new = dict(original)
            if original["part"] == loser:
                new.update(part=winner, reviewed_part=True, previous_part=loser)
                new.pop("provisional",None)
            signature = (original["label"],tuple(map(tuple,original["segment"])))
            prior = lookup.setdefault(signature, fid)
            if prior != fid:
                new["duplicate_of"] = prior
            if new != original:
                updates[fid] = [updates[fid][0] if fid in updates else original, new]
                damage[fid] = new
        original = parts[loser]
        parts[loser] = dict(original, merged_into=winner, merge_reason=decision["reason"])
        updates[drop] = [original, parts[loser]]



def part_outlines(parts, size):
    """A car has a single bumper at each end, even when saved as several masks."""
    outlines = {ref: mask(row["segment"], size) for ref, row in parts.items() if row["segment"]}
    names = {ref: base_part(parts[ref]["label"]) for ref in outlines}
    canonical = {ref: ref for ref in parts}
    for ref,row in parts.items():
        if "merged_into" not in row:
            continue
        target = row["merged_into"]
        if (target not in outlines or target == ref or "merged_into" in parts[target]
                or not compatible_panels(row["label"], parts[target]["label"])
                or not same_region(outlines[ref],outlines[target])):
            raise ValueError("Invalid saved part alias")
        canonical[ref] = target
        outlines.pop(ref)
    merged, corrected = {}, set()
    for label, neighbors in BUMPER_NEIGHBORS.items():
        refs = [ref for ref in outlines if names[ref] == label]
        if len(refs) < 2:
            continue
        clean = {}
        for ref in refs:
            original = outlines[ref]
            outline = original.copy()
            for other, panel in outlines.items():
                if names[other] not in neighbors:
                    continue
                if 10 * np.count_nonzero(original & panel) >= 9 * min(original.sum(), panel.sum()):
                    outline &= ~panel
                    corrected.add(ref)
            clean[ref] = outline
        owner = max(refs, key=lambda ref: (int(clean[ref].sum()), ref))
        combined = np.logical_or.reduce(list(clean.values()))
        if not combined.any():
            combined = np.logical_or.reduce([outlines[ref] for ref in refs])
            corrected.difference_update(refs)
        merged[owner] = combined
        for ref in refs:
            canonical[ref] = owner
    panels = {ref: outline for ref, outline in outlines.items() if canonical[ref] == ref}
    panels.update(merged)
    return canonical, panels, {canonical[ref] for ref in corrected}


def matching_bumper(region, panels, parts):
    """Suggest an existing bumper only when the vacancy mostly overlaps it."""
    area = int(region.sum())
    shares = {ref: np.count_nonzero(region & outline) / area for ref, outline in panels.items()}
    matches = [ref for ref, share in shares.items()
               if base_part(parts[ref]["label"]) in BUMPER_NEIGHBORS and share >= .50]
    if len(matches) == 1 and all(share < .15 for ref, share in shares.items() if ref != matches[0]):
        return matches[0]
    return None


def dislocation_candidates(region, panels, parts):
    """Only nearby, visible panel IDs, using Serein's resolution-scaled seam distance."""
    from scipy.ndimage import distance_transform_edt

    radius = max(2, round(24 * np.sqrt(region.size / (1024 * 768))))
    x, y, right, bottom = Image.fromarray(region).getbbox()
    window = np.s_[max(0, y-radius):bottom+radius, max(0, x-radius):right+radius]
    distance = distance_transform_edt(~region[window])
    result = {}
    for ref, panel in panels.items():
        name = base_part(parts[ref]["label"])
        if name not in PARTS or name.endswith(("wheel", "windshield")):
            continue
        local = panel[window]
        if not local.any():
            continue
        gap = float(distance[local].min())
        if gap <= radius:
            result[Path(ref).stem] = dict(label=parts[ref]["label"], gap_px=round(gap, 1),
                                           box_xyxy=list(Image.fromarray(panel).getbbox()))
    return result


def prepare(image, parts, damage, *, full_area_percent=None):
    data, overlay, _ = prepare_with_panels(image, parts, damage, full_area_percent=full_area_percent)
    return data, overlay


def prepare_with_panels(image, parts, damage, *, full_area_percent=None):
    cutoff = area_cutoff(full_area_percent)
    canonical, panels, corrected = part_outlines(parts, image.size)
    groups, targets, direct, unknown = {}, [], [], []
    regions, vacancies, provisional = {}, {}, {}
    overlay = image.copy()
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(14, image.width // 52))
    for fid, row in damage.items():
        if row.get("duplicate_of"):
            other = damage.get(row["duplicate_of"])
            if (other and not other.get("duplicate_of") and other["part"] == row["part"]
                    and other["label"] == row["label"] and other["segment"] == row["segment"]):
                continue
        label, ref = row["label"], row["part"]
        missing = label == "missing part"
        if ref is not None and ref not in parts:
            raise ValueError("Missing part file " + str(ref))
        owner = canonical.get(ref)
        if not missing and owner is None:
            unknown.append({"id": fid, "label": label})
            continue
        region = mask(row["segment"], image.size)
        regions[fid] = region
        if not missing and row.get("provisional") and owner in panels:
            options = {}
            for pid in row["provisional"]:
                ref_path = canonical.get(f"parts/{pid}.json")
                if ref_path in panels:
                    panel = panels[ref_path]
                    options[Path(ref_path).stem] = dict(
                        label=parts[ref_path]["label"], box_xyxy=list(Image.fromarray(panel).getbbox()),
                        overlap_pct=round(100 * int((region & panel).sum()) / int(region.sum()), 2))
            if Path(owner).stem in options:
                provisional[fid] = dict(current=Path(owner).stem, damage=label, candidates=options)
        color = "#00edff" if missing else "#ff8215"
        overlay.paste(color, (0, 0, *image.size), Image.fromarray(region.astype("uint8") * 128))
        x, y, right, bottom = Image.fromarray(region).getbbox()
        draw = ImageDraw.Draw(overlay)
        draw.rectangle((x, y, right-1, bottom-1), outline=color, width=2)
        draw.text((min(x, max(0, image.width-100)), max(0, y-font.size-6)), fid,
                  font=font, fill=color, stroke_fill="black", stroke_width=2)
        if missing:
            vacancies[fid] = matching_bumper(region, panels, parts)
        elif owner not in panels or (fid not in provisional and not row.get("reviewed_part") and owner in corrected and label != "dislocation"
                                    and 100 * np.count_nonzero(panels[owner] & region) < 15 * region.sum()):
            unknown.append({"id": fid, "label": label})
        else:
            groups.setdefault(owner, {})[fid] = label

    for fid, owner in vacancies.items():
        if owner:
            groups.setdefault(owner, {})[fid] = "missing part"
        else:
            targets.append(dict(id=fid, label="missing part", findings={fid:"missing part"},
                                coverage_pct=None, damage_count=1,
                                dislocation_candidates=dislocation_candidates(regions[fid], panels, parts)))

    for ref, findings in groups.items():
        panel = panels[ref]
        union = np.zeros_like(panel)
        seen = set()
        unique = {}
        for fid, label in findings.items():
            signature = (label, tuple(tuple(span) for span in damage[fid]["segment"]))
            if signature in seen:
                continue
            seen.add(signature)
            unique[fid] = label
            if label != "missing part":
                union |= regions[fid]
        affected, visible = int((panel & union).sum()), int(panel.sum())
        label = parts[ref]["label"]
        item = dict(id=Path(ref).stem, label=label, findings=unique,
                    coverage_pct=round(100 * affected / visible, 2),
                    damage_count=len(unique), affected_pixels=affected, visible_pixels=visible,
                    full_area_points=100 * affected >= cutoff * visible)
        aliases = [Path(alias).stem for alias, owner in canonical.items() if owner == ref]
        if len(aliases) > 1:
            item["part_ids"] = aliases
        candidates = [fid for fid in unique if unique[fid] == "missing part"]
        if candidates:
            item["missing_candidates"] = candidates
        (direct if automatic(label) else targets).append(item)
    data = dict(targets=targets, automatic=direct, unresolved=unknown, full_area_percent=float(cutoff),
                visible_parts={Path(k).stem: parts[k]["label"] for k in panels},
                allowed_missing=sorted(set(PARTS) | {base_part(p["label"]) for p in parts.values()}))
    for item in targets:
        if item["label"] == "missing part":
            saved = damage[item["id"]].get("missing_parts", [])
            if saved and isinstance(saved, list) and all(n in data["allowed_missing"] for n in saved):
                item["missing_parts"] = list(dict.fromkeys(saved))
    if provisional:
        data["provisional"] = provisional
    conflicts = conflict_options(parts, panels, canonical, groups, damage, regions, cutoff, overlay, font)
    if conflicts:
        data["conflicts"] = conflicts
    resolved = {Path(k).stem:Path(row["merged_into"]).stem for k,row in parts.items() if "merged_into" in row}
    if resolved:
        data["merged_panels"] = resolved
    # Keep the original photo clean. Only label affected panels and correction candidates.
    ids = {t["id"] for t in targets + direct}
    ids.update(pid for pair in conflicts for pid in pair["ids"])
    ids.update(pid for item in provisional.values() for pid in item["candidates"])
    ids.update(pid for t in targets for pid in t.get("dislocation_candidates", {}))
    boxes = outline_panels(overlay, panels, ids, font)
    if boxes:
        data["panel_boxes"] = boxes
    if boxes or conflicts or provisional or any(t.get("dislocation_candidates") for t in targets):
        data["frame_wh"] = list(image.size)
    return data, overlay, panels


VIEWS = ("front", "front-left", "left", "rear-left", "rear", "rear-right", "right", "front-right", "unknown")
PAIRED = {"front door", "rear door", "front fender", "rear quarter panel", "rocker panel",
          "front wheel", "rear wheel", "side mirror", "pillar", "front side window",
          "rear side window", "headlight", "tail light", "fog lamp"}
VISIBILITY = {"quarter": 25, "half": 50, "full": 100}
ELEVATIONS = ("above", "level", "below", "unknown")


def attach_context(data, source, view=None):
    """Read only the exact archived inspection. MinIO-only callers can supply a view."""
    import sqlite3
    from contextlib import closing
    context = {}
    archive = re.search(r"(\d{4}/\d{2}/\d{2}/([0-9a-f]{32}))/?$", source)
    db = HERE.parent / "data/serein.sqlite3"
    if archive and db.is_file():
        try:
            with closing(sqlite3.connect(db.as_uri()+"?mode=ro", uri=True, timeout=.2)) as conn:
                row = conn.execute(
                    "SELECT json_extract(baseline_json,'$.view'), "
                    "json_extract(snapshot_json,'$.local.findings') "
                    "FROM review_v3_inspection JOIN review_v3_archive USING(inspection_id) "
                    "WHERE inspection_id=? AND manifest_key=?",
                    (archive[2], archive[1]+"/image.png")).fetchone()
            if row:
                view = view or row[0]
                ratings = {f["id"]:(f["damage_type"], f["damage_confidence"])
                           for f in json.loads(row[1] or "[]")}
                levels = {}
                for part in data["targets"] + data["automatic"]:
                    for fid, label in part["findings"].items():
                        name, rating = ratings.get(fid.split("-")[0], (None, None))
                        if name == label and rating in ("low", "medium", "high"):
                            levels[fid] = rating
                if levels:
                    context["damage_confidence"] = levels
        except (sqlite3.Error, OSError, ValueError, KeyError, TypeError):
            pass  # Optional metadata. The image and masks are the primary evidence.
    context["view_hint"] = view if view in VIEWS else "unknown"
    data["context"] = context


def outline_panels(overlay, panels, ids, font):
    """Identify the actual saved panel masks on the existing second image."""
    from PIL import ImageChops, ImageFilter
    from scipy.ndimage import distance_transform_edt
    boxes = {}
    draw = ImageDraw.Draw(overlay)
    for ref, panel in panels.items():
        pid = Path(ref).stem
        if pid not in ids:
            continue
        box = Image.fromarray(panel).getbbox()
        x, y, r, b = box
        boxes[pid] = list(box)
        roi = panel[y:b, x:r]
        shape = Image.fromarray(np.pad(roi.astype("uint8")*255, 1))
        edge = ImageChops.subtract(shape, shape.filter(ImageFilter.MinFilter(3)))
        overlay.paste("#74ff9a", box, edge.crop((1, 1, r-x+1, b-y+1)))
        # Use an interior point. The box center may be on glass or in a wheel arch.
        step = max(1, max(roi.shape)//160)
        grid = roi[::step, ::step]
        if not grid.any():
            grid, step = roi, 1
        distance = distance_transform_edt(np.pad(grid, 1))[1:-1,1:-1]
        iy, ix = np.unravel_index(distance.argmax(), grid.shape)
        cx = min(max(x+int(ix)*step, font.size), max(0, overlay.width-font.size))
        cy = min(max(y+int(iy)*step, font.size), max(0, overlay.height-font.size))
        draw.text((cx, cy),pid,font=font,anchor="mm",fill="#74ff9a",stroke_fill="black",stroke_width=2)
    return boxes


def photo_schema(data):
    def choice(values):
        return dict(type="string", enum=list(values))
    part = obj(dict(id=choice(sorted(data["panel_boxes"])), name=choice(["unchanged", *PARTS]),
                    side=choice(["left","right","unknown"]), visible=choice([*VISIBILITY, "unknown"]),
                    evidence=dict(type="string")))
    return obj(dict(view=choice(VIEWS), elevation=choice(ELEVATIONS),
                    parts=dict(type="array",items=part)))


def parse_review(data, answer):
    review = answer.get("photo_review")
    if review is None:
        return {}, {}  # Older saved responses and providers without structured output.
    if (not isinstance(review, dict) or review.get("view") not in VIEWS
            or review.get("elevation") not in ELEVATIONS or not isinstance(review.get("parts"),list)):
        raise ValueError("Invalid photo review")
    checked = {}
    for item in review["parts"]:
        pid = item.get("id") if isinstance(item,dict) else None
        if (not isinstance(pid, str) or pid not in data.get("panel_boxes", {}) or pid in checked
                or item.get("name") not in [*PARTS, "unchanged"]
                or item.get("side") not in ("left", "right", "unknown")
                or item.get("visible") not in [*VISIBILITY, "unknown"]
                or not isinstance(item.get("evidence"), str)):
            raise ValueError("Invalid photo part review")
        checked[pid] = item
    for pid in data.get("panel_boxes", {}):
        checked.setdefault(pid, dict(name="unchanged", side="unknown", visible="unknown", evidence=""))
    return dict(view=review["view"], elevation=review["elevation"],
                view_hint=data.get("context",{}).get("view_hint","unknown")), checked


def review_part(target, check, cutoff):
    """Refine a report by ID without relabeling segmentation evidence or moving a mask."""
    if not check:
        return target
    raw = target["label"]
    base = base_part(raw)
    name = base if check["name"] == "unchanged" else check["name"]
    evidence = check["evidence"].strip()
    side = check["side"]
    compatible = (name == base or compatible_panels(base, name)
                  or {base,name} == {"front windshield","rear windshield"})
    if (name != base and name in {"headlight","front windshield","rear windshield"}
            and "dent" in target["findings"].values()):
        compatible = False
    if not compatible or not evidence or name not in PAIRED:
        side = "unknown"
    label = (side+" " if side != "unknown" else "") + name
    if not compatible or not evidence:
        label = raw
    reviewed = dict(target, label=label, detected_label=raw, side=side,
                    visual_evidence=evidence if compatible else "",
                    visible_fraction=check["visible"])
    if not evidence:
        reviewed["identity_warning"] = "Part name not verified visually."
    elif not compatible:
        reviewed["identity_warning"] = "Incompatible correction. Original part retained."
    # This flag only controls the automatic 60. The VLM awards the area points below it.
    if target.get("visible_pixels") and not automatic(raw):
        percent = VISIBILITY.get(check["visible"])
        reviewed["full_area_points"] = False
        if percent:
            scaled = Decimal(target["affected_pixels"]) * percent
            reviewed.update(estimated_coverage_pct=round(float(scaled / target["visible_pixels"]), 2),
                            full_area_points=scaled >= area_cutoff(cutoff)*target["visible_pixels"])
    return reviewed


def finish_review(report, data, camera):
    if camera:
        report["photo_review"] = camera
    ratings = data.get("context", {}).get("damage_confidence", {})
    for rec in report["recommendations"]:
        levels = {fid:ratings[fid] for fid in rec["findings"] if fid in ratings}
        if levels:
            rec["damage_confidence"] = levels
    return report


def mask_spans(outline):
    borders = np.diff(np.pad(outline, ((0, 0), (1, 1))).astype(np.int8), axis=1)
    starts = np.argwhere(borders == 1)
    return np.column_stack((starts, np.where(borders == -1)[1])).tolist()


def area_points(target, points):
    # Compare integer pixel counts before rounding the displayed percentage.
    if target.get("full_area_points"):
        return dict(points, area=LIMITS["area"])
    return points


def cached_report(path, data=None):
    """Keep original reports on disk and flag ambiguous historical bumper scores."""
    report = json.loads(path.read_text())
    if data is None:
        return report
    apply_saved_missing(data, report)
    current = {base_part(t["label"]): t for t in data["targets"]
               if base_part(t["label"]) in BUMPER_NEIGHBORS}
    grouped = {}
    for row in report["recommendations"]:
        name = base_part(row.get("detected_label", row["label"]))
        if name in BUMPER_NEIGHBORS:
            grouped.setdefault(name, []).append(row)
    rows = []
    shown = set()
    needs_rescore = False
    for row in report["recommendations"]:
        name = base_part(row.get("detected_label", row["label"]))
        if len(grouped.get(name, ())) < 2:
            rows.append(row)
        elif name not in shown:
            target = current.get(name)
            if target is None:
                findings = {fid: label for old in grouped[name] for fid, label in old.get("findings", {}).items()}
                target = dict(row, findings=findings, damage_count=len(findings), coverage_pct=None)
            rows.append(dict(target, action="review", points=None, total=None,
                             reason="The earlier report scored this bumper more than once. Run again for one combined score."))
            needs_rescore = True
            shown.add(name)
    if needs_rescore:
        report.update(recommendations=rows, needs_rescore=True)
    return report


def resolve_dislocations(data, rows):
    """Reinterpret a standalone vacancy only. Copy targets so retries keep the original evidence."""
    targets = {t["id"]: t for t in data["targets"]}
    automatic_parts = {t["id"]: t for t in data["automatic"]}
    answers = {row["id"]: row for row in rows}
    if len(answers) != len(rows) or answers.keys() != targets.keys():
        raise ValueError("Duplicate or unexpected target")

    # Resolve in request order even when a provider returns the rows out of order.
    for fid in list(targets):
        row = answers[fid]
        pid = row.get("dislocated_part_id")
        if row["label"] != "dislocation":
            if pid is not None:
                raise ValueError(f"Part ID is only valid for dislocation for {diagnostics.target_id(row['id'])}")
            continue
        source = targets[fid]
        if source["label"] != "missing part":
            raise ValueError(f"Only a missing-part candidate can be reinterpreted for {diagnostics.target_id(row['id'])}")
        candidates = source.get("dislocation_candidates", {})
        if (not isinstance(pid, str) or pid not in candidates or pid not in data["visible_parts"]
                or not isinstance(row.get("reason"), str) or not row["reason"].strip()):
            answers[fid] = dict(id=fid, label="unknown", points=None,
                                reason="No supported displaced part. Review the marked area.")
            continue

        label = data["visible_parts"][pid]
        del targets[fid], answers[fid]
        group = automatic_parts if automatic(label) else targets
        existing = group.get(pid)
        if existing is None:
            existing = dict(id=pid, label=label, findings={}, coverage_pct=None)
            if group is targets:
                answers[pid] = dict(row, id=pid, label=label)
        findings = {**existing["findings"], fid: "dislocation"}
        # Keep the original vacancy mask for display. A gap is not damaged panel area.
        reasons = {**existing.get("dislocations_from_missing", {}), fid: row["reason"]}
        group[pid] = dict(existing, findings=findings, damage_count=len(findings),
                          dislocations_from_missing=reasons)
    return targets, list(automatic_parts.values()), list(answers.values())


def scoring_rows(data, rows):
    """Ignore a single exact echo of each already automatic replacement."""
    if not isinstance(rows, list):
        raise ValueError("Incomplete Luna response")
    direct = {t["id"]: t["label"] for t in data["automatic"]}
    kept = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise ValueError("Invalid scoring row")
        pid = row["id"]
        if (pid in direct and row.get("label") == direct[pid]
                and "points" in row and row["points"] is None
                and row.get("dislocated_part_id") is None):
            del direct[pid]
            continue
        kept.append(row)
    return kept


def apply_saved_missing(data, report):
    by_id = {t["id"]:t["missing_parts"] for t in data["targets"]
             if t["label"] == "missing part" and t.get("missing_parts")}
    for row in report["recommendations"]:
        if row["id"] in by_id and (row["label"] in ("unknown","missing part")
                                   or row.get("missing_parts") != by_id[row["id"]]):
            names = by_id[row["id"]]
            row.setdefault("missing_by_finding", {})[row["id"]] = names
            row.update(label=names[0], missing_parts=names, action="replace",
                       reason="Previously identified missing components in MinIO. No part mask.")
    return report


def missing_updates(source, data, rows, report):
    """Write names only on verified standalone vacancies. Keep the original F mask."""
    targets = {t["id"]:t for t in data["targets"] if t["label"] == "missing part"}
    named = {}
    for row in rows:
        fid, label = row["id"], row["label"]
        extra = row.get("additional_missing", [])
        if not isinstance(extra,list) or any(x not in data["allowed_missing"] for x in extra):
            raise ValueError("Invalid additional missing component")
        if fid not in targets or label in ("unknown","dislocation"):
            if extra:
                raise ValueError("Additional components require a confirmed vacancy")
            continue
        if label not in data["allowed_missing"]:
            raise ValueError("Invalid missing component")
        names = list(dict.fromkeys([label]+extra))
        named[fid] = names
        for rec in report["recommendations"]:
            if fid in rec["findings"]:
                rec.setdefault("missing_by_finding", {})[fid] = names
                if rec["id"] == fid:
                    rec["missing_parts"] = names
    if not named:
        return {}
    _, image, parts, damage = load_archive(source)
    current,_ = prepare(image,parts,damage,full_area_percent=data["full_area_percent"])
    originals = {t["id"]:t for t in current["targets"]}
    updates = {}
    for fid,names in named.items():
        old = damage[fid]
        if old["label"] != "missing part" or originals.get(fid) != targets[fid]:
            raise ValueError("Missing finding changed since the preview")
        if old.get("missing_parts") != names:
            updates[fid] = [old, dict(old, missing_parts=names)]
    return updates


def decide(data, rows, *, replace_threshold=45, checks=None):
    checks = checks or {}
    cutoff = data.get("full_area_percent")
    def refine(target):
        return review_part(target, checks.get(target["id"]), cutoff)

    rows = scoring_rows(data, rows)
    if not isinstance(rows, list) or len(rows) != len(data["targets"]):
        raise ValueError("Incomplete Luna response")
    expected, direct, rows = resolve_dislocations(data, rows)
    result = [dict(refine(t), points=None, total=None, action="replace", reason="Lamp or windshield rule")
              for t in direct]
    bumper_targets = {base_part(t["label"]): t["id"] for t in expected.values()
                      if base_part(t["label"]) in BUMPER_NEIGHBORS}
    same_bumper = {}
    for row in rows:
        target = expected.pop(row["id"], None)
        if target is None:
            raise ValueError("Duplicate or unexpected target")
        label, points = row["label"], row["points"]
        missing = target["label"] == "missing part"
        if missing:
            allowed = data["allowed_missing"] + ["unknown"]
        else:
            target = refine(target)
            allowed = [target["label"], target.get("detected_label", target["label"])]
        if label not in allowed:
            raise ValueError(f"Invalid component name for {diagnostics.target_id(row['id'])}")
        if not missing:
            label = target["label"]
        name = base_part(label)
        if missing and name in BUMPER_NEIGHBORS:
            same_bumper.setdefault(name, []).append(dict(target, label=label, points=points, reason=row["reason"]))
            if name in bumper_targets:
                continue
        total = None
        if automatic(label) or label == "unknown":
            if points is not None:
                raise ValueError(f"Expected no score for this target for {diagnostics.target_id(row['id'])}")
            action = "review" if label == "unknown" else "replace"
        else:
            if not isinstance(points, dict) or points.keys() != LIMITS.keys() or any(
                type(points[k]) is not int or not 0 <= points[k] <= limit for k, limit in LIMITS.items()
            ):
                raise ValueError(f"Invalid score for {diagnostics.target_id(row['id'])}")
            if points["dislocation"] and "dislocation" not in target["findings"].values():
                raise ValueError(f"No dislocation evidence for {diagnostics.target_id(row['id'])}")
            points = area_points(target, points)
            total = sum(points.values())
            action = "replace" if total > replace_threshold else "repair"
        result.append(dict(target, label=label, points=points, total=total, action=action, reason=row["reason"]))
    for name, duplicates in same_bumper.items():
        # A visual rename must not turn two distinct archived IDs into a merge.
        findings = [r for r in result if base_part(r.get("detected_label", r["label"])) == name]
        winner = next((r for r in findings if r["id"] == bumper_targets.get(name)), None)
        if winner is None:
            winner = max(findings, key=lambda r: r["total"])
        for row in duplicates:
            winner["findings"].update(row["findings"])
        winner["damage_count"] = len(winner["findings"])
        result = [r for r in result if r not in findings or r is winner]
    return result


def obj(fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


PROVIDERS = {
    "openai": ("https://api.openai.com/v1/responses", "OPENAI_API_KEY", "openai.key", "medium"),
    "gapgpt": ("https://api.gapgpt.app/v1/responses", "GAPGPT_API_KEY", "gapgpt.key", "medium"),
    "avalai": ("https://api.avalai.ir/v1/chat/completions", "AVALAI_API_KEY", "avalai.key", None),
}


def provider(name=None):
    name = name or os.environ.get("SEREIN_ASSESSMENT_PROVIDER", "openai")
    if name not in PROVIDERS:
        raise ValueError("Unsupported assessment provider")
    return name


def provider_key(route=None):
    _, variable, filename, _ = PROVIDERS[provider(route)]
    if key := os.getenv(variable):
        return key
    keyfile = CONFIG / filename
    if keyfile.stat().st_mode & 0o077:
        raise PermissionError("Unsafe provider key permissions")
    return keyfile.read_text().strip()


def area_guidance():
    return next(line for line in (HERE/"prompt.txt").read_text().splitlines() if line.startswith("- area "))


def request_body(data, images, *, route=None, max_output_tokens=None, identity_only=False):
    string = {"type": "string"}
    points = obj({k: dict(type="integer", minimum=0, maximum=v) for k,v in LIMITS.items()})
    choices = sorted({pid for t in data["targets"] for pid in t.get("dislocation_candidates", {})})
    fields = dict(id=string, label=string, reason=string, points={"anyOf": [points, {"type":"null"}]})
    if choices:
        fields["dislocated_part_id"] = {"anyOf": [dict(type="string", enum=choices), {"type":"null"}]}
    if any(t["label"] == "missing part" for t in data["targets"]):
        fields["additional_missing"] = dict(type="array", items=dict(type="string", enum=data["allowed_missing"]))
    row = obj(fields)
    fields = {"rows":dict(type="array", items=row)}
    if data.get("provisional"):
        move = obj(dict(finding_id=string, part_id=string, reason=string))
        fields["moves"] = dict(type="array", items=move)
    if data.get("conflicts"):
        ids = sorted({pid for pair in data["conflicts"] for pid in pair["ids"]})
        panel = dict(type="string",enum=ids)
        fields["merges"] = dict(type="array",items=obj(dict(keep=panel,drop=panel,reason=string)))
    if data.get("panel_boxes"):
        fields["photo_review"] = photo_schema(data)
    schema = obj(fields)
    content = [dict(type="input_text", text=json.dumps(data))]
    for image in images:
        image = image.copy()
        image.thumbnail((1024, 1024))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=87)
        url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        content.append(dict(type="input_image", image_url=url, detail="high"))
    effort = PROVIDERS[provider(route)][3]
    budget_base = 960 + 70 * (len(data["targets"]) + len(data["automatic"]))
    if max_output_tokens is None:
        max_output_tokens = min(4800, budget_base + len(data["targets"]) * 140)
    if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= 128_000:
        raise ValueError("Output token limit must be an integer from 1 to 128,000")
    instructions = (HERE/"prompt.txt").read_text()
    if identity_only:
        # Keep common photo and vacancy instructions, omit the combined scoring workflow.
        instructions = instructions.split("[[scoring]]")[0]
    instructions = instructions.replace("[[scoring]]", "")
    if "photo_review" not in fields:
        instructions = re.sub(r"(?m)^PHOTO REVIEW.*\n\n", "", instructions)
    if "additional_missing" in row["properties"]:
        instructions += ("\nFor each standalone missing F inspect the entire cyan opening. Use allowed_missing only. "
                         "Return one row per F. Put the clearest absent component in label and any OTHER "
                         "independently visible absences in additional_missing. These are simultaneous absences, "
                         "never guesses or alternatives. Exposed supports can be labeled as the absent cover. "
                         "Check the original photo. Do not list present or displaced parts. "
                         "Use [] on all other rows, including unknown and dislocation. Do not create part IDs or masks.")
    if data["automatic"]:
        instructions += "\nOmit automatic IDs from rows entirely, even with null points: " + ", ".join(
            t["id"] for t in data["automatic"])
    if not data.get("conflicts"):
        instructions = re.sub(r"(?m)^0\. BEFORE scoring,.*\n\n", "", instructions)
    return dict(model="gemini-2.5-flash-lite" if provider(route) == "avalai" else MODEL,
                store=False, tools=[], reasoning={"effort":effort},
                instructions=instructions, input=[dict(role="user", content=content)],
                max_output_tokens=max_output_tokens,
                text={"format":dict(type="json_schema", name="assessment", strict=True, schema=schema)})


def chat_body(body):
    items = []
    for item in body["input"][0]["content"]:
        if item["type"] == "input_text":
            items.append(dict(type="text", text=item["text"]))
        else:
            items.append(dict(type="image_url", image_url={"url": item["image_url"]}))
    schema = body["text"]["format"]
    return dict(
        model=body["model"],
        messages=[dict(role="system", content=body["instructions"]), dict(role="user", content=items)],
        max_tokens=body["max_output_tokens"],
        response_format=dict(type="json_schema", json_schema={k:v for k,v in schema.items() if k != "type"}),
    )


def assessment_response(body, route):
    if route != "avalai":
        return body
    choices = body.get("choices") or []
    choice = choices[0] if choices else {}
    content = (choice.get("message") or {}).get("content")
    status = "completed" if choice.get("finish_reason") == "stop" and isinstance(content, str) and content.strip() else "incomplete"
    usage = body.get("usage")
    if usage:
        usage = dict(usage, input_tokens=usage.get("prompt_tokens"), output_tokens=usage.get("completion_tokens"))
    return dict(id=body.get("id"), model=body.get("model"), status=status, usage=usage,
                incomplete_details={"reason":"max_output_tokens"} if choice.get("finish_reason")=="length" else None,
                output=[dict(type="message", content=[dict(type="output_text", text=content)])])


def submit(body, key, request_id, *, route=None):
    import httpx
    route = provider(route)
    payload = chat_body(body) if route == "avalai" else body
    context = ssl.create_default_context()
    context.maximum_version = ssl.TLSVersion.TLSv1_2
    with httpx.Client(transport=httpx.HTTPTransport(verify=context, retries=0),
                      timeout=httpx.Timeout(45, connect=8), follow_redirects=False) as client:
        response = client.post(PROVIDERS[route][0], json=payload,
                               headers={"Authorization":"Bearer " + key, "X-Client-Request-Id":request_id})
        response.raise_for_status()
        return assessment_response(response.json(), route)


def revised_targets(source, data, moves, merges=()):
    """Accept an existing neighbor only for a provisional finding in this preview."""
    approved_pairs(data, merges)
    selections = {}
    for move in moves:
        fid, pid = move["finding_id"], move["part_id"]
        info = data.get("provisional", {}).get(fid)
        if (not info or fid in selections or pid not in info["candidates"]
                or not isinstance(move.get("reason"), str) or not move["reason"].strip()):
            raise ValueError("Unexpected or unsupported part correction")
        selections[fid] = pid
    _, image, parts, damage = load_archive(source)
    current, _ = prepare(image, parts, damage, full_area_percent=data["full_area_percent"])
    if current != {k:v for k,v in data.items() if k != "context"}:
        raise ValueError("Archive changed since the preview")
    updates = {}
    canonical, _, _ = part_outlines(parts, image.size)
    for fid, pid in selections.items():
        if pid == data["provisional"][fid]["current"]:
            continue
        original = damage[fid]
        # The assessment combines duplicate bumper IDs for scoring. Persist an
        # actual candidate mask from this finding, even for a combined bumper.
        actual = next(q for q in original["provisional"]
                      if canonical.get(f"parts/{q}.json") == f"parts/{pid}.json")
        new = dict(original, part=f"parts/{actual}.json", reviewed_part=True)
        new.pop("provisional")
        updates[fid] = [original, new]
        damage[fid] = new
    merge_records(parts, damage, merges, updates)
    revised, _ = prepare(image, parts, damage, full_area_percent=data["full_area_percent"])
    if "context" in data:
        revised["context"] = data["context"]
    return revised, updates


def save_corrections(folder, source, updates, report):
    # Preserve the validated response before any writes. Interrupted uploads resume
    # under the per-inspection file lock without sending a second provider request.
    temp = folder / (uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(dict(source=source, updates=updates, report=report)))
    temp.replace(folder / "pending-links.json")
    finish_corrections(folder, source)


def finish_corrections(folder, source):
    pending = folder / "pending-links.json"
    job = json.loads(pending.read_text())
    if job["source"] != source:
        raise ValueError("Inspection mismatch")
    write_updates(source, job["updates"])
    temp = folder / (uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(job["report"], indent=2))
    temp.replace(folder / "result.json")
    pending.unlink()
    return job["report"]


def write_updates(source, updates):
    client, bucket, prefix = archive_client(source)
    for fid, (old, new) in updates.items():
        is_panel = bool(re.fullmatch(r"P[0-9]+", fid))
        if not is_panel and not re.fullmatch(r"F[0-9]+(?:-P[0-9]+)?", fid):
            raise ValueError("Invalid finding")
        key = prefix + ("parts/" if is_panel else "damage/") + fid + ".json"
        response = client.get_object(bucket, key)
        try:
            etag = response.headers["ETag"]
            current = json.loads(response.read())
        finally:
            response.close()
            response.release_conn()
        if current == new:
            continue
        if current != old:
            raise ValueError("Concurrent change to damage assignment")
        if not is_panel and old["label"] == "missing part" and new.get("missing_parts"):
            if new != dict(old, missing_parts=new["missing_parts"]):
                raise ValueError("Missing assignment must preserve evidence")
        else:
            client.stat_object(bucket, prefix + new["merged_into" if is_panel else "part"])
        content = json.dumps(new, ensure_ascii=False).encode()
        # minio-py put_object has no If-Match argument. Sign the conditional PUT
        # using the same SDK and reject concurrent edits rather than overwrite them.
        client._execute("PUT", bucket, key, body=content,
                        headers={"Content-Type":"application/json", "If-Match":etag,
                                 "Content-Length":str(len(content))})



def local_report(source, data, reason, receipt=None, *, replace_threshold=45):
    """Use union pixels and unique archived findings per part, without changing MinIO."""
    rows = []
    for t in data["targets"]:
        label = t["label"]
        count = len(t["findings"])
        points = None
        if label == "missing part":
            label = "unknown"
        else:
            cutoff = Decimal(str(data["full_area_percent"]))
            coverage = Decimal(100) * t["affected_pixels"] / t["visible_pixels"]
            area = min(60 if coverage >= cutoff else 59, int(60 * coverage / cutoff + Decimal("0.5")))
            points = dict(area=area, count=min(30, 10 * count),
                          dislocation=10 if "dislocation" in t["findings"].values() else 0)
        rows.append(dict(id=t["id"], label=label, points=points,
                         reason=f"Local fallback ({reason}). {count} unique damage mask(s). No visual review."))
    report = dict(reference=source+"image.png", recommendations=decide(data, rows, replace_threshold=replace_threshold),
                unresolved=data["unresolved"], receipt=receipt or {}, fallback=reason,
                full_area_percent=data["full_area_percent"], decision_source="local")
    return finish_review(apply_saved_missing(data, report), data, {})


class TokenLimit(ValueError):
    pass


def unavailable(exc):
    if isinstance(exc, TokenLimit):
        return "token_limit"
    if isinstance(exc, (httpx.TransportError, TimeoutError)):
        return "network"
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        if code in (401,403):
            return "credentials"
        if code in (402,429):
            return "quota_or_rate_limit"
        if code == 408 or code >= 500:
            return "provider"
        if code == 400 and any(k in exc.response.text.lower() for k in
                              ("context_length_exceeded", "max_output_tokens", "insufficient_quota")):
            return "token_limit"
    return None


def assess(folder, source, data, images, key, send=None, *, route=None,
           max_output_tokens=None, retry=False):
    try:
        with FileLock(folder / "assessment.lock", timeout=0, mode=0o600):
            return _assess(folder, source, data, images, key, send, route=route,
                           max_output_tokens=max_output_tokens, retry=retry)
    except LockTimeout:
        raise RuntimeError("An assessment is already running for this inspection.") from None


def _assess(folder, source, data, images, key, send, *, route, max_output_tokens, retry):
    path = folder / "result.json"
    if (folder / "pending-links.json").exists():
        return finish_corrections(folder, source)
    if path.exists() and not retry:
        return cached_report(path, data)
    rows, receipt, moves, merges = [], {}, [], []
    if data["targets"] or data["automatic"] or data.get("provisional") or data.get("conflicts"):
        if not key:
            if not path.exists():
                return _save_report(folder, source, local_report(source,data,"credentials"), {}, [], [])
            raise ValueError("Missing assessment provider key")
        route = provider(route)
        body = request_body(data, images, route=route, max_output_tokens=max_output_tokens)
        reservation = folder / "request.id"
        if retry and (reservation.exists() or path.exists()):
            archive = folder / "attempts" / uuid.uuid4().hex
            archive.mkdir(parents=True, mode=0o700)
            if path.exists():
                copyfile(path, archive / path.name)
            for name in ("receipt.json", "request.id", "failure.json"):
                previous = folder / name
                if previous.exists():
                    previous.replace(archive / name)
        request_id = str(uuid.uuid4())
        try:
            with (folder / "request.id").open("x") as lock:
                lock.write(request_id)
        except FileExistsError:
            raise RuntimeError("A previous request exists. Another paid call requires a confirmed rerun.") from None
        return _finish(folder, source, data, key, send, route, body, request_id)
    report = dict(reference=source+"image.png", recommendations=decide(data, rows),
                  unresolved=data["unresolved"], receipt=receipt)
    return _save_report(folder, source, report, {}, moves, merges)


def _finish(folder, source, data, key, send, route, body, request_id):
    start = monotonic()
    rows, receipt, text = [], {}, ""
    stage = "Contact provider"
    try:
        response = submit(body, key, request_id, route=route) if send is None else send(body, key, request_id)
        stage = "Check response"
        receipt = {k:response.get(k) for k in ("id","model","usage","status")}
        receipt.update(provider=route, reasoning_effort=body["reasoning"]["effort"],
                       max_output_tokens=body["max_output_tokens"], full_area_percent=data.get("full_area_percent"))
        (folder/"receipt.json").write_text(json.dumps(receipt, indent=2))
        text = "".join(c.get("text") or "" for m in response.get("output", []) if m["type"]=="message"
                       for c in m["content"] if c["type"]=="output_text")
        if response.get("status") == "incomplete" and (response.get("incomplete_details") or {}).get("reason") == "max_output_tokens":
            raise TokenLimit("Insufficient output tokens")
        if response.get("status") != "completed":
            raise ValueError("Incomplete response. No retry.")
        stage = "Parse JSON"
        answer = json.loads(text)
        stage = "Check response"
        rows = answer["rows"]
        moves = answer.get("moves", [])
        merges = answer.get("merges", [])
        if not isinstance(merges, list) or (data.get("conflicts") and "merges" not in answer):
            raise ValueError("Invalid panel decisions")
        if not isinstance(moves, list):
            raise ValueError("Invalid part corrections")
        camera, checks = parse_review(data, answer)
        original_data = data
        updates = {}
        if moves or merges:
            stage = "Apply part corrections"
            data, updates = revised_targets(source, data, moves, merges)
        stage = "Validate scores"
        report = dict(reference=source+"image.png", recommendations=decide(data, rows, checks=checks),
                      unresolved=data["unresolved"], receipt=receipt)
        finish_review(report, data, camera)
        updates.update(missing_updates(source, original_data, rows, report))
        stage = "Save report"
        return _save_report(folder, source, report, updates, moves, merges)
    except Exception as exc:
        reason = unavailable(exc) if stage in ("Contact provider", "Check response") else None
        if reason and not (folder/"result.json").exists():
            return _save_report(folder, source, local_report(source,data,reason,receipt), {}, [], [])
        diagnostics.record_failure(folder, stage, exc, route, body, receipt, data, rows, text, start, LIMITS)
        raise


def _save_report(folder, source, report, updates, moves, merges):
    path = folder / "result.json"
    if updates:
        report["moves"] = moves
        if merges:
            report["merges"] = merges
        save_corrections(folder, source, updates, report)
        return report
    temp = folder / (uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(report, indent=2))
    temp.replace(path)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path")
    parser.add_argument("--run", action="store_true", help="Send one paid photo assessment if needed")
    args = parser.parse_args()
    os.umask(0o077)
    source, image, parts, damage = load_archive(args.path)
    folder = HERE/"state"/source.rstrip("/").split("/")[-1]
    folder.mkdir(parents=True, exist_ok=True)
    data, overlay = prepare(image, parts, damage)
    attach_context(data, source)
    overlay.save(folder/"preview.jpg", quality=93)
    (folder/"evidence.json").write_text(json.dumps(data, indent=2))
    print(folder)
    if not args.run:
        print(json.dumps(data, indent=2))
        return
    key = provider_key() if (data["targets"] or data["automatic"] or data.get("provisional") or data.get("conflicts")) and not (folder/"result.json").exists() else None
    print(json.dumps(assess(folder, source, data, (image,overlay), key), indent=2))


if __name__ == "__main__":
    main()
