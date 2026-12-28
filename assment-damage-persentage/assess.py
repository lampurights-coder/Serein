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


def load_archive(path):
    from dotenv import dotenv_values
    from minio import Minio
    env = {**dotenv_values(CONFIG / "minio.env"), **os.environ}
    bucket = env["SEREIN_MINIO_BUCKET"]
    prefix = path.removeprefix("s3://" + bucket + "/").rstrip("/") + "/"
    if not re.fullmatch(r"[0-9]{4}/[0-9]{2}/[0-9]{2}/[0-9a-f]{32}/", prefix):
        raise ValueError("Use the full minio_path or YYYY/MM/DD/inspection_id")
    client = Minio(env["SEREIN_MINIO_ENDPOINT"], secure=False, region="us-east-1",
                   access_key=env["MINIO_ROOT_USER"], secret_key=env["MINIO_ROOT_PASSWORD"])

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


def part_outlines(parts, size):
    """A car has a single bumper at each end, even when saved as several masks."""
    outlines = {ref: mask(row["segment"], size) for ref, row in parts.items() if row["segment"]}
    names = {ref: base_part(parts[ref]["label"]) for ref in outlines}
    canonical = {ref: ref for ref in parts}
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
    regions, vacancies = {}, {}
    overlay = image.copy()
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(14, image.width // 52))
    for fid, row in damage.items():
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
        color = "#00edff" if missing else "#ff8215"
        overlay.paste(color, (0, 0, *image.size), Image.fromarray(region.astype("uint8") * 128))
        x, y, right, bottom = Image.fromarray(region).getbbox()
        draw = ImageDraw.Draw(overlay)
        draw.rectangle((x, y, right-1, bottom-1), outline=color, width=2)
        draw.text((min(x, max(0, image.width-100)), max(0, y-font.size-6)), fid,
                  font=font, fill=color, stroke_fill="black", stroke_width=2)
        if missing:
            vacancies[fid] = matching_bumper(region, panels, parts)
        elif owner not in panels or (owner in corrected and label != "dislocation"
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
    if any(t.get("dislocation_candidates") for t in targets):
        data["frame_wh"] = list(image.size)
    return data, overlay, panels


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
    current = {base_part(t["label"]): t for t in data["targets"]
               if base_part(t["label"]) in BUMPER_NEIGHBORS}
    grouped = {}
    for row in report["recommendations"]:
        name = base_part(row["label"])
        if name in BUMPER_NEIGHBORS:
            grouped.setdefault(name, []).append(row)
    rows = []
    shown = set()
    needs_rescore = False
    for row in report["recommendations"]:
        name = base_part(row["label"])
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
                raise ValueError("Part ID is only valid for dislocation")
            continue
        source = targets[fid]
        if source["label"] != "missing part":
            raise ValueError("Only a missing-part candidate can be reinterpreted")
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


def decide(data, rows):
    if not isinstance(rows, list) or len(rows) != len(data["targets"]):
        raise ValueError("Incomplete Luna response")
    expected, direct, rows = resolve_dislocations(data, rows)
    result = [dict(t, points=None, total=None, action="replace", reason="Lamp or windshield rule")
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
        if (missing and label not in data["allowed_missing"] + ["unknown"]) or (not missing and label != target["label"]):
            raise ValueError("Invalid component name")
        name = base_part(label)
        if missing and name in BUMPER_NEIGHBORS:
            same_bumper.setdefault(name, []).append(dict(target, label=label, points=points, reason=row["reason"]))
            if name in bumper_targets:
                continue
        total = None
        if automatic(label) or label == "unknown":
            if points is not None:
                raise ValueError("Expected no score for this target")
            action = "review" if label == "unknown" else "replace"
        else:
            if not isinstance(points, dict) or points.keys() != LIMITS.keys() or any(
                type(points[k]) is not int or not 0 <= points[k] <= limit for k, limit in LIMITS.items()
            ):
                raise ValueError("Invalid score")
            if points["dislocation"] and "dislocation" not in target["findings"].values():
                raise ValueError("No dislocation evidence")
            points = area_points(target, points)
            total = sum(points.values())
            action = "replace" if total > 45 else "repair"
        result.append(dict(target, label=label, points=points, total=total, action=action, reason=row["reason"]))
    for name, duplicates in same_bumper.items():
        findings = [r for r in result if base_part(r["label"]) == name]
        winner = next((r for r in findings if r["id"] == bumper_targets.get(name)), None)
        if winner is None:
            winner = max(findings, key=lambda r: r["total"])
        for row in duplicates:
            winner["findings"].update(row["findings"])
        winner["damage_count"] = len(winner["findings"])
        result = [r for r in result if base_part(r["label"]) != name or r is winner]
    return result


def obj(fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


PROVIDERS = {
    "openai": ("https://api.openai.com/v1/responses", "OPENAI_API_KEY", "openai.key", "low"),
    "gapgpt": ("https://api.gapgpt.app/v1/responses", "GAPGPT_API_KEY", "gapgpt.key", "low"),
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


def request_body(data, images, *, route=None, max_output_tokens=None):
    string = {"type": "string"}
    points = obj({k: dict(type="integer", minimum=0, maximum=v) for k,v in LIMITS.items()})
    choices = sorted({pid for t in data["targets"] for pid in t.get("dislocation_candidates", {})})
    fields = dict(id=string, label=string, reason=string, points={"anyOf": [points, {"type":"null"}]})
    if choices:
        fields["dislocated_part_id"] = {"anyOf": [dict(type="string", enum=choices), {"type":"null"}]}
    row = obj(fields)
    schema = obj({"rows":dict(type="array", items=row)})
    content = [dict(type="input_text", text=json.dumps(data))]
    for image in images:
        image = image.copy()
        image.thumbnail((1024, 1024))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=87)
        url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        content.append(dict(type="input_image", image_url=url, detail="high"))
    effort = PROVIDERS[provider(route)][3]
    budget_base = 960
    if max_output_tokens is None:
        max_output_tokens = min(4800, budget_base + len(data["targets"]) * 140)
    if type(max_output_tokens) is not int or not 1 <= max_output_tokens <= 128_000:
        raise ValueError("Output token limit must be an integer from 1 to 128,000")
    return dict(model="gemini-2.5-flash-lite" if provider(route) == "avalai" else MODEL,
                store=False, tools=[], reasoning={"effort":effort},
                instructions=(HERE/"prompt.txt").read_text(), input=[dict(role="user", content=content)],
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
    if path.exists() and not retry:
        return cached_report(path, data)
    rows, receipt = [], {}
    if data["targets"]:
        if not key:
            raise ValueError("Missing assessment provider key")
        route = provider(route)
        body = request_body(data, images, route=route, max_output_tokens=max_output_tokens)
        reservation = folder / "request.id"
        if retry and (reservation.exists() or path.exists()):
            archive = folder / "attempts" / uuid.uuid4().hex
            archive.mkdir(parents=True, mode=0o700)
            if path.exists():
                copyfile(path, archive / path.name)
            for name in ("receipt.json", "request.id"):
                previous = folder / name
                if previous.exists():
                    previous.replace(archive / name)
        request_id = str(uuid.uuid4())
        try:
            with (folder / "request.id").open("x") as lock:
                lock.write(request_id)
        except FileExistsError:
            raise RuntimeError("A previous request exists. Another paid call requires a confirmed rerun.") from None
        response = submit(body, key, request_id, route=route) if send is None else send(body, key, request_id)
        receipt = {k:response.get(k) for k in ("id","model","usage","status")}
        receipt.update(provider=route, reasoning_effort=body["reasoning"]["effort"],
                       max_output_tokens=body["max_output_tokens"], full_area_percent=data.get("full_area_percent"))
        (folder/"receipt.json").write_text(json.dumps(receipt, indent=2))
        if response.get("status") != "completed":
            raise ValueError("Incomplete response. No retry.")
        text = "".join(c["text"] for m in response["output"] if m["type"]=="message"
                       for c in m["content"] if c["type"]=="output_text")
        rows = json.loads(text)["rows"]
    report = dict(reference=source+"image.png", recommendations=decide(data, rows),
                  unresolved=data["unresolved"], receipt=receipt)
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
    overlay.save(folder/"preview.jpg", quality=93)
    (folder/"evidence.json").write_text(json.dumps(data, indent=2))
    print(folder)
    if not args.run:
        print(json.dumps(data, indent=2))
        return
    key = provider_key() if data["targets"] and not (folder/"result.json").exists() else None
    print(json.dumps(assess(folder, source, data, (image,overlay), key), indent=2))


if __name__ == "__main__":
    main()
