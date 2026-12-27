"""Read one Serein archive. A paid request requires --run."""
import argparse
import base64
import io
import json
import os
from pathlib import Path
import re
import ssl
import uuid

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
        elif re.fullmatch(r"damage/F[0-9]+\.json", key):
            damage[Path(key).stem] = json.loads(get(key))
    return "s3://" + bucket + "/" + prefix, image, parts, damage


def prepare(image, parts, damage):
    groups, targets, direct, unknown = {}, [], [], []
    overlay = image.copy()
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(14, image.width // 52))
    for fid, row in damage.items():
        label = row["label"]
        missing = label == "missing part"
        ref = row["part"]
        if not missing and ref is None:
            unknown.append({"id": fid, "label": label})
            continue
        region = mask(row["segment"], image.size)
        color = "#00edff" if missing else "#ff8215"
        overlay.paste(color, (0, 0, *image.size), Image.fromarray(region.astype("uint8") * 128))
        x, y, right, bottom = Image.fromarray(region).getbbox()
        draw = ImageDraw.Draw(overlay)
        draw.rectangle((x, y, right-1, bottom-1), outline=color, width=2)
        draw.text((min(x, max(0, image.width-80)), max(0, y-font.size-6)), fid,
                  font=font, fill=color, stroke_fill="black", stroke_width=2)
        if missing:
            targets.append(dict(id=fid, label=label, findings={fid: label}, coverage_pct=None))
        else:
            if ref not in parts:
                raise ValueError("Missing part file " + str(ref))
            groups.setdefault(ref, {})[fid] = label
    for ref, findings in groups.items():
        panel = mask(parts[ref]["segment"], image.size)
        union = np.zeros_like(panel)
        for fid in findings:
            union |= mask(damage[fid]["segment"], image.size)
        affected, visible = int((panel & union).sum()), int(panel.sum())
        pct = round(100 * affected / visible, 2)
        item = dict(id=Path(ref).stem, label=parts[ref]["label"], findings=findings, coverage_pct=pct,
                    full_area_points=8 * affected >= visible)
        (direct if automatic(item["label"]) else targets).append(item)
    data = dict(targets=targets, automatic=direct, unresolved=unknown,
                visible_parts={Path(k).stem: v["label"] for k,v in parts.items()},
                allowed_missing=sorted(set(PARTS) | {re.sub(r"^(left|right) ", "", p["label"]) for p in parts.values()}))
    return data, overlay


def area_points(target, points):
    # Compare integer pixel counts before rounding the displayed percentage.
    if target.get("full_area_points"):
        return dict(points, area=LIMITS["area"])
    return points


def cached_report(path, data):
    """Apply today's rule without rewriting the provider's saved result."""
    report = json.loads(path.read_text())
    targets = {t["id"]: t for t in data["targets"]}
    for item in report["recommendations"]:
        target = targets.get(item["id"])
        if target and item["points"] is not None and target.get("full_area_points"):
            item["points"] = area_points(target, item["points"])
            item["full_area_points"] = True
            item["total"] = sum(item["points"].values())
            item["action"] = "replace" if item["total"] > 60 else "repair"
        elif target and "full_area_points" in target:
            item["full_area_points"] = False
    return report


def decide(data, rows):
    expected = {t["id"]: t for t in data["targets"]}
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("Incomplete Luna response")
    result = [dict(t, points=None, total=None, action="replace", reason="Lamp or windshield rule")
              for t in data["automatic"]]
    for row in rows:
        target = expected.pop(row["id"], None)
        if target is None:
            raise ValueError("Duplicate or unexpected target")
        label, points = row["label"], row["points"]
        missing = target["label"] == "missing part"
        if (missing and label not in data["allowed_missing"] + ["unknown"]) or (not missing and label != target["label"]):
            raise ValueError("Invalid component name")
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
            action = "replace" if total > 60 else "repair"
        result.append(dict(target, label=label, points=points, total=total, action=action, reason=row["reason"]))
    return result


def obj(fields):
    return dict(type="object", properties=fields, required=list(fields), additionalProperties=False)


def request_body(data, images):
    string = {"type": "string"}
    points = obj({k: dict(type="integer", minimum=0, maximum=v) for k,v in LIMITS.items()})
    row = obj(dict(id=string, label=string, reason=string, points={"anyOf":[points, {"type":"null"}]}))
    schema = obj({"rows":dict(type="array", items=row)})
    content = [dict(type="input_text", text=json.dumps(data))]
    for image in images:
        image = image.copy()
        image.thumbnail((1024, 1024))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=87)
        url = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()
        content.append(dict(type="input_image", image_url=url, detail="high"))
    return dict(model=MODEL, store=False, tools=[], reasoning={"effort":"low"},
                instructions=(HERE/"prompt.txt").read_text(), input=[dict(role="user", content=content)],
                max_output_tokens=min(4800, 960 + len(data["targets"])*140),
                text={"format":dict(type="json_schema", name="assessment", strict=True, schema=schema)})


def submit(body, key, request_id):
    import httpx
    context = ssl.create_default_context()
    context.maximum_version = ssl.TLSVersion.TLSv1_2
    with httpx.Client(transport=httpx.HTTPTransport(verify=context, retries=0),
                      timeout=75, follow_redirects=False) as client:
        response = client.post("https://api.openai.com/v1/responses", json=body,
                               headers={"Authorization":"Bearer " + key, "X-Client-Request-Id":request_id})
        response.raise_for_status()
        return response.json()


def assess(folder, source, data, images, key, send=submit):
    path = folder / "result.json"
    if path.exists():
        return cached_report(path, data)
    rows, receipt = [], {}
    if data["targets"]:
        if not key:
            raise ValueError("Missing OpenAI key")
        body = request_body(data, images)
        request_id = str(uuid.uuid4())
        try:
            with (folder / "request.id").open("x") as lock:
                lock.write(request_id)
        except FileExistsError:
            raise RuntimeError("Request already reserved. No second call permitted.") from None
        response = send(body, key, request_id)
        receipt = {k:response.get(k) for k in ("id","model","usage","status")}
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
    key = os.getenv("OPENAI_API_KEY")
    if not key and data["targets"] and not (folder/"result.json").exists():
        keyfile = CONFIG/"openai.key"
        if keyfile.stat().st_mode & 0o077:
            raise PermissionError("Unsafe key permissions")
        key = keyfile.read_text().strip()
    print(json.dumps(assess(folder, source, data, (image,overlay), key), indent=2))


if __name__ == "__main__":
    main()
