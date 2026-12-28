"""Archive saved inspections to a private MinIO bucket."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from io import BytesIO
import json
import logging
import os

import numpy as np

from serein.matching.evidence import pack, unpack
from serein.matching.parts import compatible_side, part_family
from serein.matching.snapshot import read_report
from serein.matching.policy import rules
from serein.rendering.panel_damage import mask_tiles, panel_masks

LOG = logging.getLogger(__name__)


class MinioObjects:
    @classmethod
    def configured(cls):
        endpoint = os.environ.get("SEREIN_MINIO_ENDPOINT")
        if not endpoint:
            return None
        from minio import Minio
        from urllib3 import PoolManager, Timeout

        client = Minio(
            endpoint, access_key=os.environ["MINIO_ROOT_USER"],
            secret_key=os.environ["MINIO_ROOT_PASSWORD"], secure=False,
            region="us-east-1",
            http_client=PoolManager(timeout=Timeout(connect=1, read=3), retries=False),
        )
        return cls(client, os.environ["SEREIN_MINIO_BUCKET"])

    def __init__(self, client, bucket):
        self.client = client
        self.bucket = bucket

    def put(self, key, content, content_type):
        self.client.put_object(self.bucket, key, BytesIO(content), len(content), content_type=content_type)

    def get(self, key):
        response = self.client.get_object(self.bucket, key)
        try:
            return response.data
        finally:
            response.close()
            response.release_conn()


def pixel_spans(packed):
    """Encode a mask as numeric [y, start_x, end_x] spans with an exclusive end."""
    if packed is None:
        return []
    mask = np.pad(unpack(packed), ((0, 0), (1, 1)))
    starts = np.argwhere(mask[:, 1:] & ~mask[:, :-1])
    ends = np.argwhere(~mask[:, 1:] & mask[:, :-1])
    return np.column_stack((starts, ends[:, 1])).tolist()


def span_mask(spans, frame):
    width, height = frame
    mask = np.zeros((height, width), dtype=bool)
    for y, start_x, end_x in spans:
        if not (0 <= y < height and 0 <= start_x < end_x <= width):
            raise ValueError("Segment outside reference image")
        mask[y, start_x:end_x] = True
    return mask


def segment_json(fields, packed):
    spans = pixel_spans(packed)
    data = json.dumps(fields, ensure_ascii=False, indent=2)[:-2]
    rows = ",\n".join(f"    [{y}, {start}, {end}]" for y, start, end in spans)
    return (data + ',\n  "segment": [' + ("\n" + rows + "\n  " if rows else "") + "]\n}\n").encode()


def object_prefix(record):
    date = datetime.fromisoformat(record.created_time).astimezone(timezone.utc)
    return f"{date:%Y/%m/%d}/{record.inspection_id}"


class InspectionArchive:
    def __init__(self, repository, objects):
        self.repo = repository
        self.objects = objects
        self.wakeup = asyncio.Event()

    def publish(self, record):
        prefix = object_prefix(record)
        snapshot, _ = read_report(record.snapshot_json)
        parts = snapshot["local"]["parts"]
        findings = snapshot["local"]["findings"]
        layers = snapshot["layers"]
        part_masks = dict(snapshot.get("part_masks", {}))
        for finding in findings:
            pid = finding["assignment"]["part_id"]
            layer = layers[finding["id"]]
            if pid and layer.get("part"):
                part_masks.setdefault(pid, layer["part"])

        raw = {e["id"]: e for e in snapshot["evidence"] if e["source_role"].startswith("parts_")}
        def publish_part(part):
            pid = part["id"]
            packed = part_masks.get(pid)
            if not packed:
                candidates = []
                for eid in part["evidence_ids"]:
                    if eid in raw:
                        family, side = part_family(raw[eid]["native_class"])
                        if family == part["name"] and compatible_side(side, part["side"]):
                            candidates.append(raw[eid])
                if candidates:
                    packed = max(candidates, key=lambda row: row["full_score"])["binary_mask"]
            label = part["name"].replace("_", " ")
            if part["side"] in {"left", "right"}:
                label = part["side"] + " " + label
            self.objects.put(f"{prefix}/parts/{pid}.json", segment_json({"label": label}, packed), "application/json")

        def publish_damage(finding):
            fid = finding["id"]
            pid = finding["assignment"]["part_id"]
            data = {"label": finding["damage_type"], "part": f"parts/{pid}.json" if pid else None}
            self.objects.put(f"{prefix}/damage/{fid}.json",
                             segment_json(data, layers[fid]["damage"]), "application/json")

        # Bound full-resolution mask buffers. Finish each stage before its dependents.
        # Consuming the iterators propagates any failure to the durable retry queue.
        with ThreadPoolExecutor(max_workers=3, thread_name_prefix="archive-json") as pool:
            list(pool.map(publish_part, parts))
            list(pool.map(publish_damage, findings))

        image_key = f"{prefix}/image.png"
        upright = self.repo.read(record.owner, record.inspection_id, image="upright")
        self.objects.put(image_key, upright, "image/png")
        return image_key

    async def run(self, stop):
        while not stop.is_set():
            # Clear before checking SQLite so an insert during the check is never lost.
            self.wakeup.clear()
            try:
                if await asyncio.to_thread(self.process_one):
                    continue
            except Exception:
                LOG.exception("Inspection archive worker could not update its queue")
            try:
                await asyncio.wait_for(self.wakeup.wait(), timeout=1)
            except TimeoutError:
                pass

    def process_one(self):
        job = self.repo.pending_archive()
        if job is None:
            return False
        inspection_id, owner, attempts = job
        try:
            record = self.repo.read(owner, inspection_id)
            manifest_key = self.publish(record)
        except Exception as exc:
            LOG.warning("Archive will retry inspection %s (%s)", inspection_id, type(exc).__name__)
            self.repo.retry_archive(inspection_id, type(exc).__name__, attempts + 1)
        else:
            self.repo.complete_archive(inspection_id, manifest_key)
        return True

    def image_key(self, record):
        row = self.repo.archive_status(record.inspection_id)
        expected = object_prefix(record) + "/image.png"
        return expected if row and row["manifest_key"] == expected else None

    def manifest(self, record):
        image_key = self.image_key(record)
        if image_key is None:
            return None
        snapshot, _ = read_report(record.snapshot_json)
        damage = [f"damage/{f['id']}.json" for f in snapshot["local"]["findings"]]
        # Older archives are immutable. Their IDs can differ from the current
        # dashboard after a policy change, so return the objects actually saved.
        versions = json.loads(record.settings_json).get("versions", {})
        if isinstance(self.objects, MinioObjects) and (
            "vacancy_remainder" not in versions or versions.get("geometry") != f"connected-v{rules.version}"
        ):
            prefix = image_key.removesuffix("image.png")
            damage = [obj.object_name.removeprefix(prefix) for obj in
                      self.objects.client.list_objects(self.objects.bucket, prefix=prefix + "damage/")
                      if obj.object_name.endswith(".json")]
        return {
            "bucket": self.objects.bucket,
            "reference_image": image_key,
            "parts": [f"parts/{p['id']}.json" for p in snapshot["local"]["parts"]],
            "damage": damage,
        }

    def image(self, record, kind):
        # Original-upload bytes remain in SQLite. The archive image is the
        # upright reference used by the detector and the existing overlay routes.
        key = self.image_key(record) if kind == "upright" else None
        if key:
            try:
                return self.objects.get(key)
            except Exception as exc:
                LOG.warning("Archive image fallback for %s (%s)", record.inspection_id, type(exc).__name__)
        return None

    def tiles(self, record, pid, snapshot):
        key = self.image_key(record)
        if key is None:
            return None
        findings = [f for f in snapshot["local"]["findings"] if f["assignment"]["part_id"] == pid]
        if not findings:
            return None
        prefix = key.removesuffix("/image.png")
        frame = snapshot["transform"]["working"]
        layers = snapshot["layers"].copy()
        try:
            part_path = f"parts/{pid}.json"
            part = json.loads(self.objects.get(f"{prefix}/{part_path}"))
            archived_part = span_mask(part["segment"], frame)
            for finding in findings:
                fid = finding["id"]
                layer = layers[fid]
                if not layer["part"]:
                    continue
                if not np.array_equal(archived_part, unpack(layer["part"])):
                    return None
                data = json.loads(self.objects.get(f"{prefix}/damage/{fid}.json"))
                if data["label"] != finding["damage_type"] or data["part"] != part_path:
                    return None
                mark = span_mask(data["segment"], frame)
                if not np.array_equal(mark, unpack(layer["damage"])):
                    return None
                overlap = mark & archived_part
                if layer["intersection"] and not np.array_equal(overlap, unpack(layer["intersection"])):
                    return None
                layers[fid] = {
                    "damage": pack(mark),
                    "part": pack(archived_part),
                    "intersection": pack(overlap) if layer["intersection"] else None,
                }
            _, masks = panel_masks(snapshot | {"layers": layers}, pid)
            return mask_tiles(masks) if masks else None
        except Exception as exc:
            LOG.warning("Archive tiles fallback for %s (%s)", record.inspection_id, type(exc).__name__)
            return None
