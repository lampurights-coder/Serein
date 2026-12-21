from dataclasses import dataclass
import hashlib
import json


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(data):
    return hashlib.sha256(data).hexdigest()


@dataclass(frozen=True, slots=True)
class Snapshot:
    inspection_id: str
    owner: str
    input_digest: str
    settings_json: str
    baseline_json: str
    snapshot_json: str
    created_time: str

    @property
    def snapshot_id(self):
        return digest(self.snapshot_json.encode())

    @property
    def original_image_reference(self):
        return f"/v3/inspections/{self.inspection_id}/original"

    @property
    def baseline_report_reference(self):
        return f"/v3/inspections/{self.inspection_id}/baseline"
