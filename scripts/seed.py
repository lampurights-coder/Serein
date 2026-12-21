from pathlib import Path
import json, base64
from serein.storage import history as storage

root = Path(__file__).resolve().parents[1]
s = json.loads((root / "tests/demo.json").read_text())
clean, marked = [base64.b64decode(s.pop(k)) for k in ("clean", "marked")]
s["gpu"] = {}
s["timings"]["inference_ms"] = round(s["timings"]["total"] - s["timings"]["report"], 2)
s["timings"]["vlm"] = s["usage"]["vlm_ms"]
s["demo"] = True
storage.setup()
marker = root / "data/sample-id"
if not marker.exists():
    rec = storage.save(
        s,
        (
            Path("/talie-hdd/00/tasks/ardalan/exports/mask2former-swinl-car-damage/samples/022911.jpg")
        ).read_bytes(),
        clean,
        marked,
    )
    marker.write_text(rec["id"])
print("history", len(storage.history()))
