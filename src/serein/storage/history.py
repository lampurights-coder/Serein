import sqlite3
import uuid
import json
import shutil
from contextlib import closing
from serein.settings import paths
from datetime import datetime, timezone
from fastapi import HTTPException

DB = paths.database


def connect():
    return sqlite3.connect(str(DB), timeout=8)


def setup():
    with closing(connect()) as c:
        c.execute("PRAGMA journal_mode=WAL")
        c.execute("""CREATE TABLE IF NOT EXISTS inspections (
            id TEXT PRIMARY KEY, created TEXT NOT NULL, name TEXT NOT NULL, mode TEXT NOT NULL,
            report TEXT NOT NULL, original BLOB NOT NULL, clean BLOB NOT NULL, marked BLOB NOT NULL,
            api_cost REAL, inference_ms REAL, peak_process_bytes INTEGER)""")
        c.execute("CREATE INDEX IF NOT EXISTS newest ON inspections(created DESC)")
        c.commit()
    DB.chmod(0o600)


def space():
    if shutil.disk_usage(DB.parent).free < 5 * 1024**3:
        raise HTTPException(507, "Low storage. Inspection paused.")


def save(record, raw, clean, marked):
    record.update(
        id=record.get("id") or uuid.uuid4().hex,
        created=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
    )
    with closing(connect()) as c:
        c.execute(
            "INSERT INTO inspections VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                record["id"],
                record["created"],
                record["name"],
                record["mode"],
                json.dumps(record, allow_nan=False),
                raw,
                clean,
                marked,
                record["usage"].get("cost_usd"),
                record["timings"]["inference_ms"],
                record["gpu"].get("peak_process_bytes"),
            ),
        )
        c.commit()
    return record


def history(limit: int = 25):
    with closing(connect()) as c:
        c.row_factory = sqlite3.Row
        return [
            dict(r)
            for r in c.execute(
                "SELECT id,created,name,mode,api_cost,inference_ms FROM inspections ORDER BY created DESC LIMIT ?",
                (max(1, min(limit, 100)),),
            )
        ]


def fetch(i, field="report"):
    if field not in ("report", "clean", "marked", "original"):
        raise HTTPException(404)
    with closing(connect()) as c:
        row = c.execute("SELECT " + field + " FROM inspections WHERE id=?", (i,)).fetchone()
        if not row:
            raise HTTPException(404, "Report not found")
        return json.loads(row[0]) if field == "report" else row[0]
