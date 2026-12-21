"""Companion storage. No database is opened at import."""

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import shutil
import sqlite3
from threading import RLock

from fastapi import HTTPException

from serein.models import Snapshot

DISK_FLOOR = 5 * 1024**3
SCHEMA = """
CREATE TABLE IF NOT EXISTS review_v3_inspection (
    inspection_id TEXT PRIMARY KEY,
    owner TEXT NOT NULL,
    input_digest TEXT NOT NULL,
    settings_json TEXT NOT NULL,
    baseline_json TEXT NOT NULL,
    snapshot_json TEXT NOT NULL,
    created_time TEXT NOT NULL,
    original BLOB NOT NULL,
    upright BLOB NOT NULL,
    UNIQUE(owner,input_digest,settings_json)
);
CREATE INDEX IF NOT EXISTS review_v3_owner ON review_v3_inspection(owner,created_time);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Repository:
    def __init__(self, path, *, disk_floor=DISK_FLOOR):
        self.path = path
        self.disk_floor = disk_floor
        self.writer = RLock()

    def connect(self):
        connection = sqlite3.connect(self.path, timeout=8)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys=ON")
        return connection

    def setup(self):
        with self.writer, closing(self.connect()) as connection:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.executescript(SCHEMA)

    @contextmanager
    def write(self, reserve=0):
        with self.writer, closing(self.connect()) as connection:
            if shutil.disk_usage(self.path.parent).free < self.disk_floor + reserve:
                raise HTTPException(
                    507, detail={"code": "low_storage", "message": "Inspection storage is full"}
                )
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                yield connection

    @staticmethod
    def _record(row):
        return Snapshot(*(row[key] for key in Snapshot.__dataclass_fields__)) if row else None

    def matching(self, owner, input_digest, settings_json):
        with closing(self.connect()) as connection:
            row = connection.execute(
                "SELECT * FROM review_v3_inspection WHERE owner=? AND input_digest=? AND settings_json=?",
                (owner, input_digest, settings_json),
            ).fetchone()
        return self._record(row)

    def save(self, snapshot, original, upright):
        reserve = (
            2
            * (
                len(original)
                + len(upright)
                + len(snapshot.snapshot_json.encode())
                + len(snapshot.baseline_json.encode())
            )
            + 1024**2
        )
        with self.write(reserve) as connection:
            connection.execute(
                "INSERT INTO review_v3_inspection VALUES(?,?,?,?,?,?,?,?,?) "
                "ON CONFLICT(owner,input_digest,settings_json) DO NOTHING",
                (*[getattr(snapshot, k) for k in Snapshot.__dataclass_fields__], original, upright),
            )
        return self.matching(snapshot.owner, snapshot.input_digest, snapshot.settings_json)

    def read(self, owner, inspection_id, *, image=None):
        if image not in {None, "original", "upright"}:
            raise ValueError("Invalid image reference")
        fields = image or ", ".join(Snapshot.__dataclass_fields__)
        with closing(self.connect()) as connection:
            row = connection.execute(
                f"SELECT {fields} FROM review_v3_inspection WHERE owner=? AND inspection_id=?",
                (owner, inspection_id),
            ).fetchone()
        if row is None:
            raise HTTPException(
                404, detail={"code": "inspection_missing", "message": "Inspection not found"}
            )
        return row[0] if image else self._record(row)
