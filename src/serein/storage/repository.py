"""Companion storage. No database is opened at import."""

from contextlib import closing, contextmanager
from datetime import datetime, timezone
import shutil
import sqlite3
import time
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
CREATE TABLE IF NOT EXISTS review_v3_archive (
    inspection_id TEXT PRIMARY KEY REFERENCES review_v3_inspection(inspection_id),
    attempts INTEGER NOT NULL DEFAULT 0,
    next_attempt REAL NOT NULL DEFAULT 0,
    manifest_key TEXT,
    last_error TEXT
);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class Repository:
    def __init__(self, path, *, disk_floor=DISK_FLOOR, archive_enabled=False):
        self.path = path
        self.disk_floor = disk_floor
        self.writer = RLock()
        self.archive_enabled = archive_enabled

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
                f"SELECT {','.join(Snapshot.__dataclass_fields__)} FROM review_v3_inspection "
                "WHERE owner=? AND input_digest=? AND settings_json=?",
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
            if self.archive_enabled:
                connection.execute(
                    "INSERT OR IGNORE INTO review_v3_archive(inspection_id) "
                    "SELECT inspection_id FROM review_v3_inspection "
                    "WHERE owner=? AND input_digest=? AND settings_json=?",
                    (snapshot.owner, snapshot.input_digest, snapshot.settings_json),
                )
        return self.matching(snapshot.owner, snapshot.input_digest, snapshot.settings_json)

    def enqueue_archive(self, inspection_id):
        with self.write() as connection:
            connection.execute(
                "INSERT OR IGNORE INTO review_v3_archive(inspection_id) VALUES(?)", (inspection_id,)
            )

    def requeue_legacy_archives(self):
        with self.write() as connection:
            connection.execute(
                "UPDATE review_v3_archive SET manifest_key=NULL,attempts=0,next_attempt=0,last_error=NULL "
                "WHERE manifest_key LIKE '%/metadata.json'"
            )

    def archive_status(self, inspection_id):
        with closing(self.connect()) as connection:
            row = connection.execute(
                "SELECT attempts,manifest_key,last_error FROM review_v3_archive WHERE inspection_id=?",
                (inspection_id,),
            ).fetchone()
        return dict(row) if row else None

    def pending_archive(self):
        with closing(self.connect()) as connection:
            return connection.execute(
                "SELECT a.inspection_id,i.owner,a.attempts FROM review_v3_archive a "
                "JOIN review_v3_inspection i USING(inspection_id) "
                "WHERE a.manifest_key IS NULL AND a.next_attempt<=? "
                "ORDER BY a.next_attempt,i.created_time LIMIT 1",
                (time.time(),),
            ).fetchone()

    def retry_archive(self, inspection_id, error, attempts):
        with self.write() as connection:
            connection.execute(
                "UPDATE review_v3_archive SET attempts=?,last_error=?,next_attempt=? "
                "WHERE inspection_id=? AND manifest_key IS NULL",
                (attempts, error, time.time() + min(300, 2 ** min(attempts, 9)), inspection_id),
            )

    def complete_archive(self, inspection_id, key):
        with self.write() as connection:
            connection.execute(
                "UPDATE review_v3_archive SET manifest_key=?,last_error=NULL WHERE inspection_id=?",
                (key, inspection_id),
            )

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
