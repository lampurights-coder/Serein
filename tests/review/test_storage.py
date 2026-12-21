import sqlite3

from fastapi import HTTPException
import pytest

from src.review.models import Snapshot
from src.review.repository import Repository


def test_snapshot_is_owner_scoped_and_idempotent(tmp_path):
    path = tmp_path / "fixture.sqlite"
    with sqlite3.connect(path) as con:
        con.execute("CREATE TABLE inspections(report TEXT)")
        con.execute("INSERT INTO inspections VALUES ('legacy fixture')")
    repo = Repository(path)
    repo.setup()
    record = Snapshot("I1", "alice", "digest", "{}", "{}", "{}", "2026-12-20")
    assert repo.save(record, b"original", b"upright") == record
    assert repo.save(record, b"new", b"new") == record
    assert repo.read("alice", "I1", image="original") == b"original"
    with pytest.raises(HTTPException, match="Inspection not found") as error:
        repo.read("bob", "I1")
    assert error.value.status_code == 404
    with sqlite3.connect(path) as con:
        assert con.execute("SELECT report FROM inspections").fetchone() == ("legacy fixture",)


def test_refuses_insufficient_free_space(tmp_path):
    repo = Repository(tmp_path / "fixture.sqlite", disk_floor=2**80)
    repo.setup()
    with pytest.raises(HTTPException) as error, repo.write():
        pytest.fail("Unexpected write")
    assert error.value.status_code == 507
