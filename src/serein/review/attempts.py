from contextlib import closing
from decimal import Decimal
import json
from uuid import uuid4

from fastapi import HTTPException

from serein.review import billing
from serein.models import canonical
from serein.storage.repository import now

SCHEMA = """
CREATE TABLE IF NOT EXISTS review_v3_attempt(
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, inspection_id TEXT NOT NULL,
    input_key TEXT NOT NULL, identity TEXT NOT NULL, state TEXT NOT NULL,
    trigger TEXT NOT NULL, previous_id TEXT, action_id TEXT, model TEXT NOT NULL,
    created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT,
    reason TEXT, elapsed_ms REAL, comparison TEXT,
    UNIQUE(owner,action_id), FOREIGN KEY(inspection_id) REFERENCES review_v3_inspection(inspection_id)
);
CREATE TABLE IF NOT EXISTS review_v3_action_alias(
    owner TEXT NOT NULL, action_id TEXT NOT NULL, inspection_id TEXT NOT NULL, previous_id TEXT,
    id TEXT NOT NULL REFERENCES review_v3_attempt(id), PRIMARY KEY(owner,action_id)
);
CREATE UNIQUE INDEX IF NOT EXISTS review_v3_automatic
ON review_v3_attempt(owner,input_key) WHERE trigger='automatic';
CREATE UNIQUE INDEX IF NOT EXISTS review_v3_active
ON review_v3_attempt(owner,input_key) WHERE state IN ('queued','dispatched');
CREATE INDEX IF NOT EXISTS review_v3_attempt_history ON review_v3_attempt(owner,inspection_id,created_at);
"""


def setup(repository):
    with repository.writer, closing(repository.connect()) as con:
        con.executescript(SCHEMA + billing.SCHEMA)


def reserve(repo, record, input_key, identity, model, *, action=None, predecessor=None):
    with repo.write(1024**2) as con:
        if action:
            same = con.execute(
                "SELECT * FROM review_v3_attempt WHERE owner=? AND action_id=?", (record.owner, action)
            ).fetchone()
            if same is None:
                same = con.execute(
                    "SELECT * FROM review_v3_action_alias WHERE owner=? AND action_id=?",
                    (record.owner, action),
                ).fetchone()
            if same:
                if same["previous_id"] != predecessor or same["inspection_id"] != record.inspection_id:
                    raise HTTPException(
                        409,
                        detail={
                            "code": "action_conflict",
                            "message": "Action key was used with different inputs",
                        },
                    )
                return same["id"], False
        rows = con.execute(
            "SELECT * FROM review_v3_attempt WHERE owner=? AND inspection_id=? AND input_key=? "
            "ORDER BY rowid DESC",
            (record.owner, record.inspection_id, input_key),
        ).fetchall()
        if rows:
            latest = rows[0]
            if latest["state"] in {"queued", "dispatched"}:
                if action:
                    con.execute(
                        "INSERT INTO review_v3_action_alias VALUES (?,?,?,?,?) "
                        "ON CONFLICT(owner, action_id) DO NOTHING",
                        (record.owner, action, record.inspection_id, predecessor, latest["id"]),
                    )
                return latest["id"], False
            if action is None:
                latest = next((r for r in rows if r["state"] == "complete"), latest)
                return latest["id"], False
            if predecessor != latest["id"]:
                raise HTTPException(
                    409,
                    detail={
                        "code": "stale_attempt",
                        "message": "Refresh before starting a fresh review",
                    },
                )
        elif action:
            raise HTTPException(
                409, detail={"code": "missing_attempt", "message": "No previous review is available"}
            )
        aid = uuid4().hex
        con.execute(
            "INSERT INTO review_v3_attempt "
            "(id,owner,inspection_id,input_key,identity,state,trigger,previous_id,action_id,model,created_at) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                aid,
                record.owner,
                record.inspection_id,
                input_key,
                identity,
                "queued",
                "force" if action else "automatic",
                predecessor,
                action,
                model,
                now(),
            ),
        )
        return aid, True


def preflight(repo, aid, policy):
    with repo.write(1024**2) as con:
        row = con.execute("SELECT * FROM review_v3_attempt WHERE id=?", (aid,)).fetchone()
        if row is None or row["state"] != "queued":
            return None
        reason = "external_review_disabled" if not policy.may_dispatch(row["owner"]) else None
        bound = policy.max_call_usd
        budget = policy.budget_usd
        if not reason and budget is not None:
            if (
                not budget.is_finite()
                or budget < 0
                or bound is None
                or not bound.is_finite()
                or bound <= 0
            ):
                reason = "budget_unavailable"
            else:
                committed = Decimal(0)
                for b in con.execute(
                    "SELECT reserved_usd,report FROM review_v3_billing WHERE owner=?", (row["owner"],)
                ):
                    charge = json.loads(b["report"])["confirmed"]
                    if charge and charge["currency"] != "USD":
                        reason = "budget_currency"
                        break
                    reserved = Decimal(b["reserved_usd"])
                    if not charge and reserved <= 0:
                        reason = "budget_unconfirmed"
                        break
                    committed += Decimal(charge["amount"]) if charge else reserved
                if committed + bound > budget:
                    reason = "budget_exhausted"
        if reason:
            con.execute(
                "UPDATE review_v3_attempt SET state='skipped',reason=?,finished_at=? WHERE id=?",
                (reason, now(), aid),
            )
            return None
        client_id = uuid4().hex
        stamp = now()
        con.execute(
            "UPDATE review_v3_attempt SET state='dispatched',started_at=? WHERE id=?", (stamp, aid)
        )
        con.execute(
            "INSERT INTO review_v3_billing (attempt_id,owner,client_id,model,reserved_usd,report,dispatched_at,rate_version) "
            "VALUES(?,?,?,?,?,?,?,?)",
            (
                aid,
                row["owner"],
                client_id,
                row["model"],
                str(bound or 0),
                canonical(billing.pending()),
                stamp,
                billing.RATE_VERSION,
            ),
        )
        return client_id
