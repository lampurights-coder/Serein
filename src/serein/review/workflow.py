import asyncio
from contextlib import closing
from datetime import datetime
import json
import logging
import time
from io import BytesIO

from PIL import Image

from fastapi import HTTPException

from serein.review import attempts, billing
from serein.review.crops import compose
from serein.review.decisions import validate
from serein.review.identity import input_key
from serein.models import canonical, digest
from serein.review.projections import apply
from serein.review.provider import Outcome, REASONING_EFFORT
from serein.review.questions import questions
from serein.storage.repository import now
from serein.matching.snapshot import read_snapshot

LOG = logging.getLogger(__name__)


class Workflow:
    def __init__(self, repo, policy, provider, taxonomy=(), observe=None):
        self.repo, self.policy, self.provider, self.taxonomy = repo, policy, provider, taxonomy
        self.jobs = set()
        self.observe = observe

    def setup(self):
        attempts.setup(self.repo)

    async def recover(self):
        with self.repo.write() as con:
            con.execute(
                "UPDATE review_v3_billing SET transport='transport_unknown',finished_at=? "
                "WHERE attempt_id IN (SELECT id FROM review_v3_attempt WHERE state='dispatched')",
                (now(),),
            )
            con.execute(
                "UPDATE review_v3_attempt SET state='unreviewed',reason='transport_unknown',finished_at=? "
                "WHERE state='dispatched'",
                (now(),),
            )
            queued = con.execute("SELECT * FROM review_v3_attempt WHERE state='queued'").fetchall()
        for row in queued:
            record = self.repo.read(row["owner"], row["inspection_id"])
            targets = json.loads(row["identity"])["targets"]
            preview = json.loads(row["identity"]).get("preview")
            if preview:
                self.schedule(record, row["id"], targets, preview)
            else:
                self.skip(row["id"], "preview_required")

    def prepare(self, record, target_map=None):
        snapshot, _ = read_snapshot(record.snapshot_json)
        if target_map is None:
            target_map = questions(
                snapshot["local"],
                snapshot.get("taxonomy", self.taxonomy),
                snapshot.get("contested_parts"),
                snapshot["layers"],
            )
        if not target_map:
            raise HTTPException(
                409, detail={"code": "no_eligible_damage", "message": "No damage to review"}
            )
        try:
            raw = self.repo.read(record.owner, record.inspection_id, image="upright")
            with Image.open(BytesIO(raw)) as source:
                targets, images, size = compose(source.convert("RGB"), snapshot, target_map)
        except (OSError, ValueError, KeyError, StopIteration) as exc:
            raise HTTPException(
                409,
                detail={"code": "unreadable_evidence", "message": "Review crops could not be prepared"},
            ) from exc
        preview_id = digest(
            canonical(
                [record.inspection_id, self.provider.model, REASONING_EFFORT, targets, images]
            ).encode()
        )
        return target_map, targets, images, size, preview_id

    def preview(self, record):
        target_map, targets, images, size, preview_id = self.prepare(record)
        return dict(
            preview_id=preview_id,
            image=images[0],
            width=size[0],
            height=size[1],
            targets=targets,
            model=self.provider.model,
            effort=REASONING_EFFORT,
            estimate=self.provider.estimate(targets, size),
            omitted_questions=sum(bool(q["omitted_reason"]) for q in target_map),
            send_enabled=self.policy.may_dispatch(record.owner) and self.provider.ready(),
        )

    async def approve(self, record, preview_id):
        if not self.policy.may_dispatch(record.owner) or not self.provider.ready():
            raise HTTPException(
                409,
                detail={"code": "external_review_disabled", "message": "External review is disabled"},
            )
        target_map, _, _, _, expected = await asyncio.to_thread(self.prepare, record)
        if preview_id != expected:
            raise HTTPException(
                409,
                detail={
                    "code": "preview_changed",
                    "message": "Open the current Luna preview before sending",
                },
            )
        key, identity = input_key(record, target_map, self.provider.model, preview_id)
        aid, fresh = attempts.reserve(self.repo, record, key, identity, self.provider.model)
        if fresh and len(self.jobs) >= 3:
            self.skip(aid, "review_capacity")
        elif fresh:
            self.schedule(record, aid, target_map, preview_id)
        elif self.observe:
            self.observe("reuse")
        return aid

    def schedule(self, record, aid, targets, preview_id):
        task = asyncio.create_task(asyncio.to_thread(self.run, record, aid, targets, preview_id))
        self.jobs.add(task)
        task.add_done_callback(self._done)

    def _done(self, task):
        self.jobs.discard(task)
        if not task.cancelled() and task.exception():
            LOG.error("Serein review worker failed while saving outcome")

    def skip(self, aid, reason):
        with self.repo.write() as con:
            con.execute(
                "UPDATE review_v3_attempt SET state='skipped',reason=?,finished_at=? "
                "WHERE id=? AND state='queued'",
                (reason, now(), aid),
            )

    def run(self, record, aid, questions, preview_id):
        snapshot, _ = read_snapshot(record.snapshot_json)
        if not self.provider.ready():
            self.skip(aid, "provider_unavailable")
            return
        with self.provider.guard:
            try:
                _, targets, images, _, expected = self.prepare(record, questions)
            except Exception:
                LOG.exception("Serein could not prepare the approved crop sheet")
                self.skip(aid, "unreadable_evidence")
                return
            if preview_id != expected:
                self.skip(aid, "preview_changed")
                return
            client_id = attempts.preflight(self.repo, aid, self.policy)
            if client_id is None:
                return
            started = time.monotonic()
            try:
                outcome = self.provider.submit(client_id, targets, images)
            except Exception:
                outcome = Outcome(reason="transport_unknown")
            elapsed = round(1000 * (time.monotonic() - started), 2)
        accepted, missing = validate(outcome.payload, questions)
        comparison = None
        if accepted:
            try:
                comparison = apply(snapshot["local"], accepted, missing)
            except (ValueError, KeyError):
                outcome.reason = "invalid_projection"
        state = ("partial" if missing else "complete") if comparison is not None else "unreviewed"
        reason = outcome.reason or ("incomplete_answers" if missing else None)
        report = billing.finish(billing.pending(), outcome.usage, outcome.model or self.provider.model)
        with self.repo.write() as con:
            con.execute(
                "UPDATE review_v3_billing SET report=?,provider_request=?,provider_response=?,model=?,"
                "finished_at=?,transport=? WHERE attempt_id=?",
                (
                    canonical(report),
                    outcome.request_id,
                    outcome.response_id,
                    outcome.model or self.provider.model,
                    now(),
                    outcome.reason or "response",
                    aid,
                ),
            )
            con.execute(
                "UPDATE review_v3_attempt SET state=?,reason=?,elapsed_ms=?,comparison=?,finished_at=? WHERE id=? "
                "AND state='dispatched'",
                (state, reason, elapsed, canonical(comparison) if comparison else None, now(), aid),
            )

        if self.observe:
            with closing(self.repo.connect()) as con:
                row = con.execute(
                    "SELECT started_at,created_at FROM review_v3_attempt WHERE id=?", (aid,)
                ).fetchone()
            queue_time = (
                datetime.fromisoformat(row["started_at"]) - datetime.fromisoformat(row["created_at"])
            ).total_seconds()
            self.observe(
                state,
                queue=max(0, queue_time),
                elapsed=elapsed / 1000,
                accepted=len(accepted),
                missing=len(missing),
            )
            self.observe("billing_unconfirmed")

    def report(self, record, attempt_id=None):
        with closing(self.repo.connect()) as con:
            rows = con.execute(
                "SELECT a.*, b.report AS bill FROM review_v3_attempt a "
                "LEFT JOIN review_v3_billing b ON b.attempt_id=a.id "
                "WHERE a.owner=? AND a.inspection_id=? ORDER BY a.rowid DESC",
                (record.owner, record.inspection_id),
            ).fetchall()
        if not rows:
            if attempt_id:
                raise HTTPException(
                    404, detail={"code": "attempt_missing", "message": "Review attempt not found"}
                )
            return "unnecessary", None, [], None, None
        selected = next((r for r in rows if r["id"] == attempt_id), None) if attempt_id else rows[0]
        if selected is None:
            raise HTTPException(
                404, detail={"code": "attempt_missing", "message": "Review attempt not found"}
            )
        history = [
            dict(
                id=r["id"],
                trigger=r["trigger"],
                state=r["state"],
                created_at=r["created_at"],
                model=r["model"],
                elapsed_ms=r["elapsed_ms"],
                reason=r["reason"],
                billing=json.loads(r["bill"]) if r["bill"] else None,
            )
            for r in rows
        ]
        state = {"dispatched": "running", "skipped": "unreviewed"}.get(
            selected["state"], selected["state"]
        )
        return (
            state,
            selected["id"],
            history,
            json.loads(selected["comparison"]) if selected["comparison"] else None,
            selected["reason"],
        )
