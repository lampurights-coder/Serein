"""Record legacy outbound calls without altering their response contract."""

from uuid import uuid4

from serein.review import billing
from serein.models import canonical
from serein.storage.repository import now


class LegacyLedger:
    def __init__(self, repository):
        self.repository = repository

    def begin(self, inspection_id, model):
        aid, cid = uuid4().hex, uuid4().hex
        with self.repository.write(1024**2) as con:
            con.execute(
                "INSERT INTO review_v3_billing "
                "(attempt_id,owner,client_id,model,reserved_usd,report,dispatched_at,rate_version) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (
                    aid,
                    "legacy",
                    cid,
                    model,
                    "0",
                    canonical(billing.pending()),
                    now(),
                    billing.RATE_VERSION,
                ),
            )
            con.execute(
                "INSERT INTO review_v3_legacy(attempt_id,inspection_id) VALUES(?,?)",
                (aid, inspection_id),
            )
        return aid, cid

    def finish(self, aid, request_id, response_id, model, usage, reason):
        report = billing.finish(billing.pending(), usage, model)
        with self.repository.write() as con:
            con.execute(
                "UPDATE review_v3_billing SET report=?,provider_request=?,provider_response=?,"
                "model=?,finished_at=?,transport=? WHERE attempt_id=?",
                (canonical(report), request_id, response_id, model, now(), reason, aid),
            )
