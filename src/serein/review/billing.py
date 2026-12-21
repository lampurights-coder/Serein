from collections import defaultdict
from decimal import Decimal
import json
import re

from serein.models import canonical

RATE_VERSION = "configured-luna-token-rates-v1"
RATES = (Decimal(".10"), Decimal(".01"), Decimal(".50"))
UNITS = ("input", "cached_input", "output", "reasoning", "total")

SCHEMA = """
CREATE TABLE IF NOT EXISTS review_v3_billing(
    attempt_id TEXT PRIMARY KEY, owner TEXT NOT NULL, client_id TEXT NOT NULL UNIQUE,
    provider_request TEXT, provider_response TEXT, model TEXT NOT NULL,
    reserved_usd TEXT NOT NULL, report TEXT NOT NULL, dispatched_at TEXT NOT NULL,
    finished_at TEXT, transport TEXT, rate_version TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS review_v3_legacy(
    attempt_id TEXT PRIMARY KEY REFERENCES review_v3_billing(attempt_id),
    inspection_id TEXT
);
CREATE INDEX IF NOT EXISTS review_v3_billing_owner ON review_v3_billing(owner);
CREATE TABLE IF NOT EXISTS review_v3_receipt(
    evidence_id TEXT PRIMARY KEY, owner TEXT NOT NULL, attempt_id TEXT,
    receipt TEXT NOT NULL, state TEXT NOT NULL
);
"""


def usage(values):
    result = {
        key: values.get(key) if type(values.get(key)) is int and values[key] >= 0 else None
        for key in UNITS
    }
    for sub, total in (("cached_input", "input"), ("reasoning", "output")):
        if result[sub] is not None and (result[total] is None or result[sub] > result[total]):
            result[sub] = None
    return result


def pending():
    return dict(status="unconfirmed", estimate=None, confirmed=None, usage=usage({}))


def finish(previous, reported, model, *, rate_model="gpt-6-luna"):
    result = dict(previous)
    u = usage(reported)
    result["usage"] = u
    if model == rate_model and all(u[k] is not None for k in ("input", "cached_input", "output")):
        a, b, c = RATES
        estimate = (
            (u["input"] - u["cached_input"]) * a + u["cached_input"] * b + u["output"] * c
        ) / 1_000_000
        result["estimate"] = dict(amount=format(estimate, "f"), currency="USD")
    return result


def confirmed_cost(receipt):
    amount, currency = receipt["amount"], receipt["currency"]
    if not isinstance(amount, str) or not re.fullmatch(r"(0|[1-9][0-9]*)(\.[0-9]+)?", amount):
        raise ValueError("Receipt amount must be an exact nonnegative decimal string")
    if not isinstance(currency, str) or not re.fullmatch(r"[A-Z]{3}", currency):
        raise ValueError("Receipt currency must be three uppercase letters")
    return dict(amount=amount, currency=currency)


def apply_receipt(repository, receipt, *, dry_run=True):
    fields = {"evidence_id", "owner", "provider_id", "amount", "currency", "source", "confirmed_at"}
    if set(receipt) != fields or not all(isinstance(v, str) and v.strip() for v in receipt.values()):
        raise ValueError("A receipt needs exact call identity and source")
    money = confirmed_cost(receipt)
    record = canonical(receipt)
    with repository.write() as con:
        old = con.execute(
            "SELECT receipt,state FROM review_v3_receipt WHERE evidence_id=?", (receipt["evidence_id"],)
        ).fetchone()
        if old:
            return "duplicate" if old["receipt"] == record else "evidence_conflict"
        rows = con.execute(
            "SELECT attempt_id,report FROM review_v3_billing WHERE owner=? AND "
            "(provider_request=? OR provider_response=?)",
            (receipt["owner"], receipt["provider_id"], receipt["provider_id"]),
        ).fetchall()
        if len(rows) != 1:
            return "unmatched" if not rows else "ambiguous"
        attempt = rows[0]["attempt_id"]
        report = json.loads(rows[0]["report"])
        previous = report["confirmed"]
        state = "applied"
        if previous is not None:
            same_amount = Decimal(previous["amount"]) == Decimal(money["amount"])
            state = (
                "equivalent"
                if same_amount and previous["currency"] == money["currency"]
                else "quarantined"
            )
        if not dry_run:
            con.execute(
                "INSERT INTO review_v3_receipt VALUES(?,?,?,?,?)",
                (receipt["evidence_id"], receipt["owner"], attempt, record, state),
            )
            if state == "applied":
                report["confirmed"] = money
                report["status"] = (
                    "confirmed_charge" if Decimal(money["amount"]) else "confirmed_no_charge"
                )
                con.execute(
                    "UPDATE review_v3_billing SET report=? WHERE attempt_id=?",
                    (canonical(report), attempt),
                )
    return state


def totals(reports):
    sum_by_currency = defaultdict(Decimal)
    unknown = 0
    for report in reports:
        money = report["confirmed"]
        if report["status"] == "unconfirmed":
            unknown += 1
        else:
            sum_by_currency[money["currency"]] += Decimal(money["amount"])
    return {
        "confirmed": {c: format(n, "f") for c, n in sorted(sum_by_currency.items())},
        "unconfirmed": unknown,
    }
