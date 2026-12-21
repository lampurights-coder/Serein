from serein.review.billing import finish,pending,totals,confirmed_cost


def test_invalid_cached_counts_and_unknowns():
    result = finish(pending(),{"input":2000,"cached_input":4000,"output":3},"gpt-6-luna")
    assert result["usage"]["cached_input"] is None
    assert result["estimate"] is None and result["confirmed"] is None
    valid = finish(pending(),{"input":2000,"cached_input":1000,"output":10,"reasoning":4},"gpt-6-luna")
    assert valid["estimate"]["amount"]=="0.000115"
    assert totals([valid]) == {"confirmed":{},"unconfirmed":1}
    assert confirmed_cost(dict(amount="0.000",currency="EUR"))["amount"] == "0.000"


def test_exact_receipt_conflict_and_currency_totals(tmp_path):
    from contextlib import closing
    import json
    from serein.review import attempts
    from serein.review.billing import apply_receipt
    from serein.review.legacy import LegacyLedger
    from serein.storage.repository import Repository
    repo=Repository(tmp_path/"ledger.sqlite")
    attempts.setup(repo)
    ledger=LegacyLedger(repo)
    for n in (1,2):
        aid,_=ledger.begin("INSP","fixture")
        ledger.finish(aid,f"R-{n}",None,"fixture",{},"response")
    def receipt(n,amount,currency,evidence):
        return dict(owner="legacy",provider_id=f"R-{n}",amount=amount,currency=currency,
                    evidence_id=evidence,source="fixture",confirmed_at="2026-12-20T00:00:00Z")
    assert apply_receipt(repo,receipt(1,"0.123450","EUR","E-1"),dry_run=False)=="applied"
    assert apply_receipt(repo,receipt(1,"0.42","EUR","E-2"),dry_run=False)=="quarantined"
    assert apply_receipt(repo,receipt(2,"0.000325779","USD","E-3"),dry_run=False)=="applied"
    assert apply_receipt(repo,receipt(3,"1","USD","E-4"),dry_run=False)=="unmatched"
    with closing(repo.connect()) as con:
        records=[json.loads(row[0]) for row in con.execute("SELECT report FROM review_v3_billing")]
    assert totals(records)=={"confirmed":{"EUR":"0.123450","USD":"0.000325779"},"unconfirmed":0}
