from types import SimpleNamespace
from threading import Lock

import pytest

from src.review.provider import Provider


def test_transport_does_not_retry_on_ambiguous_failure(monkeypatch):
    legacy=SimpleNamespace(model="fixture",guard=Lock(),headers=lambda:{},context=lambda:None)
    provider=Provider(legacy)
    calls=[]
    def timeout(request,*args,**kwargs):
        import json
        calls.append(json.loads(request.data))
        raise TimeoutError("fixture")
    monkeypatch.setattr("urllib.request.urlopen",timeout)
    outcome=provider.submit("correlation",[],["data:image/jpeg;base64,test"])
    assert outcome.reason=="transport_unknown"
    assert len(calls) == 1
    assert calls[0]["reasoning"] == {"effort":"low"}
    images = [item for item in calls[0]["input"][0]["content"] if item["type"] == "input_image"]
    assert len(images) == 1 and images[0]["image_url"] == "data:image/jpeg;base64,test"


def test_provider_records_usage_on_refusal(monkeypatch):
    import io,json
    body = dict(id="response-one",status="incomplete",usage=dict(input_tokens=101,
        input_tokens_details=dict(cached_tokens=40),output_tokens=10,total_tokens=111))
    class Response(io.BytesIO):
        headers={"x-request-id":"request-one"}
    legacy=SimpleNamespace(model="fixture",guard=Lock(),headers=lambda:{},context=lambda:None)
    monkeypatch.setattr("urllib.request.urlopen",lambda *a,**k:Response(json.dumps(body).encode()))
    outcome=Provider(legacy).submit("correlation",[],[])
    assert outcome.payload is None and outcome.request_id=="request-one"
    assert outcome.response_id=="response-one" and outcome.usage["total"]==111


def test_integrated_startup_initializes_all_storage(tmp_path,monkeypatch):
    import sqlite3
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from src.review.integration import register
    monkeypatch.setenv("SEREIN_REVIEW_V3","1")
    monkeypatch.setenv("SEREIN_REVIEW_HTTP_LAN","1")
    monkeypatch.setenv("SEREIN_REVIEW_OWNER_KEY","fixture-private-key-0000000000000000")
    db=tmp_path/"app.sqlite3"
    fake_storage=SimpleNamespace(DB=db,setup=lambda:None)
    fake_luna=SimpleNamespace(model="fixture",guard=Lock())
    telemetry=SimpleNamespace(observe_comparison=lambda *a,**kw:None)
    app=FastAPI()
    register(app,tmp_path,None,fake_storage,fake_luna,None,None,telemetry)
    assert not db.exists()
    with TestClient(app):
        with sqlite3.connect(db) as conn:
            tables={r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert {"review_v3_inspection","review_v3_attempt","review_v3_billing"} <= tables
