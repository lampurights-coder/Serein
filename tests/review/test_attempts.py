from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from decimal import Decimal
from threading import Lock
import io

from fastapi.testclient import TestClient
from PIL import Image

from serein.api.access import OwnerAccess
from serein.api.app import create_app
from serein.review.attempts import reserve
from serein.review.billing import apply_receipt
from serein.models import Snapshot
from serein.review.policy import Policy
from serein.review.provider import Outcome, Provider
from serein.storage.repository import Repository
from serein.matching.snapshot import build
from serein.review.workflow import Workflow

from .fixtures import SHAPE,two_doors


class FakeProvider:
    model = "gpt-6-luna"
    guard = Lock()
    estimate = Provider.estimate
    request_body = Provider.request_body

    def __init__(self):
        self.calls = []
        self.images = []

    def ready(self):
        return True

    def submit(self,cid,targets,images):
        self.calls.append(cid)
        self.images.append(images)
        answers = [dict(target_id=q["target_id"],kind=q["kind"],verdict="dispute",reason="sticker",
                        confidence="high",part_code=None,displaced="na") for q in targets]
        return Outcome({"answers":answers},request_id="provider-"+cid)


def test_atomic_reuse_and_receipts(tmp_path):
    repo = Repository(tmp_path/"fake.sqlite")
    repo.setup()
    provider = FakeProvider()
    wf = Workflow(repo,Policy(owner="owner",enabled=True,approval_reference="fixture",budget_usd=Decimal("0.04"),
                              max_call_usd=Decimal("0.02")),provider)
    wf.setup()
    photo = io.BytesIO()
    image = Image.new("RGB",SHAPE[::-1],(10,60,120))
    image.save(photo,format="JPEG")
    parts,scratch = two_doors()
    damage = (dict(damage="scratch",score=.97,box_xywh=[0,0,*image.size]),scratch)
    saved,upright = build(image,({"parts_sam":parts},parts,{"damage_sam":[damage],"swin":[damage]}),photo.getvalue(),0)

    async def predict(data,name,settings):
        return {"untouched":True},saved,upright

    app = create_app(repo,OwnerAccess("k"*32,secure=False),predict,workflow=wf)
    with TestClient(app) as client:
        origin = {"origin":"http://testserver"}
        login = client.post("/v3/session",json={"key":"k"*32},headers=origin)
        origin["X-Serein-CSRF"] = login.json()["csrf"]
        uploaded = client.post("/v3/inspections",files={"file":("one.jpg",photo.getvalue())},headers=origin)
        assert uploaded.status_code == 200
        record = uploaded.json()
        assert record["reason"] == "preview_required"
        url = "/v3/inspections/" + record["inspection_id"]
        preview_url = url + "/luna-preview"
        preview = client.get(preview_url).json()
        assert preview["effort"] == "low"
        assert preview["image"].startswith("data:image/jpeg;base64,")
        assert preview["width"] <= 512 and preview["height"] <= 512
        assert not provider.calls
        assert client.post(preview_url,json={"preview_id":"0"*64},headers=origin).status_code == 409
        assert not provider.calls
        posted = client.post(preview_url,json={"preview_id":preview["preview_id"]},headers=origin)
        assert posted.status_code == 202, posted.text
        aid = posted.json()["selected_attempt_id"]
        import time
        end = time.monotonic()+5
        while time.monotonic()<end:
            result = client.get(url).json()
            if result["review_status"] not in {"running","queued"}:
                break
            time.sleep(.02)
        assert result["review_status"] == "complete", result
        from .test_inspection_contract import validator_and_example
        validator_and_example()[0].validate(result)
        assert result["comparison"]["findings"][0]["damage_confidence"] == "medium"
        assert result["local"]["findings"][0]["damage_confidence"] == "high"
        again = client.post("/v3/inspections",files={"file":("two.jpg",photo.getvalue())},headers=origin).json()
        repeated = client.post(preview_url,json={"preview_id":preview["preview_id"]},headers=origin).json()
        assert repeated["selected_attempt_id"] == again["selected_attempt_id"] == aid
        assert len(provider.calls) == 1 and provider.images == [[preview["image"]]]
        receipt = dict(evidence_id="R1",owner="owner",provider_id="provider-"+provider.calls[0],amount="0.000000",
                       currency="USD",source="fixture",confirmed_at="2026-12-20T09:00:00Z")
        assert apply_receipt(repo,receipt,dry_run=False)=="applied"
        assert apply_receipt(repo,receipt,dry_run=False)=="duplicate"
        assert client.get(url).json()["attempts"][0]["billing"]["status"]=="confirmed_no_charge"


def test_concurrent_claim(tmp_path):
    repo = Repository(tmp_path/"offline.sqlite")
    repo.setup()
    from serein.review.attempts import setup
    setup(repo)
    snapshot = Snapshot("I1","alice","digest","{}","{}","{}","2026-12-20")
    repo.save(snapshot,b"original",b"upright")
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(lambda _: reserve(repo,snapshot,"key","{}","fixture"),range(15)))
    assert sum(fresh for _,fresh in rows)==1 and len({aid for aid,_ in rows})==1
    with closing(repo.connect()) as con:
        assert con.execute("SELECT COUNT(*) FROM review_v3_billing").fetchone()[0]==0


def test_recover_after_dispatch_cannot_replay(tmp_path):
    import asyncio
    from serein.review.attempts import preflight
    repo = Repository(tmp_path/"offline.sqlite")
    repo.setup()
    provider = FakeProvider()
    policy = Policy(owner="owner",enabled=True,approval_reference="fixture")
    wf = Workflow(repo,policy,provider)
    wf.setup()
    snap = Snapshot("I1","owner","digest","{}","{}","{}","2026-12-20")
    repo.save(snap,b"original",b"upright")
    aid,fresh = reserve(repo,snap,"key","{}",provider.model)
    assert fresh and preflight(repo,aid,policy)
    asyncio.run(wf.recover())
    result = wf.report(snap,aid)
    assert result[0]=="unreviewed" and result[2][0]["billing"]["status"]=="unconfirmed"
    assert result[-1]=="transport_unknown"
    assert reserve(repo,snap,"key","{}",provider.model)==(aid,False)
    assert not provider.calls


def test_budget_preflight_keeps_one_reserved_dispatch(tmp_path):
    from serein.review.attempts import setup,preflight
    repo=Repository(tmp_path/"budget.sqlite")
    repo.setup()
    setup(repo)
    policy=Policy(owner="owner",enabled=True,approval_reference="fixture",
                  budget_usd=Decimal(".02"),max_call_usd=Decimal(".02"))
    keys=[]
    for i in range(2):
        sn=Snapshot(f"I{i}","owner",f"digest{i}","{}","{}","{}","2026-12-20")
        repo.save(sn,b"original",b"upright")
        keys.append(reserve(repo,sn,str(i),"{}","fixture")[0])
    assert preflight(repo,keys[0],policy) is not None
    assert preflight(repo,keys[1],policy) is None
    with closing(repo.connect()) as con:
        assert con.execute("SELECT count(*) FROM review_v3_billing").fetchone()[0]==1
        denied=con.execute("SELECT state,reason FROM review_v3_attempt WHERE id=?",(keys[1],)).fetchone()
        assert tuple(denied)==("skipped","budget_exhausted")
