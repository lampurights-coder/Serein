"""Local assessment viewer. Launch on loopback only."""
import hashlib
import json
import os
import re
import sqlite3
from contextlib import closing
from functools import lru_cache
from threading import Lock
from pathlib import Path

from dotenv import dotenv_values
from httpx import TimeoutException
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from minio import Minio
from starlette.middleware.trustedhost import TrustedHostMiddleware
import assess as engine
import visual_review

app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1","localhost"])
guard = Lock()
root = engine.HERE
catalog = {}
active = set()


@app.get("/health")
def health():
    with guard:
        return {"status":"ready", "in_flight":len(active), "capacity":8, "local_fallback":True}



@app.middleware("http")
async def private(request: Request, call_next):
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
    return response


@app.get("/")
def home():
    return FileResponse(root/"viewer.html")


def names():
    # Filenames and timestamps are optional. The actual evidence comes only from MinIO.
    try:
        uri = (root.parent/"data/serein.sqlite3").as_uri()+"?mode=ro"
        with closing(sqlite3.connect(uri,uri=True)) as db:
            return {key:(Path(name or "").name, created) for key,name,created in db.execute(
                "SELECT manifest_key,json_extract(baseline_json,'$.name'),created_time "
                "FROM review_v3_inspection JOIN review_v3_archive USING(inspection_id) "
                "WHERE manifest_key IS NOT NULL")}
    except sqlite3.Error:
        return {}


def status(uid):
    folder=root/"state"/uid
    if uid in active:
        return "Running"
    if (folder/"pending-links.json").exists():
        return "Sync pending"
    if (folder/"result.json").exists():
        return "Saved"
    receipt = folder/"receipt.json"
    if receipt.exists():
        try:
            if json.loads(receipt.read_text()).get("status") == "completed":
                return "Validation failed"
        except (OSError, ValueError):
            pass
        return "Incomplete"
    return "Interrupted" if (folder/"request.id").exists() else "Ready"


@app.get("/inspections")
def inspections():
    global catalog
    env = {**dotenv_values(engine.CONFIG/"minio.env"), **os.environ}
    client = Minio(env["SEREIN_MINIO_ENDPOINT"], secure=False, region="us-east-1",
                   access_key=env["MINIO_ROOT_USER"], secret_key=env["MINIO_ROOT_PASSWORD"])
    labels=names()
    records={}
    for obj in client.list_objects(env["SEREIN_MINIO_BUCKET"], recursive=True):
        key=obj.object_name
        match=re.fullmatch(r"([0-9]{4}/[0-9]{2}/[0-9]{2})/([a-f0-9]{32})/image\.png",key)
        if not match:
            continue
        day,uid=match.groups()
        name,created=labels.get(key,("",obj.last_modified.isoformat()))
        records[uid]=dict(id=uid,day=day,name=name or uid[:12],date=created,status=status(uid))
    catalog=records
    return sorted(records.values(),key=lambda item:item["date"],reverse=True)


@lru_cache(maxsize=2)
def inputs(prefix, cutoff):
    source,image,parts,damage=engine.load_archive(prefix)
    data,overlay,panels=engine.prepare_with_panels(image,parts,damage,full_area_percent=cutoff)
    engine.attach_context(data, source)
    body=engine.request_body(data,(image,overlay))
    urls=[entry["image_url"] for entry in body["input"][0]["content"][1:]]
    token=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
    return source,data,image,overlay,urls,token,{Path(k).stem:engine.mask_spans(m) for k,m in panels.items()},damage


def resolve(uid, full_area_percent=None):
    info=catalog.get(uid)
    if not info:
        raise HTTPException(404,"Refresh the inspection list.")
    try:
        cutoff = engine.area_cutoff(full_area_percent)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    return inputs(info["day"]+"/"+uid, cutoff)


@app.get("/preview/{uid}")
def preview(uid: str, full_area_percent: float | None = None):
    # Manual edits can also arrive directly at the standalone container.
    inputs.cache_clear()
    _,data,image,_,urls,token,panels,damage=resolve(uid, full_area_percent)
    path=root/"state"/uid/"result.json"
    reviews = {}
    for t in data["targets"]:
        if t["label"] == "missing part":
            fid = t["id"]
            cached = visual_review.cache_path(path.parent,fid,image,damage[fid]["segment"])
            if cached.exists():
                reviews[fid] = json.loads(cached.read_text())
    return dict(data=data,images=urls,token=token,status=status(uid),visual_reviews=reviews,
                masks={k:v["segment"] for k,v in damage.items()},
                panels=panels, failures=engine.diagnostics.history(path.parent),
                frame=image.size, provider=engine.provider(),
                report=engine.cached_report(path,data) if path.exists() else None)


RETRYABLE = {"Validation failed", "Incomplete", "Interrupted"}


class AssessmentOptions(BaseModel):
    retry: bool = False
    full_area_percent: float | None = Field(None, gt=0, le=100)
    provider: str | None = None
    max_output_tokens: int | None = Field(None, strict=True, ge=1, le=128_000)


@app.post("/assess/{uid}")
def run(uid: str, request: Request, options: AssessmentOptions | None = None):
    if request.headers.get("origin") != str(request.base_url).rstrip("/"):
        raise HTTPException(403,"Open the local viewer to submit.")
    options = options or AssessmentOptions()
    source,data,image,overlay,_,token,_,_=resolve(uid, options.full_area_percent)
    if request.headers.get("x-preview")!=token:
        raise HTTPException(409,"Preview changed. Reload before requesting review.")
    try:
        route = engine.provider(options.provider)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from None
    with guard:
        if uid in active:
            raise HTTPException(409,"An assessment is already running.")
        if len(active) >= 8:
            raise HTTPException(429,"Assessment capacity reached.")
        previous_status = status(uid)
        active.add(uid)
    try:
        folder=root/"state"/uid
        folder.mkdir(parents=True,exist_ok=True,mode=0o700)
        if previous_status in RETRYABLE and not options.retry:
            raise HTTPException(409,"Use Retry assessment to confirm another paid call.")
        if previous_status == "Running":
            raise HTTPException(409,"An assessment is already running.")
        key=None
        if previous_status!="Sync pending" and (previous_status!="Saved" or options.retry) and (data["targets"] or data["automatic"] or data.get("provisional") or data.get("conflicts")):
            try:
                key=engine.provider_key(route)
            except OSError:
                key=None
        try:
            result = engine.assess(folder,source,data,(image,overlay),key,route=route,
                                 max_output_tokens=options.max_output_tokens,
                                 retry=options.retry and (previous_status in RETRYABLE or previous_status == "Saved"))
            if result.get("moves") or result.get("merges") or any(r.get("missing_parts") for r in result["recommendations"]):
                inputs.cache_clear()
            return result
        except TimeoutException:
            raise HTTPException(504,"The provider timed out. No retry was sent.") from None
        except Exception:
            if (folder/"pending-links.json").exists():
                inputs.cache_clear()
                raise HTTPException(503,"Result saved. Refresh and resume MinIO sync without another paid call.") from None
            failures = engine.diagnostics.history(folder)
            if failures and (folder / "failure.json").exists():
                latest = failures[0]
                raise HTTPException(502, f"{latest['stage']} / {latest['reason']} No automatic retry.") from None
            raise HTTPException(502,"No valid result. No automatic retry was made.") from None
    finally:
        with guard:
            active.discard(uid)


class MissingNames(BaseModel):
    names: list[str]
    full_area_percent: float


@app.post("/missing/{uid}/{fid}")
def name_vacancy(uid: str, fid: str, request: Request, chosen: MissingNames):
    if request.headers.get("origin") != str(request.base_url).rstrip("/"):
        raise HTTPException(403, "Use the local viewer.")
    source,data,_,_,_,token,_,_ = resolve(uid, chosen.full_area_percent)
    if request.headers.get("x-preview") != token:
        raise HTTPException(409, "Refresh the inspection first.")
    names = list(dict.fromkeys(chosen.names))
    if not names or any(n not in data["allowed_missing"] for n in names):
        raise HTTPException(422, "Select existing part names.")
    target = next((t for t in data["targets"] if t["id"]==fid and t["label"]=="missing part"), None)
    if target is None:
        raise HTTPException(422, "Select a missing region.")
    folder = root/"state"/uid
    folder.mkdir(parents=True,exist_ok=True,mode=0o700)
    try:
        with engine.FileLock(folder/"assessment.lock", timeout=0, mode=0o600):
            if (folder/"pending-links.json").exists():
                raise HTTPException(409, "Finish the pending sync first.")
            path = folder/"result.json"
            report = json.loads(path.read_text()) if path.exists() else {"recommendations":[]}
            rec = next((r for r in report["recommendations"] if r["id"]==fid),None)
            if path.exists() and not rec:
                raise HTTPException(409, "This region already belongs to another finding.")
            import httpx
            payload = dict(inspection=catalog[uid]["day"]+"/"+uid, finding_id=fid,
                           names=names, expected_names=target.get("missing_parts", []))
            try:
                response = httpx.put("http://127.0.0.1:8777/missing-components",
                                     json=payload, timeout=35, trust_env=False)
            except httpx.RequestError:
                raise HTTPException(503,"Cannot reach assessment container. Refresh before retrying.") from None
            finally:
                inputs.cache_clear()
            if response.status_code != 200:
                raise HTTPException(response.status_code, response.json().get("error","Save failed."))
            if rec:
                rec.setdefault("missing_by_finding",{})[fid] = names
                rec.update(label=names[0],missing_parts=names,action="replace",points=None,total=None,
                           reason="Manual selection saved in MinIO. No absent part mask.")
                engine._save_report(folder,source,report,{},[],[])
            return {"missing_parts":names}
    except (engine.LockTimeout,ValueError):
        raise HTTPException(409, "Inspection changed or busy. Refresh first.") from None


class VisualOptions(BaseModel):
    provider: str
    full_area_percent: float


@app.post("/visual-review/{uid}/{fid}")
def visual_check(uid: str, fid: str, request: Request, options: VisualOptions):
    if request.headers.get("origin") != str(request.base_url).rstrip("/"):
        raise HTTPException(403,"Use the local viewer.")
    _,data,image,_,_,token,_,damage=resolve(uid,options.full_area_percent)
    if request.headers.get("x-preview")!=token:
        raise HTTPException(409,"Refresh the inspection first.")
    if not any(t["id"]==fid and t["label"]=="missing part" for t in data["targets"]):
        raise HTTPException(422,"Select a missing region.")
    folder=root/"state"/uid
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    try:
        route=engine.provider(options.provider)
        with engine.FileLock(folder/"assessment.lock",timeout=0,mode=0o600):
            return visual_review.review(folder,fid,image,damage[fid]["segment"],
                                        data["allowed_missing"],route,engine.provider_key(route))
    except engine.LockTimeout:
        raise HTTPException(409,"An inspection is already running.") from None
    except Exception:
        raise HTTPException(502,"No validated visual response. No automatic retry.") from None
