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

app = FastAPI(openapi_url=None, docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1","localhost"])
guard = Lock()
root = engine.HERE
catalog = {}
active_inspection = None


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
    if uid == active_inspection:
        return "Running"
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
    _,data,image,_,urls,token,panels,damage=resolve(uid, full_area_percent)
    path=root/"state"/uid/"result.json"
    return dict(data=data,images=urls,token=token,status=status(uid),
                masks={k:v["segment"] for k,v in damage.items()},
                panels=panels,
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
    global active_inspection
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
    if not guard.acquire(blocking=False):
        raise HTTPException(409,"Another assessment is running.")
    try:
        folder=root/"state"/uid
        folder.mkdir(parents=True,exist_ok=True,mode=0o700)
        previous_status = status(uid)
        if previous_status in RETRYABLE and not options.retry:
            raise HTTPException(409,"Use Retry assessment to confirm another paid call.")
        if previous_status == "Running":
            raise HTTPException(409,"An assessment is already running.")
        key=None
        if (previous_status!="Saved" or options.retry) and data["targets"]:
            try:
                key=engine.provider_key(route)
            except OSError:
                raise HTTPException(503,"Check provider key configuration.") from None
        try:
            active_inspection = uid
            return engine.assess(folder,source,data,(image,overlay),key,route=route,
                                 max_output_tokens=options.max_output_tokens,
                                 retry=options.retry and (previous_status in RETRYABLE or previous_status == "Saved"))
        except TimeoutException:
            raise HTTPException(504,"The provider timed out. No retry was sent.") from None
        except Exception:
            raise HTTPException(502,"No valid result. No automatic retry was made.") from None
    finally:
        active_inspection = None
        guard.release()
