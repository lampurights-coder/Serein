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
    if (folder/"result.json").exists():
        return "Saved"
    return "Requested" if (folder/"request.id").exists() else "Ready"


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
def inputs(prefix):
    source,image,parts,damage=engine.load_archive(prefix)
    data,overlay=engine.prepare(image,parts,damage)
    body=engine.request_body(data,(image,overlay))
    urls=[entry["image_url"] for entry in body["input"][0]["content"][1:]]
    token=hashlib.sha256(json.dumps(body,sort_keys=True).encode()).hexdigest()
    return source,data,image,overlay,urls,token,parts,damage


def resolve(uid):
    info=catalog.get(uid)
    if not info:
        raise HTTPException(404,"Refresh the inspection list.")
    return inputs(info["day"]+"/"+uid)


@app.get("/preview/{uid}")
def preview(uid: str):
    _,data,image,_,urls,token,parts,damage=resolve(uid)
    path=root/"state"/uid/"result.json"
    return dict(data=data,images=urls,token=token,status=status(uid),
                masks={k:v["segment"] for k,v in damage.items()},
                panels={Path(k).stem:v["segment"] for k,v in parts.items()},
                frame=image.size,
                report=engine.cached_report(path,data) if path.exists() else None)


@app.post("/assess/{uid}")
def run(uid: str, request: Request):
    if request.headers.get("origin") != str(request.base_url).rstrip("/"):
        raise HTTPException(403,"Open the local viewer to submit.")
    source,data,image,overlay,_,token,_,_=resolve(uid)
    if request.headers.get("x-preview")!=token:
        raise HTTPException(409,"Preview changed. Reload before requesting review.")
    if not guard.acquire(blocking=False):
        raise HTTPException(409,"Another assessment is running.")
    try:
        folder=root/"state"/uid
        folder.mkdir(parents=True,exist_ok=True,mode=0o700)
        if status(uid)=="Requested":
            raise HTTPException(409,"Already requested. No second call allowed.")
        key=None
        if status(uid)=="Ready" and data["targets"]:
            keyfile=engine.CONFIG/"openai.key"
            if not keyfile.exists() or keyfile.stat().st_mode & 0o077:
                raise HTTPException(503,"Check provider key configuration.")
            key=keyfile.read_text().strip()
        try:
            return engine.assess(folder,source,data,(image,overlay),key)
        except Exception:
            raise HTTPException(502,"No valid result. No automatic retry was made.") from None
    finally:
        guard.release()
