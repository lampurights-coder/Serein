"""Run a loopback comparison demo backed by generated inputs."""

import argparse
from io import BytesIO
import json
import os
from pathlib import Path
from threading import Lock

from fastapi.responses import FileResponse, Response
from PIL import Image
import uvicorn

from serein.api.access import OwnerAccess
from serein.api.app import create_app
from serein.review.policy import Policy
from serein.review.provider import Outcome
from serein.storage.repository import Repository
from serein.matching.snapshot import build
from serein.review.workflow import Workflow
from .fixtures import SHAPE, two_doors


class FixtureTransport:
    model = "fixture"
    guard = Lock()

    def ready(self):
        return True

    def submit(self,client_id,targets,images):
        answers = [dict(target_id=t["target_id"],kind=t["kind"],verdict="dispute",confidence="medium",
                        displaced="na",part_code=None,reason="sticker") for t in targets]
        return Outcome(payload={"answers":answers},model=self.model)


def demo(workdir):
    if os.environ.get("SEREIN_REVIEW_TEST_MODE")!="offline":
        raise ValueError("Set SEREIN_REVIEW_TEST_MODE=offline")
    workspace=workdir.resolve(strict=True)
    data=Path("data").resolve(strict=True)
    if workspace.parent!=data or not workspace.name.startswith("review-validation."):
        raise ValueError("Use a new review-validation directory on the data drive")
    database=workspace/"fixture-server.sqlite3"
    if database.exists() or database.is_symlink():
        raise ValueError("Use a fresh test directory")
    repo=Repository(database)
    repo.setup()
    workflow=Workflow(repo,Policy(owner="fixture",enabled=True,approval_reference="offline-only"),FixtureTransport())
    workflow.setup()
    access=OwnerAccess("local-fixture-owner-key-000000000",owner="fixture",secure=False)

    async def predictor(raw,name,settings):
        with Image.open(BytesIO(raw)) as im:
            frame=im.convert("RGB").resize(SHAPE[::-1])
        parts,mask=two_doors()
        damage=[(dict(damage="scratch",score=.97,box_xywh=[0,0,*SHAPE[::-1]]),mask)]
        snapshot,upright=build(frame,({"parts_sam":parts},parts,{"damage_sam":damage,"swin":damage}),raw,0)
        return {"fixture":True},snapshot,upright

    app=create_app(repo,access,predictor,workflow=workflow)
    root=Path(__file__).resolve().parents[2]/"web"
    app.add_api_route("/serein",lambda:FileResponse(root/"comparison.html"),include_in_schema=False)
    app.add_api_route("/serein/comparison.js",lambda:FileResponse(root/"comparison.js"),include_in_schema=False)

    def photo():
        out=BytesIO()
        Image.new("RGB",SHAPE[::-1],(38,71,92)).save(out,"JPEG")
        return Response(out.getvalue(),media_type="image/jpeg")

    app.add_api_route("/sample.jpg",photo,include_in_schema=False)
    return app


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host",choices=("127.0.0.1",),default="127.0.0.1")
    parser.add_argument("--port",type=int,default=8876)
    parser.add_argument("--workdir",type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps({"owner_key":"local-fixture-owner-key-000000000","sample":"/sample.jpg","provider":"fixture"}),flush=True)
    uvicorn.run(demo(args.workdir),host=args.host,port=args.port)
