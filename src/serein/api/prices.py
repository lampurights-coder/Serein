import json
from fastapi import APIRouter, HTTPException

router = APIRouter()
# Separate loopback pricing worker. No pricing calls in the GPU inference path.
from pydantic import BaseModel, Field
from urllib.request import Request, build_opener, ProxyHandler
from urllib.error import HTTPError
import re


class PartPriceRequest(BaseModel):
    inspection_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    car: str = Field(min_length=2, max_length=68)
    part: str = Field(min_length=2, max_length=60)


def price_proxy(path, payload=None):
    try:
        r = Request(
            "http://127.0.0.1:8767/" + path,
            data=json.dumps(payload).encode() if payload else None,
            headers={"Content-Type": "application/json"},
        )
        with build_opener(ProxyHandler({})).open(r, timeout=130) as response:
            return json.load(response)
    except HTTPError as err:
        try:
            detail = json.load(err)["detail"]
        except Exception:
            detail = "Pricing service returned an error"
        raise HTTPException(err.code, detail)
    except Exception:
        raise HTTPException(503, "Pricing service unavailable. Inspections are unaffected.")


@router.post("/prices", tags=["Part prices"], summary="Check one high-agreement part from a Luna report")
def part_price(body: PartPriceRequest):
    return price_proxy("quote", body.model_dump())


@router.get("/prices/health", tags=["Part prices"])
def pricing_status():
    return price_proxy("health")


@router.get("/prices/{iid}", tags=["Part prices"])
def saved_price(iid: str):
    if not re.fullmatch("[0-9a-f]{32}", iid):
        raise HTTPException(422, "Invalid report ID")
    return price_proxy("history/" + iid)
