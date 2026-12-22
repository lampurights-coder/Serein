"""Private LAN access, request size and response headers."""

from ipaddress import IPv4Address, IPv4Network
import re

from fastapi import Request
from fastapi.responses import JSONResponse, RedirectResponse
from serein.settings import MAX_UPLOAD_BYTES as MAX


TRUSTED_CLIENTS = {"192.168.20.16", "192.168.10.10", "127.0.0.1"}
LAN_NETWORKS = (IPv4Network("192.168.10.0/24"), IPv4Network("192.168.20.0/24"))
LAN_PAGES = {"/", "/serein", "/parts", "/fusion", "/health", "/logo.png"}
LAN_PAGES.update({"/serein/compare", "/serein/comparison.js", "/serein/luna-photo.js", "/v3/session"})
LAN_PREDICTIONS = {"/predict", "/predict/fusion", "/v3/inspections"}
LAN_INSPECTION = re.compile(
    r"/v3/inspections/[a-f0-9]{32}"
    r"(?:/(?:baseline|original|groups|pick|panels/[^/]+/(?:tiles|damage)|findings/[^/]+/image))?"
)


def is_trusted(request: Request) -> bool:
    return request.client is not None and request.client.host in TRUSTED_CLIENTS


def is_lan(request: Request) -> bool:
    if request.client is None:
        return False
    try:
        address = IPv4Address(request.client.host)
    except ValueError:
        return False
    return any(address in subnet for subnet in LAN_NETWORKS)


async def guard(request: Request, call_next):
    if not is_trusted(request):
        if not is_lan(request):
            return JSONResponse({"detail": "Private service"}, 403)
        path = request.url.path
        method = request.method
        if method in {"GET", "HEAD"} and path in {"/", "/serein"}:
            return RedirectResponse("/fusion")
        if not (
            (method in {"GET", "HEAD"} and (path in LAN_PAGES or LAN_INSPECTION.fullmatch(path)))
            or (method == "POST" and path in LAN_PREDICTIONS)
        ):
            return JSONResponse({"detail": "This route is restricted to the owner workstation"}, 403)
    if request.method == "POST":
        origin = request.headers.get("origin")
        if origin and origin != "http://" + request.headers.get("host", ""):
            return JSONResponse({"detail": "Use the local upload page."}, 403)
        n = request.headers.get("content-length", "")
        if (
            not n.isdigit()
            or len(n) > 10
            or int(n) > MAX + 65536
            or "transfer-encoding" in request.headers
        ):
            return JSONResponse({"detail": "Send an image up to 16 MiB with a content length."}, 413)
    res = await call_next(request)
    res.headers["Cache-Control"] = "no-store"
    res.headers["X-Content-Type-Options"] = "nosniff"
    res.headers["X-Frame-Options"] = "DENY"
    return res
