"""Private LAN access, request size and response headers."""

from fastapi import Request
from fastapi.responses import JSONResponse
from serein.settings import MAX_UPLOAD_BYTES as MAX


async def guard(request: Request, call_next):
    if not request.client or request.client.host not in {"192.168.20.16", "192.168.10.10", "127.0.0.1"}:
        return JSONResponse({"detail": "Private service"}, 403)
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
