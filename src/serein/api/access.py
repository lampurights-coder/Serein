"""Private owner sessions for v3 routes."""

import hashlib
import hmac
import os
import time

from fastapi import HTTPException, Request

COOKIE = "serein_review_session"


class OwnerAccess:
    def __init__(self, key, owner="owner", duration=3600, secure=True):
        if len(key) < 32:
            raise ValueError("Owner access requires a key of at least 32 characters")
        self.key = key.encode()
        self.owner = owner
        self.duration = duration
        self.secure = secure

    @classmethod
    def configured(cls):
        key = os.environ.get("SEREIN_REVIEW_OWNER_KEY")
        if not key:
            return None
        return cls(key, secure=os.environ.get("SEREIN_REVIEW_HTTP_LAN") != "1")

    def _signature(self, value):
        return hmac.new(self.key, (self.owner + ":" + value).encode(), hashlib.sha256).hexdigest()

    def issue(self, credential):
        if not hmac.compare_digest(credential.encode(), self.key):
            raise HTTPException(401, detail={"code": "owner_required", "message": "Invalid owner key"})
        expires = str(int(time.time()) + self.duration)
        return expires + "." + self._signature(expires)

    def request_token(self, token):
        return self._signature("csrf:" + token)

    @staticmethod
    def same_origin(request):
        expected = f"{request.url.scheme}://{request.url.netloc}"
        if (
            request.headers.get("origin") != expected
            or request.headers.get("sec-fetch-site") == "cross-site"
        ):
            raise HTTPException(
                403, detail={"code": "origin", "message": "Use the Serein page to make changes"}
            )

    def owner_for(self, request: Request):
        token = request.cookies.get(COOKIE, "")
        expires, dot, signature = token.partition(".")
        if (
            not dot
            or not expires.isascii()
            or not expires.isdecimal()
            or len(expires) > 12
            or int(expires) <= time.time()
            or not hmac.compare_digest(signature.encode(), self._signature(expires).encode())
        ):
            raise HTTPException(
                401, detail={"code": "owner_required", "message": "Sign in to open this inspection"}
            )
        if request.method in {"POST", "PUT", "PATCH", "DELETE"}:
            self.same_origin(request)
            supplied = request.headers.get("X-Serein-CSRF", "")
            if not hmac.compare_digest(supplied.encode(), self.request_token(token).encode()):
                raise HTTPException(403, detail={"code": "csrf", "message": "Refresh the owner session"})
        return self.owner
