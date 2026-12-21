from fastapi import FastAPI, Depends
from fastapi.testclient import TestClient

from src.review.access import COOKIE, OwnerAccess


def test_owner_expiry_and_same_origin():
    access = OwnerAccess("a" * 32, secure=False)
    app = FastAPI()
    app.post("/test")(lambda owner=Depends(access.owner_for): owner)
    client = TestClient(app)
    assert client.post("/test").status_code == 401
    client.cookies.set(COOKIE, access.issue("a" * 32))
    assert client.post("/test", headers={"origin": "http://wrong.test"}).status_code == 403
    assert client.post("/test", headers={"origin": "http://testserver"}).status_code == 403
    token = access.request_token(client.cookies.get(COOKIE))
    assert client.post("/test", headers={"origin": "http://testserver","X-Serein-CSRF":token}).json() == "owner"
    client.cookies.set(COOKIE, OwnerAccess("a" * 32, duration=-1).issue("a" * 32))
    assert client.post("/test", headers={"origin": "http://testserver"}).status_code == 401
