import os
import socket

import pytest


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    for key in ("OPENAI_API_KEY", "SEREIN_REVIEW_EXTERNAL", "SEREIN_REVIEW_OWNER_KEY"):
        monkeypatch.delenv(key, raising=False)
    database = os.environ.get("SEREIN_REVIEW_TEST_DB")
    if database and os.path.basename(os.path.realpath(database)) == "serein.sqlite3":
        pytest.fail("Review tests cannot use the live database")
    monkeypatch.setenv("SEREIN_REVIEW_TEST_DB", str(tmp_path / "offline.sqlite3"))
    connect = socket.socket.connect
    connect_ex = socket.socket.connect_ex
    getaddrinfo = socket.getaddrinfo

    def loopback_only(sock, address):
        if not isinstance(address, tuple) or address[0] not in {"127.0.0.1", "::1", "localhost"}:
            raise AssertionError("Review tests prohibit outbound connections")
        return connect(sock, address)

    def get_local_address(host,*a,**kw):
        if host not in {"127.0.0.1","::1","localhost",None}:
            raise AssertionError("Review tests prohibit external DNS")
        return getaddrinfo(host,*a,**kw)

    def local_connect_ex(sock,address):
        if not isinstance(address,tuple) or address[0] not in {"127.0.0.1","::1","localhost"}:
            raise AssertionError("Review tests prohibit outbound connections")
        return connect_ex(sock,address)

    monkeypatch.setattr(socket.socket, "connect", loopback_only)
    monkeypatch.setattr(socket.socket, "connect_ex", local_connect_ex)
    monkeypatch.setattr(socket, "getaddrinfo", get_local_address)
