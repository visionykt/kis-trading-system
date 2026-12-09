"""Week 13 계좌 권한(RBAC): 화면이 아니라 백엔드에서 타인 계좌를 403 으로 막는지 — 가짜 DB 로 검증한다.

실제 DB · KIS 모의서버를 쓰는 종단 검증은 backend/verify_rbac.py (EC2 에서 실행).
"""
import sys
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import auth
import db
import kis
from main import app

ALICE = {"id": 2, "username": "alice", "role": "user"}
ADMIN = {"id": 1, "username": "admin", "role": "admin"}
ACCOUNTS = {10: ("12345678-01", "alice 모의계좌"), 20: ("99999999-01", "bob 더미계좌")}
LINKS = {(2, 10)}  # alice -> 10 만 연결


class FakeConn:
    def __init__(self):
        self.calls = []

    def execute(self, sql, params=()):
        self.calls.append(sql)
        self._row = None
        if "FROM user_accounts WHERE user_id" in sql:
            self._row = (1,) if tuple(params) in LINKS else None
        elif "FROM accounts WHERE id" in sql:
            a = ACCOUNTS.get(params[0])
            self._row = (params[0], a[0], a[1], datetime(2026, 12, 3)) if a else None
        return self

    def fetchone(self):
        return self._row


@contextmanager
def fake_connect():
    yield FakeConn()


def test_user_own_account_ok():
    assert auth.load_account(FakeConn(), ALICE, 10)["account_number"] == "12345678-01"


@pytest.mark.parametrize("account_id", [20, 999])  # 남의 계좌, 없는 계좌
def test_user_other_or_missing_account_is_403(account_id):
    """없는 계좌도 403 이라 ID 를 바꿔 넣어 보며 계좌 존재 여부를 알아낼 수 없다."""
    with pytest.raises(HTTPException) as e:
        auth.load_account(FakeConn(), ALICE, account_id)
    assert e.value.status_code == 403


def test_admin_sees_any_account_and_404_for_missing():
    assert auth.load_account(FakeConn(), ADMIN, 20)["id"] == 20
    with pytest.raises(HTTPException) as e:
        auth.load_account(FakeConn(), ADMIN, 999)
    assert e.value.status_code == 404


@pytest.fixture
def as_alice(monkeypatch):
    monkeypatch.setenv("KIS_ENV", "mock")
    monkeypatch.setenv("KIS_CANO", "12345678")
    monkeypatch.setenv("KIS_ACNT_PRDT_CD", "01")
    app.dependency_overrides[auth.current_user] = lambda: ALICE
    with patch.object(db, "connect", fake_connect):
        yield TestClient(app)
    app.dependency_overrides.clear()


def test_balance_own_account(as_alice):
    with patch.object(kis, "get_balance", return_value={"summary": {"cash": 1}, "holdings": []}) as g:
        r = as_alice.get("/accounts/10/balance")
    assert r.status_code == 200 and r.json()["account"]["id"] == 10 and g.call_count == 1


def test_balance_other_users_account_403_without_kis_call(as_alice):
    with patch.object(kis, "get_balance") as g:
        r = as_alice.get("/accounts/20/balance")
    assert r.status_code == 403 and g.call_count == 0


def test_balance_blocked_on_real_server(as_alice, monkeypatch):
    monkeypatch.setenv("KIS_ENV", "real")
    with patch.object(kis, "get_balance") as g:
        r = as_alice.get("/accounts/10/balance")
    assert r.status_code == 403 and g.call_count == 0


def test_balance_account_without_server_key_409(as_alice, monkeypatch):
    monkeypatch.setenv("KIS_CANO", "55555555")  # 서버 키가 가리키는 계좌와 다르면 엉뚱한 잔고를 돌려주지 않는다
    with patch.object(kis, "get_balance") as g:
        r = as_alice.get("/accounts/10/balance")
    assert r.status_code == 409 and g.call_count == 0


@pytest.mark.parametrize("method,path,body", [
    ("get", "/admin/users", None),
    ("post", "/admin/users", {"username": "mallory", "password": "x" * 10}),
    ("post", "/admin/accounts", {"account_number": "11111111-01", "account_name": "x"}),
    ("post", "/admin/accounts/20/users/2", None),
    ("delete", "/admin/accounts/10/users/2", None),
])
def test_admin_endpoints_forbidden_for_user(as_alice, method, path, body):
    r = getattr(as_alice, method)(path, **({"json": body} if body else {}))
    assert r.status_code == 403


def test_account_number_format_validated():
    app.dependency_overrides[auth.current_user] = lambda: ADMIN
    try:
        r = TestClient(app).post("/admin/accounts", json={"account_number": "1234", "account_name": "x"})
        assert r.status_code == 422
    finally:
        app.dependency_overrides.clear()
