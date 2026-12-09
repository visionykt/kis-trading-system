"""Week 13 모의투자 계좌 권한 종단 검증 (EC2 에서 실행: 실제 API · 클라우드 DB · KIS 모의서버).

  cd ~/mini_trading_system/backend && set -a && . ../.env && set +a && ../.venv/bin/python verify_rbac.py

1) 관리자: 테스트 사용자 w13_alice / w13_bob 생성, 모의계좌 2개 등록 · 연결
   - 계좌 A = 서버 .env 의 모의투자 계좌(KIS_CANO-KIS_ACNT_PRDT_CD) → alice
   - 계좌 B = 99999999-01 더미(실계좌 아님, 키 없음) → bob
2) alice 는 /api/login 으로 로그인해 본인 계좌 목록 · 잔고만 보이고, bob 의 계좌 ID 를 직접 넣으면 403 인지 확인한다.

관리자 토큰은 비밀번호 대신 서버의 JWT_SECRET 으로 발급한다(관리자 비밀번호를 스크립트에 두지 않기 위해).
테스트 사용자의 비밀번호는 실행마다 무작위로 바꾸고 출력하지 않는다. 계좌번호는 가려서 출력한다.
"""
import os
import secrets
import sys

import requests

import db
import security

API = os.environ.get("VERIFY_API", "http://127.0.0.1/api")
DUMMY = ("99999999-01", "W13 테스트 더미 계좌 (실계좌 아님)")
results: list[tuple[str, bool, str]] = []


def mask(n: str) -> str:
    return n[:2] + "****" + n[-4:] if n else n


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}")


def call(method: str, path: str, token: str | None = None, **kw) -> requests.Response:
    h = {"Authorization": f"Bearer {token}"} if token else {}
    return requests.request(method, API + path, headers=h, timeout=30, **kw)


def ensure_user(conn, username: str) -> tuple[int, str]:
    pw = secrets.token_urlsafe(18)
    row = conn.execute(
        "INSERT INTO users (username, password_hash, role) VALUES (%s, %s, 'user') "
        "ON CONFLICT (username) DO UPDATE SET password_hash = EXCLUDED.password_hash RETURNING id",
        (username, security.hash_password(pw))).fetchone()
    return row[0], pw


def ensure_account(admin_tok: str, number: str, name: str) -> int:
    r = call("POST", "/admin/accounts", admin_tok, json={"account_number": number, "account_name": name})
    if r.status_code == 201:
        return r.json()["id"]
    assert r.status_code == 409, r.text
    return next(a["id"] for a in call("GET", "/accounts", admin_tok).json() if a["account_number"] == number)


def main() -> int:
    if os.environ.get("KIS_ENV", "").lower() not in ("mock", "paper", "vts"):
        sys.exit("KIS_ENV=mock 이 아닙니다. 실전 환경에서는 실행하지 않습니다.")
    mock_acct = f"{os.environ['KIS_CANO']}-{os.environ['KIS_ACNT_PRDT_CD']}"

    with db.connect() as conn:
        admin_id = conn.execute("SELECT id FROM users WHERE username = 'admin' AND role = 'admin'").fetchone()[0]
        alice_id, alice_pw = ensure_user(conn, "w13_alice")
        bob_id, bob_pw = ensure_user(conn, "w13_bob")
    admin_tok, _ = security.create_access_token(admin_id, "admin", "admin")

    print("== 1. 관리자: 계좌 등록 · 연결")
    a_id = ensure_account(admin_tok, mock_acct, "모의투자 계좌 (서버 설정)")
    b_id = ensure_account(admin_tok, *DUMMY)
    print(f"   계좌 A id={a_id} {mask(mock_acct)} → w13_alice(id={alice_id}) / 계좌 B id={b_id} {mask(DUMMY[0])} → w13_bob(id={bob_id})")
    for acc, uid in ((a_id, alice_id), (b_id, bob_id)):
        check(f"admin 연결 account {acc} → user {uid}", call("POST", f"/admin/accounts/{acc}/users/{uid}", admin_tok).status_code == 201)
    # 검증 전제: alice 는 B 에, bob 은 A 에 연결돼 있지 않아야 한다
    call("DELETE", f"/admin/accounts/{b_id}/users/{alice_id}", admin_tok)
    call("DELETE", f"/admin/accounts/{a_id}/users/{bob_id}", admin_tok)

    print("== 2. 로그인 (실제 /api/login)")
    r = call("POST", "/login", json={"username": "w13_alice", "password": alice_pw})
    check("alice 로그인 200 · role=user", r.status_code == 200 and r.json().get("role") == "user", f"HTTP {r.status_code}")
    alice = r.json()["access_token"]
    bob = call("POST", "/login", json={"username": "w13_bob", "password": bob_pw}).json()["access_token"]
    check("틀린 비밀번호 401", call("POST", "/login", json={"username": "w13_alice", "password": "wrong-pw"}).status_code == 401)

    print("== 3. 본인 계좌만 보인다")
    r = call("GET", "/accounts", alice)
    ids = [a["id"] for a in r.json()]
    check("alice /accounts = [A] 만", r.status_code == 200 and ids == [a_id], f"ids={ids}")
    check("alice /accounts/A 200", call("GET", f"/accounts/{a_id}", alice).status_code == 200)
    r = call("GET", f"/accounts/{a_id}/balance", alice)
    ok = r.status_code == 200 and "summary" in r.json()
    check("alice /accounts/A/balance 200 (KIS 모의 잔고)", ok,
          f"HTTP {r.status_code}" + (f" · 총평가 {r.json()['summary']['total_evaluation']:,}원 · 보유 {len(r.json()['holdings'])}종목" if ok else f" {r.text[:120]}"))

    print("== 4. 타인 계좌 ID 직접 요청 → 백엔드 403")
    for path in (f"/accounts/{b_id}", f"/accounts/{b_id}/balance", "/accounts/987654"):
        r = call("GET", path, alice)
        check(f"alice GET {path} → 403", r.status_code == 403, f"HTTP {r.status_code} {r.json().get('detail', {}).get('message', '') if r.headers.get('content-type','').startswith('application/json') else ''}")
    check("bob GET /accounts/A/balance → 403", call("GET", f"/accounts/{a_id}/balance", bob).status_code == 403)
    check("bob /accounts = [B] 만", [a["id"] for a in call("GET", "/accounts", bob).json()] == [b_id])

    print("== 5. 관리자 기능 · 서버 계좌 잔고는 일반 사용자 금지")
    check("alice GET /kis/balance → 403", call("GET", "/kis/balance", alice).status_code == 403)
    check("alice POST /admin/accounts → 403", call("POST", "/admin/accounts", alice, json={"account_number": "11111111-01", "account_name": "x"}).status_code == 403)
    check("alice 자기 자신을 B 에 연결 시도 → 403", call("POST", f"/admin/accounts/{b_id}/users/{alice_id}", alice).status_code == 403)
    check("토큰 없음 /accounts → 401", call("GET", "/accounts").status_code == 401)
    check("위조 토큰 → 401", call("GET", "/accounts", alice[:-4] + "AAAA").status_code == 401)
    r = call("GET", "/accounts", admin_tok)
    check("admin /accounts 는 전체(A, B 포함)", {a_id, b_id} <= {a["id"] for a in r.json()})

    n_fail = sum(not ok for _, ok, _ in results)
    print(f"\n결과: {len(results) - n_fail}/{len(results)} PASS")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
