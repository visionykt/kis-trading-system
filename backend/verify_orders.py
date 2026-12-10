"""Week 13 모의투자 주문 생명주기 종단 검증 (EC2 · 장중 09:00~15:20 KST 에 실행).

  cd ~/mini_trading_system/backend && set -a && . ../.env && set +a && ../.venv/bin/python verify_orders.py

w13_alice(일반 사용자)가 실제 /api 로 본인 모의계좌에 주문한다 (verify_rbac.py 로 계좌 A 연결이 끝나 있어야 함).
 1) 호가 단위 오류 재현: 호가에 안 맞는 가격(tick_policy=raw) → KIS 거부 → paper_orders 'rejected'
 2) 보정 주문: 같은 가격을 tick_policy=adjust → 매수 내림 보정 · 접수 (체결 안 되게 현재가 -15%)
 3) 정정: 가격 한 호가 더 낮게 → 원주문 'replaced', 새 주문번호
 4) 취소: 정정 주문 취소 → 'cancelled'   / bob 이 alice 주문 취소 시도 → 403
 5) 체결: 시장가 1주 매수(ref_price=신호 시점 현재가) → 체결 동기화 → 잔고 정합(내부 1 = 증권사 1)
 6) 청산: 시장가 1주 매도 → 동기화 → 정합(0 = 0) → 슬리피지(백테 가정가 vs 실제 체결가)
 7) WebSocket 체결통보: 위 주문들의 통보가 order_notices 에 들어왔는지 (KIS_HTS_ID 가 있을 때)
"""
import os
import subprocess
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

import db
import kis
import security

API = os.environ.get("VERIFY_API", "http://127.0.0.1/api")
SYMBOL = os.environ.get("VERIFY_SYMBOL", "005930")
results: list[tuple[str, bool]] = []


def check(name: str, ok: bool, detail: str = "") -> bool:
    results.append((name, ok))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)
    return ok


def call(method: str, path: str, token: str, **kw):
    r = requests.request(method, API + path, headers={"Authorization": f"Bearer {token}"}, timeout=30, **kw)
    try:
        return r.status_code, r.json()
    except ValueError:
        return r.status_code, r.text


def token_for(conn, username: str) -> str:
    uid, role = conn.execute("SELECT id, role FROM users WHERE username = %s", (username,)).fetchone()
    return security.create_access_token(uid, username, role)[0]


def main() -> int:
    if not kis.is_mock():
        sys.exit("KIS_ENV=mock 이 아닙니다. 실전 환경에서는 실행하지 않습니다.")
    now = datetime.now(ZoneInfo("Asia/Seoul"))
    if now.weekday() >= 5 or not ("0900" <= now.strftime("%H%M") <= "1520"):
        sys.exit(f"장중(평일 09:00~15:20 KST)에만 실행합니다. 지금 {now:%a %H:%M} KST")

    acct_no = f"{os.environ['KIS_CANO']}-{os.environ['KIS_ACNT_PRDT_CD']}"
    with db.connect() as conn:
        acc = conn.execute("SELECT id FROM accounts WHERE account_number = %s", (acct_no,)).fetchone()
        if not acc:
            sys.exit("서버 모의계좌가 accounts 에 없습니다. verify_rbac.py 를 먼저 실행하세요.")
        acc_id = acc[0]
        alice, bob = token_for(conn, "w13_alice"), token_for(conn, "w13_bob")
    base = f"/accounts/{acc_id}/orders"

    listener = None
    service_on = subprocess.run(["systemctl", "is-active", "--quiet", "mts-fills"]).returncode == 0
    if not os.environ.get("KIS_HTS_ID"):
        print("KIS_HTS_ID 없음 → WebSocket 체결통보 검증은 건너뜀", flush=True)
    elif service_on:
        listener = "service"  # 장중 상시 수신기(mts-fills)가 이미 구독 중 — 같은 앱키로 두 번 접속하지 않는다
        print("mts-fills 서비스가 체결통보를 수신 중", flush=True)
    else:
        listener = subprocess.Popen([sys.executable, "fill_listener.py", "--seconds", "150"])
        time.sleep(4)  # 구독 완료 대기

    px = kis.get_stock_price(SYMBOL)["price"]
    tick = kis.tick_size(px)
    far = kis.round_to_tick(int(px * 0.85), "buy")       # 체결되지 않을 지정가 (하한가 -30% 안쪽)
    off = far + max(1, tick // 3)                         # 호가 단위에 안 맞는 가격
    print(f"== {SYMBOL} 현재가 {px:,} · 호가단위 {tick} · 지정가 {far:,} · 오류가격 {off:,}", flush=True)

    print("== 1. 호가 단위 오류 재현 (raw)")
    s, b = call("POST", base, alice, json={"symbol": SYMBOL, "side": "buy", "order_type": "limit", "quantity": 1,
                                           "price": off, "tick_policy": "raw"})
    check("호가 미준수 가격 → KIS 거부 400", s == 400, f"HTTP {s} {b.get('msg_cd') if isinstance(b, dict) else ''} {b.get('message') if isinstance(b, dict) else b}")
    with db.connect() as conn:
        row = conn.execute("SELECT status, price, kis_msg FROM paper_orders WHERE account_id = %s ORDER BY id DESC LIMIT 1",
                           (acc_id,)).fetchone()
    check("거부 주문도 DB 기록 (status=rejected)", row and row[0] == "rejected" and row[1] == off, f"{row}")

    print("== 2. 보정 주문 (adjust)")
    s, o1 = call("POST", base, alice, json={"symbol": SYMBOL, "side": "buy", "order_type": "limit", "quantity": 1,
                                            "price": off, "tick_policy": "adjust"})
    check("보정 주문 접수 201", s == 201 and o1.get("status") == "accepted",
          f"HTTP {s} 요청 {off:,} → 전송 {o1.get('price') if isinstance(o1, dict) else o1} · 주문번호 {o1.get('order_no') if isinstance(o1, dict) else ''}")
    if s != 201:
        return finish(listener)
    check("보정 가격 = 매수 내림", o1["price"] == far and kis.is_valid_tick(o1["price"]))

    print("== 3. 정정")
    time.sleep(1)
    s, o2 = call("POST", f"{base}/{o1['id']}/revise", alice, json={"price": far - tick})
    check("정정 접수 201 · 새 주문번호", s == 201 and o2.get("order_no") and o2["order_no"] != o1["order_no"],
          f"HTTP {s} {o2 if s != 201 else o2['order_no']}")
    live = o2 if s == 201 else o1

    print("== 4. 취소 (타인 403 먼저)")
    s, _ = call("POST", f"{base}/{live['id']}/cancel", bob)
    check("bob 이 alice 주문 취소 → 403", s == 403, f"HTTP {s}")
    time.sleep(1)
    s, oc = call("POST", f"{base}/{live['id']}/cancel", alice)
    check("취소 접수 201", s == 201 and oc.get("status") == "accepted", f"HTTP {s} {oc if s != 201 else oc['order_no']}")

    print("== 5. 체결: 시장가 1주 매수")
    ref_buy = kis.get_stock_price(SYMBOL)["price"]
    s, ob = call("POST", base, alice, json={"symbol": SYMBOL, "side": "buy", "order_type": "market", "quantity": 1,
                                            "ref_price": ref_buy})
    check("시장가 매수 접수 201", s == 201, f"HTTP {s} ref {ref_buy:,}")
    time.sleep(6)
    s, sy = call("POST", f"{base}/sync", alice)
    check("체결 동기화 (증권사 내역에 모든 주문 존재)", s == 200 and sy.get("updated", 0) > 0 and not sy["missing_at_broker"], f"{sy}")
    s, lst = call("GET", base, alice)
    by_id = {o["id"]: o for o in lst} if s == 200 else {}
    if ob.get("id") in by_id:
        b1 = by_id[ob["id"]]
        check("매수 체결 filled 1주", b1["status"] == "filled" and b1["filled_qty"] == 1, f"avg {b1['avg_fill_price']}")
    expect = {live["id"]: "cancelled"}
    if live is not o1:
        expect[o1["id"]] = "replaced"  # 정정되면 원주문은 replaced
    for oid, want in expect.items():
        got = by_id.get(oid, {}).get("status", "-")
        check(f"주문 {oid} 상태 = {want}", got == want, got)
    s, rc = call("GET", f"/accounts/{acc_id}/reconcile", alice)
    check("잔고 정합 (매수 후)", s == 200 and rc.get("ok"), f"{rc}")

    print("== 6. 청산: 시장가 1주 매도")
    ref_sell = kis.get_stock_price(SYMBOL)["price"]
    s, osell = call("POST", base, alice, json={"symbol": SYMBOL, "side": "sell", "order_type": "market", "quantity": 1,
                                               "ref_price": ref_sell})
    check("시장가 매도 접수 201", s == 201, f"HTTP {s} ref {ref_sell:,}")
    time.sleep(6)
    call("POST", f"{base}/sync", alice)
    s, lst = call("GET", base, alice)
    sold = next((o for o in lst if o["id"] == osell.get("id")), {}) if s == 200 else {}
    check("매도 체결 filled 1주", sold.get("status") == "filled", f"avg {sold.get('avg_fill_price')}")
    s, rc = call("GET", f"/accounts/{acc_id}/reconcile", alice)
    check("잔고 정합 (매도 후)", s == 200 and rc.get("ok"), f"{rc}")
    s, sl = call("GET", f"/accounts/{acc_id}/slippage", alice)
    for r in (sl if s == 200 else []):
        if r["id"] in (ob.get("id"), osell.get("id")):
            print(f"   슬리피지 {r['side']}: 가정 {r['ref_price']:,.0f} → 체결 {r['fill_price']:,.0f} = {r['slippage_bps']:+.1f}bp ({r['cost_won']:+,}원)")
    check("슬리피지 2건 계산", s == 200 and sum(r["id"] in (ob.get("id"), osell.get("id")) for r in sl) == 2)

    return finish(listener, [o.get("order_no") for o in (o1, o2, oc, ob, osell) if isinstance(o, dict)])


def finish(listener, order_nos=()) -> int:
    if listener:
        time.sleep(5)
        if listener != "service":
            listener.terminate()
            listener.wait(10)
        print("== 7. WebSocket 체결통보")
        nos = [n.lstrip("0") for n in order_nos if n]
        with db.connect() as conn:
            got = conn.execute(
                "SELECT ltrim(order_no, '0'), is_fill, rejected FROM order_notices WHERE received_at > now() - interval '10 minutes'"
            ).fetchall()
        seen = {n for n, *_ in got}
        fills = {n for n, f, _ in got if f}
        check("통보 수신 (주문 접수/정정/취소)", any(n in seen for n in nos), f"{len(got)}건 수신")
        check("체결 통보 수신 (시장가 매수·매도)", len(fills & set(nos)) >= 2, f"체결 {len(fills & set(nos))}건")
    n_fail = sum(not ok for _, ok in results)
    print(f"\n결과: {len(results) - n_fail}/{len(results)} PASS")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
