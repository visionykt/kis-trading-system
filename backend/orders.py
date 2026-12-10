"""Week 13 모의투자 주문 생명주기 (신규 · 정정 · 취소) + DB 기록 · 체결 동기화 · 잔고 정합 · 슬리피지.

원칙
- KIS 로 보내기 전에 paper_orders 에 'pending' 행을 먼저 만든다. 응답이 오면 accepted/rejected,
  응답이 유실되면 'unknown' 으로 남겨 "주문했는데 기록 없음" 이 생기지 않게 한다.
- 주문은 재시도하지 않는다 (kis._post). 상태가 모호하면 sync_fills() 로 증권사 주문내역과 맞춘다.
- 호가 단위: tick_policy='adjust'(기본) 면 매수 내림/매도 올림으로 보정해서 보내고,
  'raw' 면 그대로 보내 KIS 의 호가 단위 거부를 재현한다 (요청 가격과 보낸 가격을 둘 다 기록).
"""
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import kis

KST = ZoneInfo("Asia/Seoul")
COLS = ("id, created_at, account_id, user_id, source, run_id, action, parent_id, symbol, side, order_type, quantity, "
        "requested_price, price, ref_price, status, order_no, krx_org_no, kis_msg_cd, kis_msg, filled_qty, avg_fill_price")
NAMES = [c.strip() for c in COLS.split(",")]


def _row(r) -> dict | None:
    if r is None:
        return None
    d = dict(zip(NAMES, r))
    for k in ("ref_price", "avg_fill_price"):
        if d[k] is not None:
            d[k] = float(d[k])
    if d["created_at"] is not None:
        d["created_at"] = d["created_at"].isoformat()
    return d


def get_order(conn, order_id: int) -> dict | None:
    return _row(conn.execute(f"SELECT {COLS} FROM paper_orders WHERE id = %s", (order_id,)).fetchone())


def list_orders(conn, account_id: int, limit: int = 100) -> list[dict]:
    rows = conn.execute(f"SELECT {COLS} FROM paper_orders WHERE account_id = %s ORDER BY id DESC LIMIT %s",
                        (account_id, limit)).fetchall()
    return [_row(r) for r in rows]


def _insert(conn, **f) -> int:
    keys = list(f)
    oid = conn.execute(
        f"INSERT INTO paper_orders ({', '.join(keys)}) VALUES ({', '.join(['%s'] * len(keys))}) RETURNING id",
        tuple(f.values())).fetchone()[0]
    conn.commit()  # 전송 전에 기록을 확정한다 (KIS 호출 중 프로세스가 죽어도 'pending' 이 남는다)
    return oid


def _update(conn, order_id: int, **f) -> None:
    sets = ", ".join(f"{k} = %s" for k in f)
    conn.execute(f"UPDATE paper_orders SET {sets}, updated_at = now() WHERE id = %s", (*f.values(), order_id))
    conn.commit()


def _send(conn, order_id: int, call) -> dict:
    """KIS 호출 결과를 행에 반영한다. 거부/오류도 기록한 뒤 예외를 그대로 올린다."""
    try:
        res = call()
    except kis.KISOrderRejected as e:
        _update(conn, order_id, status="rejected", kis_msg_cd=e.msg_cd, kis_msg=e.msg)
        raise
    except kis.KISError as e:
        body = e.body if isinstance(e.body, dict) else {}
        _update(conn, order_id, status="unknown", kis_msg_cd=body.get("msg_cd"), kis_msg=str(body.get("msg1") or e)[:500])
        raise
    _update(conn, order_id, status="accepted", order_no=res["order_no"], krx_org_no=res.get("krx_org_no"),
            kis_msg=res.get("message"))
    return res


def place(conn, *, account_id: int, user_id: int | None, symbol: str, side: str, order_type: str, quantity: int,
          price: int | None = None, tick_policy: str = "adjust", ref_price: float | None = None,
          source: str = "manual", run_id: int | None = None) -> dict:
    requested = price if order_type == "limit" else None
    send_price = requested
    if order_type == "limit" and tick_policy == "adjust":
        send_price = kis.round_to_tick(requested, side)
    oid = _insert(conn, account_id=account_id, user_id=user_id, source=source, run_id=run_id, action="new",
                  symbol=symbol, side=side, order_type=order_type, quantity=quantity, requested_price=requested,
                  price=send_price, ref_price=ref_price)
    _send(conn, oid, lambda: kis.place_order(symbol, side, order_type, quantity, send_price))
    return get_order(conn, oid)


def _live_parent(conn, order_id: int) -> dict:
    o = get_order(conn, order_id)
    if o is None:
        raise LookupError("order not found")
    if o["status"] not in ("accepted", "partial") or not o["order_no"]:
        raise ValueError(f"정정/취소할 수 없는 상태입니다: {o['status']}")
    return o


def revise(conn, order_id: int, new_price: int, *, user_id: int | None, tick_policy: str = "adjust",
           source: str = "manual") -> dict:
    """미체결 잔량 전부를 새 가격으로 정정한다. 원주문 행은 'replaced', 새 주문번호는 새 행에 기록."""
    p = _live_parent(conn, order_id)
    send_price = kis.round_to_tick(new_price, p["side"]) if tick_policy == "adjust" else new_price
    qty = p["quantity"] - p["filled_qty"]
    oid = _insert(conn, account_id=p["account_id"], user_id=user_id, source=source, run_id=p["run_id"],
                  action="revise", parent_id=p["id"], symbol=p["symbol"], side=p["side"], order_type="limit",
                  quantity=qty, requested_price=new_price, price=send_price, ref_price=p["ref_price"])
    _send(conn, oid, lambda: kis.revise_cancel_order("revise", p["krx_org_no"], p["order_no"], price=send_price))
    _update(conn, p["id"], status="replaced")
    return get_order(conn, oid)


def cancel(conn, order_id: int, *, user_id: int | None, source: str = "manual") -> dict:
    """미체결 잔량 전부 취소. 원주문 행은 'cancelled' (이미 일부 체결된 수량은 filled_qty 에 남는다)."""
    p = _live_parent(conn, order_id)
    oid = _insert(conn, account_id=p["account_id"], user_id=user_id, source=source, run_id=p["run_id"],
                  action="cancel", parent_id=p["id"], symbol=p["symbol"], side=p["side"],
                  order_type=p["order_type"], quantity=p["quantity"] - p["filled_qty"])
    _send(conn, oid, lambda: kis.revise_cancel_order("cancel", p["krx_org_no"], p["order_no"],
                                                     order_type=p["order_type"]))
    _update(conn, p["id"], status="cancelled")
    return get_order(conn, oid)


def sync_fills(conn, account_id: int, day: str | None = None) -> dict:
    """증권사 일별 주문체결 내역으로 paper_orders 의 체결수량 · 평균체결가 · 상태를 맞춘다."""
    day = day or datetime.now(KST).strftime("%Y%m%d")
    broker = {r["order_no"].lstrip("0"): r for r in kis.inquire_daily_ccld(day, day)}  # 앞자리 0 유무 차이 흡수
    rows = conn.execute(
        "SELECT id, order_no, action, quantity, status FROM paper_orders WHERE account_id = %s AND order_no IS NOT NULL "
        "AND to_char(created_at AT TIME ZONE 'Asia/Seoul', 'YYYYMMDD') = %s", (account_id, day)).fetchall()
    updated, missing = 0, []
    for oid, order_no, action, qty, status in rows:
        b = broker.get(order_no.lstrip("0"))
        if b is None:  # DB 엔 접수됐다고 기록했는데 증권사엔 없다 = 조용한 실패 후보
            missing.append(order_no)
            continue
        if action == "cancel":
            continue  # 취소 주문 자체는 체결이 없다
        filled = b["filled_qty"] or 0
        new_status = status
        if status in ("accepted", "partial", "unknown", "pending"):
            new_status = "filled" if filled >= qty else ("partial" if filled > 0 else "accepted")
        _update(conn, oid, filled_qty=filled, avg_fill_price=b["avg_fill_price"] or None, status=new_status)
        updated += 1
    return {"day": day, "broker_orders": len(broker), "db_orders": len(rows), "updated": updated, "missing_at_broker": missing}


def internal_positions(conn, account_id: int) -> dict[str, int]:
    rows = conn.execute(
        "SELECT symbol, SUM(CASE WHEN side = 'buy' THEN filled_qty ELSE -filled_qty END) FROM paper_orders "
        "WHERE account_id = %s AND action <> 'cancel' GROUP BY symbol", (account_id,)).fetchall()
    return {s: int(q) for s, q in rows if q}


def reconcile(conn, account_id: int, broker_holdings: list[dict] | None = None) -> dict:
    """내부 포지션(체결 합계) vs 증권사 잔고(보유수량). 불일치 종목을 diffs 로 돌려주고 reconciliations 에 1행 남긴다."""
    if broker_holdings is None:
        broker_holdings = kis.get_balance()["holdings"]
    broker = {h["code"]: int(h["quantity"]) for h in broker_holdings}
    internal = internal_positions(conn, account_id)
    diffs = [{"symbol": s, "internal": internal.get(s, 0), "broker": broker.get(s, 0)}
             for s in sorted(set(internal) | set(broker)) if internal.get(s, 0) != broker.get(s, 0)]
    ok = not diffs
    conn.execute("INSERT INTO reconciliations (account_id, ok, diffs) VALUES (%s, %s, %s)",
                 (account_id, ok, json.dumps(diffs)))
    conn.commit()
    return {"ok": ok, "internal": internal, "broker": broker, "diffs": diffs}


def slippage(conn, account_id: int) -> list[dict]:
    """백테스트 가정 체결가(ref_price) vs 실제 평균체결가. bps 는 '불리하면 +' (매수는 비싸게, 매도는 싸게 체결)."""
    rows = conn.execute(
        "SELECT id, created_at, symbol, side, filled_qty, ref_price, avg_fill_price, source FROM paper_orders "
        "WHERE account_id = %s AND ref_price IS NOT NULL AND avg_fill_price IS NOT NULL AND filled_qty > 0 "
        "ORDER BY id", (account_id,)).fetchall()
    out = []
    for oid, ts, sym, side, qty, ref, fill, src in rows:
        ref, fill = float(ref), float(fill)
        bps = (fill - ref) / ref * 1e4 * (1 if side == "buy" else -1)
        out.append({"id": oid, "created_at": ts.isoformat(), "symbol": sym, "side": side, "qty": qty, "source": src,
                    "ref_price": ref, "fill_price": fill, "slippage_bps": round(bps, 1),
                    "cost_won": round((fill - ref) * qty * (1 if side == "buy" else -1))})
    return out
