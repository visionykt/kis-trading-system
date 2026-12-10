"""Week 13 모의투자 자동 운전: D 장 마감 전 Ridge Top-K 시장가 매수 → D+1 시가 직후 전량 청산.

  python trader.py entry [--trigger manual] [--dry-run]   # 평일 15:12 (mts-trade-entry.timer)
  python trader.py exit  [--trigger manual] [--dry-run]   # 평일 09:01 (mts-trade-exit.timer)

- 실행 1회 = trade_runs 1행. 'running' 으로 먼저 남기고 끝에 success/partial/failed/skipped 로 닫는다.
- 상태 판정 (조용한 실패 방지): 계획 주문이 있는데 접수 0건이면 성공이 아니라 failed. 일부만 접수/체결이면 partial.
- 모든 주문은 orders.place() 로 보내 paper_orders 에 source='scheduler', run_id 로 기록된다.
- 백테스트 가정 체결가(ref_price): 매수 = D 공식 종가 (다음 날 exit 실행 때 daily_candles 에서 채움),
  매도 = D+1 공식 시가 (현재가 API 의 시가). → orders.slippage() 로 비교.
- 휴장일: 오늘 일봉이 KIS 에 없으면 skipped.
"""
import argparse
import json
import os
import sys
import time
import traceback
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

import alerts
import db
import kis
import ops
import orders
import universe

KST = ZoneInfo("Asia/Seoul")
TOP_K = int(os.environ.get("TRADE_TOP_K", "5"))
BUDGET = int(os.environ.get("TRADE_BUDGET", "5000000"))     # 1회 매수 총액 상한 (원)
BUY_AT = os.environ.get("TRADE_BUY_AT", "15:20")             # 종가 단일가(15:20~15:30)에 넣어 종가 체결에 가깝게
FILL_WAIT = int(os.environ.get("TRADE_FILL_WAIT", "20"))     # 주문 후 체결 동기화까지 대기(초)
PAUSED = "관리자가 자동 매수를 일시정지함"
ORDER_PAUSE = 1.1                                            # 주문은 재시도하지 않으므로 한도에 여유를 둔다
QUOTE_PAUSE = 0.55                                           # 모의투자 초당 2건 제한


def now() -> datetime:
    return datetime.now(KST)


def configured_account(conn) -> int:
    no = f"{os.environ['KIS_CANO']}-{os.environ['KIS_ACNT_PRDT_CD']}"
    row = conn.execute("SELECT id FROM accounts WHERE account_number = %s", (no,)).fetchone()
    if not row:
        raise RuntimeError("서버 모의계좌가 accounts 에 등록돼 있지 않습니다 (관리자 계좌 등록 필요).")
    return row[0]


def is_trading_day(d: date) -> bool:
    ymd = d.strftime("%Y%m%d")
    return bool(kis.get_daily_candles("005930", ymd, ymd, pause=0))


def start_run(conn, kind: str, trigger: str, trade_date: date, account_id: int | None) -> int:
    rid = conn.execute("INSERT INTO trade_runs (kind, trigger, trade_date, status, account_id) VALUES (%s, %s, %s, 'running', %s) "
                       "RETURNING id", (kind, trigger, trade_date, account_id)).fetchone()[0]
    conn.commit()
    return rid


def finish_run(conn, rid: int, **f) -> None:
    if "picks" in f:
        f["picks"] = json.dumps(f["picks"], ensure_ascii=False)
    sets = ", ".join(f"{k} = %s" for k in f)
    conn.execute(f"UPDATE trade_runs SET {sets}, finished_at = now() WHERE id = %s", (*f.values(), rid))
    conn.commit()


def judge(planned: int, accepted: int, filled: int) -> str:
    """주문 0건 성공 기록(조용한 실패)을 구조적으로 막는 상태 판정."""
    if planned == 0 or accepted == 0:
        return "failed"
    if accepted < planned or filled < accepted:
        return "partial"
    return "success"


def snapshot(symbols: list[str]) -> tuple[dict[str, dict], list[str]]:
    """장중 현재가로 오늘 임시 일봉 (open/high/low/close=현재가/volume=누적거래량)."""
    snap, failed = {}, []
    for s in symbols:
        try:
            p = kis.get_stock_price(s)
            snap[s] = {"open": p["open"], "high": p["high"], "low": p["low"], "close": p["price"], "volume": p["volume"]}
        except Exception:
            failed.append(s)
        time.sleep(QUOTE_PAUSE)
    return snap, failed


def wait_until(hhmm: str) -> None:
    h, m = map(int, hhmm.split(":"))
    target = now().replace(hour=h, minute=m, second=0, microsecond=0)
    delay = (target - now()).total_seconds()
    if delay > 0:
        print(f"{hhmm} 까지 {delay:.0f}s 대기", flush=True)
        time.sleep(delay)


def size(picks: list[dict], cash: int, budget: int = BUDGET) -> list[dict]:
    per = min(cash, budget) // max(len(picks), 1)
    return [p | {"qty": int(per // p["close"]) if p["close"] > 0 else 0} for p in picks]


def place_all(conn, rid: int, account_id: int, legs: list[dict], side: str) -> tuple[int, list[int]]:
    accepted, ids = 0, []
    for leg in legs:
        try:
            o = orders.place(conn, account_id=account_id, user_id=None, symbol=leg["symbol"], side=side,
                             order_type="market", quantity=leg["qty"], ref_price=leg.get("ref_price"),
                             source="scheduler", run_id=rid)
            accepted += o["status"] == "accepted"
            ids.append(o["id"])
            print(f"  {side} {leg['symbol']} x{leg['qty']} → 주문 {o['order_no']}", flush=True)
        except Exception as e:  # 한 종목 실패가 나머지를 막지 않게. 실패도 paper_orders 에 rejected/unknown 으로 남는다
            print(f"  {side} {leg['symbol']} x{leg['qty']} 실패: {e}", flush=True)
        time.sleep(ORDER_PAUSE)
    return accepted, ids


def wait_fills(conn, rid: int, account_id: int, side: str, accepted: int, deadline: datetime) -> tuple[int, str]:
    """전부 체결되거나 deadline 까지 증권사 내역과 맞춘다. (체결 주문 수, 문제 메모). 조회 오류가 나도 주문 기록을 잃지 않는다."""
    filled, problem = 0, ""
    while accepted:
        time.sleep(FILL_WAIT)
        try:
            res = orders.sync_fills(conn, account_id)
            problem = f"증권사 내역에 없는 주문 {len(res['missing_at_broker'])}건" if res["missing_at_broker"] else ""
        except Exception as e:
            conn.rollback()
            problem = f"체결 조회 실패 {type(e).__name__}"
        filled = filled_count(conn, rid, side)
        if filled >= accepted or now() >= deadline:
            break
    return filled, problem


def recon_note(conn, account_id: int) -> str:
    try:
        rec = orders.reconcile(conn, account_id)
        return "" if rec["ok"] else f"잔고 불일치 {rec['diffs']}"
    except Exception as e:
        conn.rollback()
        return f"잔고 조회 실패 {type(e).__name__}"


def join_notes(*notes) -> str | None:
    return " · ".join(n for n in notes if n) or None


def filled_count(conn, run_id: int, side: str) -> int:
    return conn.execute("SELECT count(*) FROM paper_orders WHERE run_id = %s AND side = %s AND status = 'filled'",
                        (run_id, side)).fetchone()[0]


def run_entry(trigger: str, dry_run: bool) -> int:
    today = now().date()
    with db.connect() as conn:
        account_id = configured_account(conn)
        rid = start_run(conn, "entry", trigger, today, account_id)
        try:
            if not is_trading_day(today):
                finish_run(conn, rid, status="skipped", note="휴장일 (오늘 일봉 없음)")
                return 0
            if not dry_run and not ops.auto_trade_enabled(conn):
                finish_run(conn, rid, status="skipped", note=PAUSED)
                return 0
            panel = universe.load_panel()
            symbols = list(panel["close"].columns)
            snap, failed = snapshot(symbols)
            import signal_ridge
            sig = signal_ridge.latest_picks(TOP_K, panel=panel, snapshot=snap, day=pd.Timestamp(today))
            picks = sig["picks"]
            note = f"스냅샷 실패 {len(failed)}종목" if failed else ""
            if sig["signal_date"] != str(today):
                raise RuntimeError(f"신호일 {sig['signal_date']} ≠ 오늘 {today} (스냅샷이 패널에 붙지 않음)")
            if not picks:
                finish_run(conn, rid, status="failed", signal_date=today, picks=[], note=(note + " 신호 0건").strip())
                return 1
            cash = kis.get_balance()["summary"]["orderable_cash"]
            legs = [l for l in size(picks, cash) if l["qty"] > 0]
            print(f"신호 {sig['signal_date']} Top-{TOP_K}: {[p['symbol'] for p in picks]} · 주문가능 {cash:,}원", flush=True)
            if dry_run:
                finish_run(conn, rid, status="skipped", signal_date=today, picks=size(picks, cash),
                           orders_planned=len(legs), note=(note + " dry-run (주문 안 함)").strip())
                return 0
            conn.commit()
            wait_until(BUY_AT)
            if not ops.auto_trade_enabled(conn):  # 대기하는 동안 관리자가 멈췄을 수 있다
                finish_run(conn, rid, status="skipped", signal_date=today, picks=size(picks, cash), orders_planned=len(legs), note=PAUSED)
                return 0
            accepted, _ = place_all(conn, rid, account_id, legs, "buy")
            # 15:20 주문은 종가 단일가(15:30)에 체결될 수 있으므로 15:32 까지 기다린다
            deadline = max(now() + timedelta(seconds=60), now().replace(hour=15, minute=32, second=0, microsecond=0))
            filled, problem = wait_fills(conn, rid, account_id, "buy", accepted, deadline)
            note = join_notes(note, problem, recon_note(conn, account_id))
            finish_run(conn, rid, status=judge(len(legs), accepted, filled), signal_date=today, picks=size(picks, cash),
                       orders_planned=len(legs), orders_accepted=accepted, orders_filled=filled, note=note)
            return 0
        except Exception as e:
            conn.rollback()
            finish_run(conn, rid, status="failed", note=f"{type(e).__name__}: {e}"[:1000])
            traceback.print_exc()
            return 1
        finally:
            alerts.run_checks(conn)


def run_exit(trigger: str, dry_run: bool) -> int:
    today = now().date()
    with db.connect() as conn:
        account_id = configured_account(conn)
        rid = start_run(conn, "exit", trigger, today, account_id)
        try:
            if not is_trading_day(today):
                finish_run(conn, rid, status="skipped", note="휴장일 (오늘 일봉 없음)")
                return 0
            # entry 의 status 가 아니라 실제 주문 기록으로 청산 대상을 정한다 (매수 후 조회만 실패한 entry 도 빠뜨리지 않게)
            days = conn.execute(
                "SELECT DISTINCT r.trade_date FROM trade_runs r JOIN paper_orders p ON p.run_id = r.id WHERE r.account_id = %s "
                "AND r.trade_date < %s AND r.trade_date > %s - 30 AND p.order_no IS NOT NULL "
                "AND p.status IN ('accepted', 'partial', 'unknown') ORDER BY 1", (account_id, today, today)).fetchall()
            for (d,) in days:  # 전날 미확정 체결을 다시 확인
                orders.sync_fills(conn, account_id, d.strftime("%Y%m%d"))
                time.sleep(QUOTE_PAUSE)
            entry_id = conn.execute(
                "SELECT max(r.id) FROM trade_runs r JOIN paper_orders p ON p.run_id = r.id WHERE r.kind = 'entry' "
                "AND r.account_id = %s AND r.trade_date < %s", (account_id, today)).fetchone()[0]
            # 매수 가정 체결가 = 매수일 공식 종가 (16:00 수집이 끝난 뒤라 daily_candles 에 있다)
            conn.execute("UPDATE paper_orders p SET ref_price = c.close FROM daily_candles c, trade_runs r WHERE p.run_id = r.id "
                         "AND r.kind = 'entry' AND p.side = 'buy' AND c.symbol = p.symbol AND c.ts = r.trade_date "
                         "AND r.trade_date < %s AND p.ref_price IS NULL", (today,))
            conn.commit()
            # 아직 안 판 수량 = 자동 매수 체결 - 자동 매도 체결 (일부만 팔린 날의 잔량도 다음 실행에서 다시 판다)
            net = ("SUM(CASE WHEN p.side = 'buy' THEN p.filled_qty ELSE -p.filled_qty END)")
            held = {r[0]: int(r[1]) for r in conn.execute(
                f"SELECT p.symbol, {net} FROM paper_orders p JOIN trade_runs r ON r.id = p.run_id WHERE r.account_id = %s "
                f"AND (r.kind = 'exit' OR r.trade_date < %s) GROUP BY p.symbol HAVING {net} > 0", (account_id, today)).fetchall()}
            if not held:
                bad = recon_note(conn, account_id)  # 기록상 0주라도 증권사에 남아 있으면 '정상 건너뜀' 이 아니다
                finish_run(conn, rid, status="failed" if bad else "skipped", note=join_notes("청산할 보유 없음", bad))
                return 1 if bad else 0
            broker = {h["code"]: h["quantity"] for h in kis.get_balance()["holdings"]}
            legs = []
            for sym, q in held.items():
                qty = min(q, broker.get(sym, 0))  # 증권사 잔고보다 많이 팔지 않는다
                if qty > 0:
                    legs.append({"symbol": sym, "qty": qty, "ref_price": kis.get_stock_price(sym)["open"]})
                    time.sleep(QUOTE_PAUSE)
            short = {s: (q, broker.get(s, 0)) for s, q in held.items() if broker.get(s, 0) < q}
            note = f"잔고 부족 {short}" if short else None
            if dry_run:
                finish_run(conn, rid, status="skipped", entry_run_id=entry_id, picks=legs, orders_planned=len(legs),
                           note="dry-run (주문 안 함)")
                return 0
            accepted, _ = place_all(conn, rid, account_id, legs, "sell")
            filled, problem = wait_fills(conn, rid, account_id, "sell", accepted, now() + timedelta(seconds=120))
            note = join_notes(note, problem, recon_note(conn, account_id))
            finish_run(conn, rid, status=judge(len(legs), accepted, filled), entry_run_id=entry_id, picks=legs,
                       orders_planned=len(legs), orders_accepted=accepted, orders_filled=filled, note=note)
            return 0
        except Exception as e:
            conn.rollback()
            finish_run(conn, rid, status="failed", note=f"{type(e).__name__}: {e}"[:1000])
            traceback.print_exc()
            return 1
        finally:
            alerts.run_checks(conn)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["entry", "exit"])
    ap.add_argument("--trigger", default="scheduled", choices=["scheduled", "manual"])
    ap.add_argument("--dry-run", action="store_true", help="신호·수량까지만 계산하고 주문은 보내지 않는다")
    a = ap.parse_args()
    if not kis.is_mock():
        sys.exit("KIS_ENV=mock 이 아닙니다. 자동 운전은 모의투자에서만 실행합니다.")
    if not a.dry_run and os.environ.get("KIS_ORDER_ENABLED", "false").lower() not in ("1", "true", "yes", "on"):
        sys.exit("KIS_ORDER_ENABLED=false — 주문 비활성")
    sys.exit((run_entry if a.kind == "entry" else run_exit)(a.trigger, a.dry_run))
