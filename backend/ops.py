"""Week 13 운영 현황: 수집 · 백필 · 백테스트 · 모의주문 · 알람 상태를 한 번에 돌려주는 API + 관리자 제어.

권한 (화면 숨김이 아니라 여기서 막는다)
  로그인 사용자 : 수집·백필·백테스트·타이머 상태 + '본인에게 연결된 계좌' 의 자동 운전/주문
  관리자        : 전체 계좌 + 알람/현재 문제 + 제어(즉시 검사, 자동 매수 일시정지)
"""
import subprocess
from datetime import datetime

from fastapi import APIRouter, Depends
from pydantic import BaseModel

import alerts
import auth
import collector
import db
import orders

router = APIRouter(prefix="/ops")
UNITS = ["mts-collector.timer", "mts-fills.timer", "mts-trade-entry.timer", "mts-trade-exit.timer", "mts-ops-check.timer",
         "mts-fills.service"]


def rows(cur) -> list[dict]:
    names = [c.name for c in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


def units() -> list[dict]:
    """systemd 타이머/서비스 상태 (조회만). systemd 가 없는 개발 환경에서는 빈 목록."""
    try:
        out = subprocess.run(["systemctl", "show", *UNITS, "-p", "Id,ActiveState,NextElapseUSecRealtime,LastTriggerUSec"],
                             capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    res = []
    for block in out.strip().split("\n\n"):
        d = dict(line.split("=", 1) for line in block.splitlines() if "=" in line)
        if d.get("Id"):
            res.append({"unit": d["Id"], "active": d.get("ActiveState"), "next": d.get("NextElapseUSecRealtime") or None,
                        "last": d.get("LastTriggerUSec") or None})
    return res


def backfill(conn) -> dict:
    s = rows(conn.execute(
        "SELECT (SELECT count(*) FROM symbols WHERE universe = 'KOSPI100') AS symbols_expected, count(DISTINCT symbol) AS symbols, "
        "count(*) AS total_rows, min(ts) AS first_date, max(ts) AS latest_date FROM daily_candles"))[0]
    s["days"] = rows(conn.execute("SELECT ts AS date, count(*) AS n FROM daily_candles GROUP BY ts ORDER BY ts DESC LIMIT 7"))
    s["lagging"] = [r[0] for r in conn.execute(
        "SELECT s.symbol FROM symbols s LEFT JOIN daily_candles c USING (symbol) WHERE s.universe = 'KOSPI100' GROUP BY s.symbol "
        "HAVING max(c.ts) IS NULL OR max(c.ts) < %s ORDER BY 1", (s["latest_date"],)).fetchall()]
    return s


@router.get("/status")
def status(user: dict = Depends(auth.current_user)):
    admin = user["role"] == "admin"
    with db.connect() as conn:
        accs = [r[0] for r in (conn.execute("SELECT id FROM accounts ORDER BY id") if admin else conn.execute(
            "SELECT account_id FROM user_accounts WHERE user_id = %s ORDER BY 1", (user["id"],))).fetchall()]
        out = {
            "now": datetime.now(alerts.KST), "role": user["role"], "units": units(),
            "collection": collector.recent_runs(7), "backfill": backfill(conn),
            "backtest": rows(conn.execute(
                "SELECT protocol, segment, sharpe, mdd, win_rate, days FROM w11_metrics WHERE section = 'baseline' AND model = 'ridge' AND gate = 'none' AND k = 5 "
                "AND cost_bp = 10 AND fill = 'none' AND (protocol, segment) IN (('walk_forward', 'overall'), ('three_way', 'test')) ORDER BY id")),
            "auto_trade_enabled": auto_trade_enabled(conn),
            "trade_runs": rows(conn.execute(
                "SELECT id, kind, trigger, status, started_at, signal_date, picks, orders_planned, orders_accepted, orders_filled, note "
                "FROM trade_runs WHERE account_id = ANY(%s) ORDER BY id DESC LIMIT 8", (accs,))),
            "orders": rows(conn.execute(
                "SELECT id, created_at, source, action, symbol, side, order_type, quantity, price, status, filled_qty, avg_fill_price, kis_msg "
                "FROM paper_orders WHERE account_id = ANY(%s) ORDER BY id DESC LIMIT 12", (accs,))),
            "reconciliation": next(iter(rows(conn.execute(
                "SELECT checked_at, ok, diffs FROM reconciliations WHERE account_id = ANY(%s) ORDER BY id DESC LIMIT 1", (accs,)))), None),
            "slippage": [r for a in accs for r in orders.slippage(conn, a)][-8:],
        }
        if admin:
            out["problems"] = [{"kind": k, "message": m} for k, _, m in alerts.find_problems(conn, datetime.now(alerts.KST))]
            out["alerts"] = rows(conn.execute("SELECT created_at, kind, message, sent FROM alerts ORDER BY id DESC LIMIT 8"))
    return out


def auto_trade_enabled(conn) -> bool:
    r = conn.execute("SELECT value FROM app_settings WHERE key = 'auto_trade'").fetchone()
    return r is None or r[0] != "off"


class AutoTrade(BaseModel):
    enabled: bool


@router.post("/auto-trade")
def set_auto_trade(body: AutoTrade, user: dict = Depends(auth.require_admin)):
    """자동 '매수' 만 멈춘다. 청산(exit)은 보유 종목을 남기지 않도록 계속 돈다."""
    with db.connect() as conn:
        conn.execute("INSERT INTO app_settings (key, value, updated_by) VALUES ('auto_trade', %s, %s) ON CONFLICT (key) DO UPDATE "
                     "SET value = EXCLUDED.value, updated_by = EXCLUDED.updated_by, updated_at = now()",
                     ("on" if body.enabled else "off", user["username"]))
    return {"auto_trade_enabled": body.enabled}


@router.post("/check")
def check_now(user: dict = Depends(auth.require_admin)):
    """운영 검사를 즉시 실행한다. 새 문제가 있으면 Telegram 알람이 나간다."""
    with db.connect() as conn:
        return {"new_alerts": alerts.run_checks(conn)}
