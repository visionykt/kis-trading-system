"""Week 13 조용한 실패 탐지 + Telegram 알람.

  python alerts.py            # 검사 실행 → 새 문제만 Telegram 발송 (mts-ops-check.timer: 평일 09:20 · 15:45 · 16:40)
  python alerts.py --test     # Telegram 발송 경로만 확인 (테스트 메시지 1건)

검사 (모두 DB 만 본다 — 실행 로그가 '성공'이라고 말해도 결과 행으로 다시 확인한다)
  silent_failure : 자동 운전이 status=success 인데 접수 0건 / 체결 0건 / 계획 0건  ← "주문 0건인데 성공"
  order_failure  : 자동 운전 failed·partial, 또는 오늘 scheduler 주문 중 rejected·unknown
  signal_zero    : entry 실행의 신호(picks) 0건
  data_missing   : 평일 16:40 이후 오늘 수집 기록이 없거나 failed/partial, 또는 daily_candles 최신일 < 오늘 (휴장 skipped 제외)
  recon_mismatch : 오늘 마지막 정합 검사에서 내부 포지션 ≠ 증권사 잔고
  run_missing    : 평일 15:45 이후 오늘 entry 실행 기록 자체가 없음 (스케줄러 미동작)

알람은 dedup_key 로 한 번만 보낸다 (alerts 테이블). 토큰은 .env 의 ALERT_TELEGRAM_BOT_TOKEN, 받는 사람은 ALERT_TELEGRAM_CHAT_ID.
"""
import os
import sys
from datetime import date, datetime, time as dtime
from zoneinfo import ZoneInfo

import requests

KST = ZoneInfo("Asia/Seoul")
PREFIX = "🚨 [MTS 알람]"


def send_telegram(text: str) -> int:
    """sendMessage → message_id. 실패 메시지에 토큰이 들어간 URL 이 섞이지 않게 예외를 다시 만든다."""
    token = os.environ.get("ALERT_TELEGRAM_BOT_TOKEN", "")
    chat = os.environ.get("ALERT_TELEGRAM_CHAT_ID", "").split(",")[0].strip()
    if not token or not chat:
        raise RuntimeError("ALERT_TELEGRAM_BOT_TOKEN / ALERT_TELEGRAM_CHAT_ID 가 .env 에 없습니다")
    try:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          json={"chat_id": chat, "text": text, "disable_web_page_preview": True}, timeout=15)
        body = r.json()
    except Exception as e:
        raise RuntimeError(f"Telegram 전송 실패: {type(e).__name__}") from None
    if not body.get("ok"):
        raise RuntimeError(f"Telegram 전송 실패: {body.get('error_code')} {body.get('description')}")
    return body["result"]["message_id"]


def find_problems(conn, now: datetime) -> list[tuple[str, str, str]]:
    """(kind, dedup_key, message) 목록. 같은 문제는 같은 key 가 나온다."""
    today: date = now.date()
    weekday = now.weekday() < 5
    out = []

    runs = conn.execute(
        "SELECT id, kind, trigger, status, picks, orders_planned, orders_accepted, orders_filled, note FROM trade_runs "
        "WHERE trade_date = %s AND status <> 'running' ORDER BY id", (today,)).fetchall()
    for rid, kind, trig, status, picks, planned, acc, filled, note in runs:
        tag = f"{kind} #{rid}" + (" (synthetic 재현)" if trig == "synthetic" else "")
        n_picks = len(picks) if isinstance(picks, list) else None
        if status == "success" and (planned == 0 or acc == 0 or filled == 0):
            out.append(("silent_failure", f"silent:{today}:{rid}",
                        f"조용한 실패: {tag} 이(가) success 로 기록됐지만 주문 계획 {planned} · 접수 {acc} · 체결 {filled}건"))
        if status in ("failed", "partial"):
            out.append(("order_failure", f"runfail:{today}:{rid}",
                        f"자동 운전 {status}: {tag} · 계획 {planned} · 접수 {acc} · 체결 {filled} · {note or ''}".strip()))
        if kind == "entry" and status != "skipped" and n_picks == 0:
            out.append(("signal_zero", f"signal0:{today}:{rid}", f"신호 0건: {tag} 에서 매수 후보가 하나도 없음"))

    bad = conn.execute(
        "SELECT id, symbol, side, status, kis_msg_cd, kis_msg FROM paper_orders WHERE source = 'scheduler' "
        "AND status IN ('rejected', 'unknown') AND created_at >= %s ORDER BY id",
        (datetime.combine(today, dtime(0), KST),)).fetchall()
    for oid, sym, side, st, cd, msg in bad:
        out.append(("order_failure", f"order:{oid}", f"주문 {st}: #{oid} {side} {sym} · {cd or ''} {msg or ''}".strip()))

    rec = conn.execute(
        "SELECT id, ok, diffs FROM reconciliations WHERE checked_at >= %s ORDER BY id DESC LIMIT 1",
        (datetime.combine(today, dtime(0), KST),)).fetchone()
    if rec and not rec[1]:
        out.append(("recon_mismatch", f"recon:{rec[0]}", f"잔고 불일치: 내부 기록과 증권사 잔고가 다름 · {rec[2]}"))

    if weekday and now.time() >= dtime(16, 40):
        col = conn.execute(
            "SELECT status, note FROM collection_status WHERE (started_at AT TIME ZONE 'Asia/Seoul')::date = %s "
            "ORDER BY id DESC LIMIT 1", (today,)).fetchone()
        latest = conn.execute("SELECT max(ts) FROM daily_candles").fetchone()[0]
        if col is None:
            out.append(("data_missing", f"data:{today}:norun", f"데이터 미수집: 오늘({today}) 장 마감 수집 실행 기록이 없음 · 최신 일봉 {latest}"))
        elif col[0] in ("failed", "partial"):
            out.append(("data_missing", f"data:{today}:{col[0]}", f"데이터 수집 {col[0]}: {col[1] or ''} · 최신 일봉 {latest}"))
        elif col[0] != "skipped" and (latest is None or latest < today):
            out.append(("data_missing", f"data:{today}:stale", f"데이터 미수집: 수집은 {col[0]} 인데 최신 일봉이 {latest} (< {today})"))

    if weekday and now.time() >= dtime(15, 45) and not any(r[1] == "entry" and r[2] != "synthetic" for r in runs):
        out.append(("run_missing", f"norun:{today}:entry", f"자동 운전 미실행: 오늘({today}) 15:12 entry 실행 기록이 없음 (스케줄러 확인)"))
    return out


def run_checks(conn, now: datetime | None = None, send=send_telegram, select=None) -> list[dict]:
    """새 문제만 alerts 에 기록하고 발송한다. 발송 실패도 기록(error)한다. select(key) 로 대상 제한 가능(검증용)."""
    now = now or datetime.now(KST)
    results = []
    for kind, key, msg in find_problems(conn, now):
        if select is not None and not select(key):
            continue
        # 새 문제거나, 전에 발송에 실패한(sent=false) 문제만 id 가 돌아온다 → 발송 성공한 문제는 다시 보내지 않는다
        row = conn.execute("INSERT INTO alerts (kind, dedup_key, message) VALUES (%s, %s, %s) "
                           "ON CONFLICT (dedup_key) DO UPDATE SET message = EXCLUDED.message WHERE alerts.sent = false "
                           "RETURNING id", (kind, key, msg)).fetchone()
        conn.commit()
        if row is None:
            continue  # 이미 보낸 문제
        try:
            mid = send(f"{PREFIX} {msg}")
            conn.execute("UPDATE alerts SET sent = true WHERE id = %s", (row[0],))
            results.append({"kind": kind, "key": key, "sent": True, "message_id": mid})
        except Exception as e:
            conn.execute("UPDATE alerts SET error = %s WHERE id = %s", (str(e)[:500], row[0]))
            results.append({"kind": kind, "key": key, "sent": False, "error": str(e)})
        conn.commit()
        print(f"[alert] {kind} {key} → {results[-1]}", flush=True)
    return results


if __name__ == "__main__":
    import db
    if "--test" in sys.argv:
        print("message_id", send_telegram(f"✅ [MTS] 알람 경로 테스트 {datetime.now(KST):%Y-%m-%d %H:%M} KST"))
        sys.exit(0)
    with db.connect() as conn:
        res = run_checks(conn)
    print(f"새 알람 {len(res)}건 (발송 실패 {sum(not r['sent'] for r in res)})")
    sys.exit(1 if any(not r["sent"] for r in res) else 0)
