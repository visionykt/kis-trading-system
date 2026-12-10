"""Week 13 조용한 실패 재현 → 탐지 → Telegram 알람 발화 종단 검증 (EC2, 장 마감 후 아무 때나).

  cd ~/mini_trading_system/backend && set -a && . ../.env && set +a && ../.venv/bin/python verify_alerts.py

조건을 인위적으로 만든다 (모두 synthetic 표시 후 끝나면 삭제, alerts 발송 이력만 남김):
 1) 조용한 실패: "주문 단계가 조용히 건너뛰어졌는데 success 로 기록" 된 entry 실행 (계획 5 · 접수 0 · 체결 0)
    + 같은 숫자를 현재 trader.judge() 에 넣으면 failed 로 판정되는지 (재발 방지)
 2) 신호 0건: picks=[] 인 entry 실행 (failed)
 3) 데이터 미수집: 오늘 수집 기록이 failed 인 상태 (16:40 이후 기준)
 4) 같은 문제로 다시 검사해도 알람이 중복 발송되지 않는지
"""
import json
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

import alerts
import db
import trader

KST = ZoneInfo("Asia/Seoul")
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"[{'PASS' if ok else 'FAIL'}] {name}  {detail}", flush=True)


def main() -> int:
    now = datetime.now(KST)
    if now.time() < datetime.strptime("16:40", "%H:%M").time():
        now = now.replace(hour=16, minute=45)  # 데이터 미수집 검사는 16:40 이후에만 동작 → 검사 시각을 16:45 로 둔다
    today = now.date()
    with db.connect() as conn:
        silent = conn.execute(
            "INSERT INTO trade_runs (kind, trigger, trade_date, status, finished_at, signal_date, picks, orders_planned, "
            "orders_accepted, orders_filled, note) VALUES ('entry', 'synthetic', %s, 'success', now(), %s, %s, 5, 0, 0, "
            "'SYNTHETIC 재현: 주문 단계가 예외 없이 건너뛰어졌는데 success 로 기록 (구버전 동작)') RETURNING id",
            (today, today, json.dumps([{"symbol": "005930"}] * 5))).fetchone()[0]
        zero = conn.execute(
            "INSERT INTO trade_runs (kind, trigger, trade_date, status, finished_at, signal_date, picks, note) "
            "VALUES ('entry', 'synthetic', %s, 'failed', now(), %s, '[]', 'SYNTHETIC 재현: 신호 0건') RETURNING id",
            (today, today)).fetchone()[0]
        col = conn.execute(
            "INSERT INTO collection_status (trigger, status, started_at, finished_at, note) "
            "VALUES ('manual', 'failed', %s, %s, 'SYNTHETIC 재현: KIS 응답 없음으로 수집 실패') RETURNING id", (now, now)).fetchone()[0]
        conn.commit()
        print(f"synthetic 행: trade_runs #{silent}(조용한 실패) #{zero}(신호 0) · collection_status #{col}(수집 실패)")

        mine = {f"silent:{today}:{silent}", f"signal0:{today}:{zero}", f"runfail:{today}:{zero}", f"data:{today}:failed"}
        try:
            sent = alerts.run_checks(conn, now=now, select=lambda k: k in mine)
            by = {r["key"]: r for r in sent}
            check("조용한 실패 탐지 · Telegram 발송", by.get(f"silent:{today}:{silent}", {}).get("sent") is True,
                  f"message_id={by.get(f'silent:{today}:{silent}', {}).get('message_id')}")
            check("신호 0건 탐지 · 발송", by.get(f"signal0:{today}:{zero}", {}).get("sent") is True)
            check("데이터 미수집(수집 failed) 탐지 · 발송", by.get(f"data:{today}:failed", {}).get("sent") is True)
            check("재발 방지: 같은 숫자(계획 5·접수 0)는 이제 failed 판정", trader.judge(5, 0, 0) == "failed")
            again = alerts.run_checks(conn, now=now, select=lambda k: k in mine)
            check("같은 문제 재검사 → 중복 발송 없음", again == [], f"{len(again)}건")
        finally:
            conn.execute("DELETE FROM trade_runs WHERE id IN (%s, %s)", (silent, zero))
            conn.execute("DELETE FROM collection_status WHERE id = %s", (col,))
            conn.commit()
            print("synthetic 행 삭제 (alerts 발송 이력은 남김)")
    print(f"\n결과: {sum(results)}/{len(results)} PASS")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
