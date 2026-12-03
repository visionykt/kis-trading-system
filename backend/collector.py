"""장 마감 후 일일 데이터 자동 수집 (스케줄러 · 수동 실행 공통 진입점).

  python collector.py --trigger scheduled      # systemd timer / cron 이 호출 (주말이면 건너뜀)
  python collector.py --trigger manual --force # 수동 실행 (주말에도 실행)

동작: universe.backfill() 로 KOSPI100 전 종목의 최신 일봉을 마지막 적재일부터 이어 받아
daily_candles 에 ON CONFLICT 업서트하고, 실행 결과를 collection_status 에 남긴다.
같은 날 몇 번을 다시 실행해도 행이 늘지 않는다 (rows_new = 0).

종료 코드: 0 = success/partial/skipped, 1 = failed, 3 = 이미 다른 수집이 실행 중
"""
import argparse
import sys
from datetime import date, datetime, timedelta

import candles
import db
import universe

STALE_RUNNING = timedelta(minutes=60)  # 이보다 오래된 running 행은 비정상 종료로 보고 무시한다


def decide_status(total: int, failed: int) -> str:
    """전 종목 성공 = success, 일부 실패 = partial, 전부 실패(또는 종목 없음) = failed."""
    if total == 0 or failed >= total:
        return "failed"
    return "partial" if failed else "success"


def is_weekend(now: datetime | None = None) -> bool:
    return (now or datetime.now(candles.KST)).weekday() >= 5


def _count_and_latest() -> tuple[int, date | None]:
    with db.connect() as conn:
        return conn.execute("SELECT count(*), max(ts) FROM daily_candles").fetchone()


def _start_run(trigger: str) -> int | None:
    """running 행을 만든다. 최근 60분 안에 이미 running 이 있으면 None (중복 실행 방지)."""
    with db.connect() as conn:
        row = conn.execute(
            "INSERT INTO collection_status (trigger, status) "
            "SELECT %s, 'running' WHERE NOT EXISTS ("
            "  SELECT 1 FROM collection_status WHERE status = 'running' AND started_at > now() - %s::interval"
            ") RETURNING id",
            (trigger, f"{int(STALE_RUNNING.total_seconds())} seconds"),
        ).fetchone()
    return row[0] if row else None


def _finish_run(run_id: int, status: str, **cols) -> None:
    sets = ", ".join(f"{k} = %({k})s" for k in cols)
    with db.connect() as conn:
        conn.execute(
            f"UPDATE collection_status SET status = %(status)s, finished_at = now(){', ' + sets if sets else ''} WHERE id = %(id)s",
            {"status": status, "id": run_id, **cols},
        )


def run_collection(trigger: str = "scheduled", force: bool = False, log=print) -> dict:
    """수집 1회를 실행하고 collection_status 에 기록한다. 결과 dict 를 돌려준다."""
    db.init_schema()
    run_id = _start_run(trigger)
    if run_id is None:
        return {"status": "busy", "note": "다른 수집이 이미 실행 중입니다."}

    if trigger == "scheduled" and not force and is_weekend():
        _finish_run(run_id, "skipped", note="주말 - 건너뜀")
        return {"id": run_id, "status": "skipped", "note": "주말 - 건너뜀"}

    try:
        before_cnt, _ = _count_and_latest()
        res = universe.backfill(log=log)
        after_cnt, latest = _count_and_latest()
    except Exception as e:  # DB/네트워크 등 예기치 못한 오류도 반드시 기록한다
        _finish_run(run_id, "failed", note=f"{type(e).__name__}: {e}"[:500])
        raise

    failed = len(res["failed"])
    status = decide_status(res["symbols"], failed)
    new_rows = after_cnt - before_cnt
    note = None
    if failed:
        note = "실패 종목: " + ", ".join(f["symbol"] for f in res["failed"][:20])
    elif res["rows"] and new_rows == 0:
        note = "신규 행 없음 (휴장일이거나 이미 최신)"
    _finish_run(run_id, status, symbols_total=res["symbols"], symbols_failed=failed,
                rows_upserted=res["rows"], rows_new=new_rows, latest_date=latest, note=note)
    return {"id": run_id, "status": status, "symbols_total": res["symbols"], "symbols_failed": failed,
            "rows_upserted": res["rows"], "rows_new": new_rows,
            "latest_date": latest.isoformat() if latest else None, "note": note}


def recent_runs(limit: int = 20) -> list[dict]:
    cols = ["id", "started_at", "finished_at", "trigger", "status", "symbols_total", "symbols_failed",
            "rows_upserted", "rows_new", "latest_date", "note"]
    with db.connect() as conn:
        rows = conn.execute(
            f"SELECT {', '.join(cols)} FROM collection_status ORDER BY id DESC LIMIT %s", (limit,)
        ).fetchall()
    out = []
    for r in rows:
        d = dict(zip(cols, r))
        for k in ("started_at", "finished_at", "latest_date"):
            d[k] = d[k].isoformat() if d[k] else None
        out.append(d)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trigger", choices=("scheduled", "manual"), default="scheduled")
    ap.add_argument("--force", action="store_true", help="주말에도 실행")
    args = ap.parse_args(argv)
    try:
        res = run_collection(args.trigger, args.force)
    except Exception as e:
        print(f"[collector] 실패: {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    print(f"[collector] {res}")
    if res["status"] == "busy":
        return 3
    return 1 if res["status"] == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
