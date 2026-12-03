"""로컬 DB -> 클라우드 DB(Neon 등) 데이터 이관 (psycopg COPY 스트리밍).

사용법 (로컬 컨테이너에서 실행; 원본은 컨테이너의 DATABASE_URL, 대상은 TARGET_DATABASE_URL):
  docker exec -e TARGET_DATABASE_URL='postgresql://...?sslmode=require' kis-backend python migrate_data.py --dry-run
  docker exec -e TARGET_DATABASE_URL='postgresql://...?sslmode=require' kis-backend python migrate_data.py

- 코어 테이블(users, accounts, user_accounts, symbols, daily_candles, collection_status)은 대상에 스키마를 만든 뒤 복사한다.
- w10_* / w11_* 는 대상에 테이블이 먼저 있어야 한다 (없으면 pg_dump -s 안내를 출력하고 건너뜀).
- hypertable 은 COPY (SELECT ...) 로 읽어 청크 구조와 무관하게 전체 행을 가져온다. timescaledb 객체는 옮기지 않는다.
- 대상 테이블에 이미 행이 있으면 건너뛴다 (--truncate 로 비우고 다시 적재). 끝에 행 수 대조표를 출력한다.
"""
import argparse
import os
import sys

import psycopg

CORE = ["users", "accounts", "user_accounts", "symbols", "daily_candles", "collection_status"]
SERIAL = {"users": "id", "accounts": "id", "collection_status": "id"}


def _tables(conn, prefixes=("w10_", "w11_")) -> list[str]:
    rows = conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public' ORDER BY tablename").fetchall()
    names = [r[0] for r in rows if r[0].startswith(prefixes)]
    return sorted(names, key=lambda n: (n.split("_")[0], n != n.split("_")[0] + "_models", n))  # *_models 를 먼저 (FK 순서)


def _exists(conn, t) -> bool:
    return conn.execute("SELECT to_regclass(%s)", (f"public.{t}",)).fetchone()[0] is not None


def _cols(conn, t) -> list[str]:
    return [r[0] for r in conn.execute(
        "SELECT column_name FROM information_schema.columns WHERE table_schema='public' AND table_name=%s ORDER BY ordinal_position", (t,))]


def _count(conn, t) -> int:
    return conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="복사하지 않고 원본 행 수만 출력")
    ap.add_argument("--truncate", action="store_true", help="대상 테이블을 비우고 다시 적재")
    args = ap.parse_args()

    src_url, dst_url = os.environ["DATABASE_URL"], os.environ.get("TARGET_DATABASE_URL")
    if not dst_url and not args.dry_run:
        print("TARGET_DATABASE_URL 이 필요합니다.", file=sys.stderr)
        return 2
    if dst_url and dst_url == src_url:
        print("원본과 대상이 같습니다. 중단합니다.", file=sys.stderr)
        return 2

    src = psycopg.connect(src_url, connect_timeout=20)
    dst = psycopg.connect(dst_url, connect_timeout=30) if dst_url else None
    try:
        tables = [t for t in CORE if _exists(src, t)] + _tables(src)
        if args.dry_run:
            for t in tables:
                print(f"{t:28} 원본 {_count(src, t):>9,}")
            return 0

        os.environ["DATABASE_URL"] = dst_url  # 대상에 코어 스키마 생성 (db.init_schema 는 DATABASE_URL 을 읽는다)
        import db
        db.init_schema()

        report = []
        for t in tables:
            if not _exists(dst, t):
                print(f"[건너뜀] {t}: 대상에 테이블이 없습니다.  pg_dump -s -t '{t}' 로 스키마를 먼저 만드세요.")
                report.append((t, _count(src, t), None))
                continue
            if args.truncate:
                dst.execute(f"TRUNCATE {t} CASCADE")
                dst.commit()
            elif _count(dst, t):
                print(f"[건너뜀] {t}: 대상에 이미 {_count(dst, t):,}행이 있습니다 (--truncate 로 덮어쓰기).")
                report.append((t, _count(src, t), _count(dst, t)))
                continue
            cols = ", ".join(_cols(src, t))
            with src.cursor().copy(f"COPY (SELECT {cols} FROM {t}) TO STDOUT") as out, \
                    dst.cursor().copy(f"COPY {t} ({cols}) FROM STDIN") as inp:
                for chunk in out:
                    inp.write(chunk)
            dst.commit()
            if t in SERIAL:  # 시퀀스를 최대 id 로 맞춰 이후 INSERT 가 충돌하지 않게
                c = SERIAL[t]
                dst.execute(f"SELECT setval(pg_get_serial_sequence('{t}', '{c}'), coalesce((SELECT max({c}) FROM {t}), 1), (SELECT count(*) > 0 FROM {t}))")
                dst.commit()
            report.append((t, _count(src, t), _count(dst, t)))
            print(f"[완료] {t}")

        print(f"\n{'table':28} {'source':>10} {'target':>10}  일치")
        ok = True
        for t, s, d in report:
            match = d is not None and s == d
            ok &= match
            print(f"{t:28} {s:>10,} {('-' if d is None else format(d, ',')):>10}  {'OK' if match else 'DIFF'}")
        return 0 if ok else 1
    finally:
        src.close()
        if dst:
            dst.close()


if __name__ == "__main__":
    sys.exit(main())
