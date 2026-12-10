#!/usr/bin/env bash
# 읽기 전용 운영 상태 요약 (Hermes 텔레그램 에이전트 · 사람 공용). 아무것도 바꾸지 않는다.
#   bash ~/mini_trading_system/deploy/hermes/mts_status.sh [system|services|collect|trade|all]
# 비밀값(.env 내용, DATABASE_URL, 키)은 출력하지 않는다.
set -uo pipefail
APP_DIR="${APP_DIR:-$HOME/mini_trading_system}"
what="${1:-all}"

system() {
  echo "## EC2 시스템"
  echo "시각: $(date '+%Y-%m-%d %H:%M:%S %Z') · 부팅: $(uptime -s) · $(uptime -p)"
  echo "부하(1/5/15분): $(cut -d' ' -f1-3 /proc/loadavg) · CPU $(nproc)개"
  free -m | awk 'NR==2{printf "메모리: 사용 %sMB / 전체 %sMB (가용 %sMB)\n",$3,$2,$7} NR==3{printf "Swap: 사용 %sMB / %sMB\n",$3,$2}'
  df -h / | awk 'NR==2{printf "디스크(/): 사용 %s / %s (%s)\n",$3,$2,$5}'
}

services() {
  echo "## 서비스"
  for s in mts-api nginx hermes-gateway; do
    printf '%-16s %s (재시작 %s회, 메모리 %s)\n' "$s" "$(systemctl is-active $s)" \
      "$(systemctl show $s -p NRestarts --value)" \
      "$(systemctl show $s -p MemoryCurrent --value | awk '{ if ($1 ~ /^[0-9]+$/) printf "%dMB", $1/1048576; else print "-" }')"
  done
  for t in mts-collector mts-fills mts-trade-entry mts-trade-exit mts-ops-check; do
    systemctl list-timers $t.timer --no-pager | sed -n 2p | awk -v t=$t '{printf "%-16s 다음 %s %s %s · 직전 %s %s %s
", t, $1, $2, $3, $6, $7, $8}'
  done
  printf 'API /health: %s\n' "$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1/api/health)"
}

collect() {
  echo "## 장 마감 자동 수집 (클라우드 DB)"
  ( cd "$APP_DIR/backend" && set -a && . "$APP_DIR/.env" && set +a && "$APP_DIR/.venv/bin/python" - <<'PY'
import os, psycopg
with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=15) as c:
    mx, n_sym = c.execute("SELECT max(ts), count(DISTINCT symbol) FROM daily_candles").fetchone()
    n_last = c.execute("SELECT count(*) FROM daily_candles WHERE ts = %s", (mx,)).fetchone()[0]
    total = c.execute("SELECT count(*) FROM daily_candles").fetchone()[0]
    print(f"daily_candles 최신 일자: {mx} ({n_last}/{n_sym}종목) · 전체 {total:,}행")
    print("최근 실행 5건 (KST):")
    for r in c.execute("""SELECT to_char(started_at AT TIME ZONE 'Asia/Seoul','MM-DD HH24:MI'), trigger, status,
                                 symbols_failed, symbols_total, rows_new, latest_date, coalesce(left(note,60),'')
                          FROM collection_status ORDER BY id DESC LIMIT 5"""):
        print(f"  {r[0]} {r[1]:9} {r[2]:8} 실패 {r[3]}/{r[4]} 신규 {r[5]}행 최신 {r[6]} {r[7]}")
PY
  ) 2>&1 | sed -E 's#postgresql://[^ ]+#<DATABASE_URL>#g'
}

trade() {
  echo "## 모의투자 자동 운전 · 알람 (클라우드 DB)"
  ( cd "$APP_DIR/backend" && set -a && . "$APP_DIR/.env" && set +a && "$APP_DIR/.venv/bin/python" - <<'PY'
import os, psycopg
with psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=15) as c:
    print("최근 자동 운전 6건 (KST):")
    for r in c.execute("""SELECT to_char(started_at AT TIME ZONE 'Asia/Seoul','MM-DD HH24:MI'), kind, trigger, status,
                                 orders_planned, orders_accepted, orders_filled,
                                 coalesce((SELECT string_agg(p->>'symbol', ',') FROM jsonb_array_elements(picks) p), ''),
                                 coalesce(left(note, 50), '')
                          FROM trade_runs ORDER BY id DESC LIMIT 6"""):
        print(f"  {r[0]} {r[1]:5} {r[2]:9} {r[3]:8} 계획 {r[4]} 접수 {r[5]} 체결 {r[6]} [{r[7]}] {r[8]}")
    print("오늘 주문 (상태별):", dict(c.execute("""SELECT status, count(*) FROM paper_orders
        WHERE (created_at AT TIME ZONE 'Asia/Seoul')::date = (now() AT TIME ZONE 'Asia/Seoul')::date GROUP BY status""").fetchall()))
    r = c.execute("SELECT to_char(checked_at AT TIME ZONE 'Asia/Seoul','MM-DD HH24:MI'), ok, diffs FROM reconciliations ORDER BY id DESC LIMIT 1").fetchone()
    print(f"최근 잔고 정합: {r[0]} {'일치' if r[1] else '불일치 ' + str(r[2])}" if r else "최근 잔고 정합: 없음")
    print("최근 알람 5건:")
    for r in c.execute("""SELECT to_char(created_at AT TIME ZONE 'Asia/Seoul','MM-DD HH24:MI'), kind, sent, left(message, 70)
                          FROM alerts ORDER BY id DESC LIMIT 5"""):
        print(f"  {r[0]} {r[1]:14} {'발송' if r[2] else '미발송'} {r[3]}")
PY
  ) 2>&1 | sed -E 's#postgresql://[^ ]+#<DATABASE_URL>#g'
}

case "$what" in
  system) system ;;
  services) services ;;
  collect) collect ;;
  trade) trade ;;
  all) system; echo; services; echo; collect; echo; trade ;;
  *) echo "usage: $0 [system|services|collect|trade|all]"; exit 2 ;;
esac
