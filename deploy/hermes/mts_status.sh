#!/usr/bin/env bash
# 읽기 전용 운영 상태 요약 (Hermes 텔레그램 에이전트 · 사람 공용). 아무것도 바꾸지 않는다.
#   bash ~/mini_trading_system/deploy/hermes/mts_status.sh [system|services|collect|all]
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
  systemctl list-timers mts-collector.timer --no-pager | sed -n 2p | awk '{print "수집 타이머 다음 실행: "$1" "$2" "$3" · 직전: "$6" "$7" "$8}'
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

case "$what" in
  system) system ;;
  services) services ;;
  collect) collect ;;
  all) system; echo; services; echo; collect ;;
  *) echo "usage: $0 [system|services|collect|all]"; exit 2 ;;
esac
