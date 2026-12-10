#!/usr/bin/env bash
# EC2(Ubuntu) 에서 실행하는 설치/갱신 스크립트. 여러 번 실행해도 안전하다 (재실행 = 코드 갱신 + 재시작).
#
#   cd ~/mini_trading_system && bash deploy/setup_server.sh
#
# 사전 조건: 레포가 ~/mini_trading_system 에 clone 되어 있고 .env 가 같은 폴더에 있다 (deploy/README.md 참고).
set -euo pipefail

APP_DIR="${APP_DIR:-$HOME/mini_trading_system}"
RUN_USER="${RUN_USER:-$(id -un)}"
PY_VERSION="${PY_VERSION:-3.12}"
WEB_ROOT=/var/www/mts

say() { printf '\n== %s ==\n' "$*"; }
cd "$APP_DIR"

[ -f .env ] || { echo ".env 가 없습니다: $APP_DIR/.env  (.env.example 참고)"; exit 1; }
grep -qE '^DATABASE_URL=.+' .env || { echo ".env 에 DATABASE_URL 이 없습니다."; exit 1; }
chmod 600 .env

say "1/6 시스템 패키지 + 타임존"
sudo apt-get update -y
sudo apt-get install -y --no-install-recommends nginx git curl ca-certificates rsync
sudo timedatectl set-timezone Asia/Seoul        # 로그/날짜를 KST 로 (타이머는 자체적으로 Asia/Seoul 로 해석)

say "2/6 uv + Python ${PY_VERSION} 가상환경 (시스템 Python 과 격리)"
if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
[ -d .venv ] || uv venv --python "$PY_VERSION" .venv
uv pip install --python .venv/bin/python -r backend/requirements-server.txt
.venv/bin/python --version

say "3/6 KIS 토큰 캐시 디렉터리 (API 와 수집 프로세스가 공유)"
mkdir -p "$HOME/.cache/mts" && chmod 700 "$HOME/.cache/mts"
grep -q '^KIS_TOKEN_CACHE=' .env || echo "KIS_TOKEN_CACHE=$HOME/.cache/mts/kis_token.json" >> .env

say "4/6 프론트엔드 정적 파일 -> ${WEB_ROOT} (nginx 가 읽을 수 있는 위치)"
sudo mkdir -p "$WEB_ROOT"
sudo rsync -a --delete frontend/ "$WEB_ROOT"/

say "5/6 nginx (127.0.0.1:80 에만 바인딩)"
sudo cp deploy/nginx/mts.conf /etc/nginx/sites-available/mts
sudo ln -sf /etc/nginx/sites-available/mts /etc/nginx/sites-enabled/mts
sudo rm -f /etc/nginx/sites-enabled/default
sudo nginx -t
sudo systemctl enable --now nginx
sudo systemctl reload nginx

say "6/6 systemd 서비스 + 타이머 (수집 16:00 · 체결통보 08:50 · 자동 운전 15:12/09:01 · 운영 검사)"
UNITS="mts-api.service mts-collector.service mts-collector.timer mts-fills.service mts-fills.timer mts-trade-entry.service mts-trade-entry.timer mts-trade-exit.service mts-trade-exit.timer mts-ops-check.service mts-ops-check.timer"
TIMERS="mts-collector.timer mts-fills.timer mts-trade-entry.timer mts-trade-exit.timer mts-ops-check.timer"
for f in $UNITS; do
  sed -e "s|@APP_DIR@|$APP_DIR|g" -e "s|@RUN_USER@|$RUN_USER|g" "deploy/systemd/$f" | sudo tee "/etc/systemd/system/$f" >/dev/null
done
sudo systemctl daemon-reload
sudo systemctl enable mts-api.service $TIMERS
sudo systemctl restart mts-api.service
sudo systemctl start $TIMERS

say "상태"
sleep 3
systemctl --no-pager --lines=0 status mts-api.service | head -4 || true
systemctl list-timers mts-collector.timer --no-pager
curl -fsS http://127.0.0.1:8000/health && echo
curl -fsS http://127.0.0.1/api/health >/dev/null && echo "nginx -> api 프록시 OK"
