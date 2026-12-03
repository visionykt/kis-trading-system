# Week 12 — EC2 + 클라우드 DB(RDS / Neon) 이관 가이드

구성: **내 PC**(ssh) → **EC2 Ubuntu**(nginx `127.0.0.1:80` → uvicorn `127.0.0.1:8000`, systemd timer) → **Amazon RDS PostgreSQL** (운영 중 · 같은 VPC 사설 접속) 또는 Neon (대안)
인터넷에 여는 포트는 SSH(22, 내 IP만) 뿐이다. 웹 화면은 `ssh -L` 포워딩으로 본다.

| 파일 | 역할 |
|---|---|
| `setup_server.sh` | EC2 에서 실행: 패키지 · uv + Python 3.12 venv · nginx · systemd 설치/갱신 (재실행 안전) |
| `nginx/mts.conf` | EC2 nginx: 정적 프론트 + `/api/` 프록시 (127.0.0.1 바인딩) |
| `nginx/docker-local.conf` | 로컬 docker-compose 프론트용 동일 구조 |
| `systemd/mts-api.service` | uvicorn 상시 구동 (재부팅 자동 복구) |
| `systemd/mts-collector.{service,timer}` | 평일 16:00 KST 일일 수집 |
| `../backend/requirements-server.txt` | 서버용 최소 의존성 (torch/lightgbm/sklearn/matplotlib 제외) |
| `../backend/collector.py` | 수집 CLI (`--trigger scheduled|manual`) · `collection_status` 기록 |
| `../backend/migrate_data.py` | 로컬 DB → 클라우드 DB 데이터 이관 + 행 수 대조 |

## 0. 사전 준비 (한 번만)
1. **DB** — 운영 중인 구성은 **RDS PostgreSQL**(EC2 와 같은 VPC · 퍼블릭 접근 끔 · 인바운드 5432 는 EC2 보안그룹만). 연결 문자열 `postgresql://USER:PASS@<엔드포인트>:5432/<db>?sslmode=require`.
   대안 **Neon**: 프로젝트 생성 → Connection string 복사. 리전은 EC2(ap-southeast-2) 와 가까운 곳(Sydney 가 있으면 그곳)을 고른다. `?sslmode=require` 포함.
2. **KIS 모의투자 앱키** 발급 (실전 키를 서버에 두지 않는다). `.env` 에 `KIS_ENV=mock`.
3. 내 PC `~/.ssh/config` 의 `my-ec2` 별칭으로 접속되는지 확인: `ssh my-ec2`.

## 1. 코드 받기 (EC2)
레포가 private 이므로 인증이 필요하다. 가장 간단한 방법은 **읽기 전용 Deploy Key**:
```bash
ssh-keygen -t ed25519 -f ~/.ssh/mts_deploy -N "" -C "ec2-deploy"
cat ~/.ssh/mts_deploy.pub     # GitHub 레포 > Settings > Deploy keys 에 추가 (Write 권한 끄기)
printf 'Host github.com\n  IdentityFile ~/.ssh/mts_deploy\n  IdentitiesOnly yes\n' >> ~/.ssh/config
git clone git@github.com:visionykt/kis-trading-system.git ~/mini_trading_system
```
> 이 레포에는 `iot.pem`/`.env` 가 올라가 있지 않다 (`.gitignore`). 키·비밀번호는 서버에서 직접 만든다.

## 2. `.env` 작성 (EC2 안에서만)
```bash
cd ~/mini_trading_system && cp .env.example .env && chmod 600 .env && nano .env
```
필수: `DATABASE_URL`(RDS 또는 Neon) · `KIS_ENV=mock` · `KIS_APP_KEY/SECRET/CANO/ACNT_PRDT_CD`(모의) · `JWT_SECRET`(32자 이상 랜덤) · `ADMIN_INITIAL_PASSWORD`(기본값 `admin1234` 금지). `POSTGRES_*` 는 서버에서 쓰지 않는다.

## 3. 설치 + 기동
```bash
cd ~/mini_trading_system && bash deploy/setup_server.sh
```
Python 은 **uv 가 받은 3.12** 를 `~/mini_trading_system/.venv` 에 격리한다 (시스템 Python 3.14 는 건드리지 않음). 끝에 `/health` 와 타이머 목록이 나오면 성공.

## 4. 데이터 이관 (내 PC, 로컬 Docker 가 떠 있는 상태에서)
```bash
# (1) w10_*/w11_* 스키마를 클라우드 DB 에 먼저 만든다 (코어 테이블은 스크립트가 만든다)
docker exec kis-timescaledb pg_dump -U $POSTGRES_USER -d $POSTGRES_DB -s -t 'w10_*' -t 'w11_*' --no-owner \
  | psql "<클라우드 DATABASE_URL>"
# (2) 행 수 미리 보기 → 이관 → 대조표
docker exec kis-backend python migrate_data.py --dry-run
docker exec -e TARGET_DATABASE_URL='<클라우드 DATABASE_URL>' kis-backend python migrate_data.py
```
대조표의 모든 행이 `OK` 여야 한다. 대상에 행이 있으면 건너뛰며, 다시 올리려면 `--truncate`.

## 5. 검증
```bash
# 내 PC: 웹 화면 (포트를 인터넷에 열지 않고 포워딩)
ssh -L 8080:127.0.0.1:80 my-ec2        # → http://localhost:8080

# EC2: 서비스 · 재부팅 복구
systemctl status mts-api nginx ; systemctl list-timers mts-collector.timer
sudo reboot                              # 재접속 후 위 명령으로 자동 복구 확인

# 수집 즉시 실행 + 멱등성 (2번 실행해도 두 번째 rows_new = 0)
TOKEN=$(curl -s localhost/api/login -H 'content-type: application/json' -d '{"username":"admin","password":"<관리자 비밀번호>"}' | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')
curl -s -X POST localhost/api/collection-status/run-now -H "Authorization: Bearer $TOKEN"
curl -s localhost/api/collection-status       # status / rows_upserted / rows_new / latest_date
journalctl -u mts-collector -n 50 --no-pager   # 타이머 실행 로그
```
`status` 의미: `success` 전 종목 성공 · `partial` 일부 실패(`note` 에 종목) · `failed` 전부 실패 · `skipped` 주말 · `running` 진행 중(60분 넘으면 무시).
`rows_new = 0` 이고 `note = 신규 행 없음` 이면 휴장일이거나 이미 최신이다.

## 6. 갱신 / 운영
- 코드 갱신: `cd ~/mini_trading_system && git pull && bash deploy/setup_server.sh`
- 메모리 확인: `free -m` (Swap 2GB 설정됨). API 는 `MemoryMax=600M`, 수집은 `500M` 로 제한.
- 보안 수칙: 보안그룹은 22(내 IP)만 · DB 비밀번호/KIS 키/`.pem` 은 Git 금지 · 실전 키 금지.

## 알려진 주의
- Neon 은 유휴 시 절전해 첫 접속이 수 초 걸린다 (`DB_CONNECT_TIMEOUT` 기본 20초).
- 휴장일 캘린더는 없다. 평일 휴장일엔 새 행이 없어 `rows_new = 0` 으로 기록된다 (정상).
- 로컬 `docker-compose` 는 기존 timescaledb 볼륨 호환을 위해 이미지를 그대로 둔다. 코드는 timescaledb 없이도 동작한다.
