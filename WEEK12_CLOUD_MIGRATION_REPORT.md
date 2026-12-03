# Week 12 클라우드 이관 리포트 — AWS EC2 + Amazon RDS + 장 마감 자동 수집

작성: 2026-12-03 · 코드: `backend/collector.py`, `backend/migrate_data.py`, `backend/db.py`, `deploy/` · 가이드: `deploy/README.md` · 화면/API: `GET /api/collection-status`, `POST /api/collection-status/run-now`(관리자)

> 이 문서에는 DB 비밀번호 · KIS 키 · 실제 공인 IP · RDS 엔드포인트 · AWS 계정 ID · `.pem` 을 적지 않는다. 모든 값은 EC2 의 `~/mini_trading_system/.env`(권한 600)에만 있다.

## 1. 한 줄 결론

- **개인 PC 없이 동작한다.** 11/26 이관 뒤 1주일 동안 평일 4일(11/27, 11/30, 12/1, 12/2) 모두 16:00:00 KST 에 자동 수집이 돌았다. 4번 모두 `success`, 실패 종목 0/100, 하루 100행 신규 적재.
- **재부팅해도 스스로 복구된다.** 11/26 18:34 재부팅 후 API · nginx · 타이머가 자동으로 올라왔고, 그 뒤 7일간 재시작 0회(`NRestarts=0`)다.
- **다시 돌려도 행이 늘지 않는다(멱등).** 같은 날 두 번째 수동 실행에서 `rows_upserted=100, rows_new=0` 이었다. 매일 자동 실행도 전날 행을 다시 덮어쓰지만(`upsert 200`) 신규는 정확히 100행이다.

## 2. 아키텍처

```
 내 PC ──ssh(22, 내 IP/32 만)──▶ EC2  t3.micro · Ubuntu 26.04 · ap-southeast-2 · Swap 2GB
   └ ssh -L 8080:127.0.0.1:80          ├ nginx      127.0.0.1:80   정적 프론트 + /api → uvicorn
     (웹 화면은 포워딩으로만 봄)        ├ mts-api    127.0.0.1:8000 FastAPI (systemd, Restart=always)
                                        └ mts-collector.timer  평일 16:00 KST → collector.py
                                                    │ 5432 (VPC 내부, 사설 IP)
                                                    ▼
                                         Amazon RDS PostgreSQL 18.3 (같은 리전, 퍼블릭 접근 없음)
                                                    ▲
                           KIS 모의투자 OpenAPI (KIS_ENV=mock, KIS_ORDER_ENABLED=false)
```

| 항목 | 선택 | 이유 |
|---|---|---|
| 인스턴스 | t3.micro (RAM 908MB) + Swap 2GB | 프리 티어. 실사용 메모리 약 400MB, API 66MB · 수집 최대 120MB |
| 실행 방식 | **Docker 없이** Python venv + systemd | 1GB RAM 에서 Docker/timescaledb 오버헤드를 피한다 |
| Python | uv 로 받은 3.12 를 `.venv` 에 격리 | 시스템 Python 과 분리, 로컬 컨테이너(3.12)와 버전 일치 |
| 의존성 | `backend/requirements-server.txt` | 학습용 torch · lightgbm · sklearn · matplotlib 제외 (서버는 서빙 + 수집만) |
| 프론트 | `frontend/` 를 `/var/www/mts` 로 복사, nginx 정적 서빙 | `npm run dev` 같은 상주 개발 서버 없음 |
| DB | **Amazon RDS PostgreSQL** (권장안) | EC2 와 같은 VPC → 사설 IP 로만 접속. `deploy/README.md` 에는 Neon 대안 절차도 있다 |
| 스케줄러 | systemd timer (`OnCalendar=Mon..Fri 16:00 Asia/Seoul`, `Persistent=true`) | API 프로세스와 분리되어 API 재시작과 무관. 꺼져 있다 켜지면 놓친 실행 1회 보충 |

## 3. 네트워크 · 보안

| 점검 | 결과 |
|---|---|
| 인터넷에 열린 포트 | `0.0.0.0:22`(SSH) 뿐. uvicorn `127.0.0.1:8000`, nginx `127.0.0.1:80` 은 로컬 바인딩 |
| SSH 보안그룹 | 본인 IP `/32` 만 허용 (12/3 IP 변경으로 접속 불가 → 규칙 갱신 후 복구) |
| RDS 접근 | 엔드포인트가 PC 와 EC2 모두에서 **사설 IP(172.31.x.x)** 로 풀린다 = 퍼블릭 접근 꺼짐. 인바운드 규칙 원문은 콘솔에서 확인 필요(AWS CLI 미설치로 미검증) |
| 비밀값 | `.env` 는 EC2 에만, 권한 600. 레포 `.gitignore` 에 `.env*`, `*.pem`, `token*.json` 포함 |
| KIS | `KIS_ENV=mock`(모의투자 서버), `KIS_ORDER_ENABLED=false`(주문 API 잠금) |
| CORS | 같은 origin(`/api` 프록시)이라 불필요. 프론트를 분리 배포할 때만 `CORS_ORIGINS` 지정 |

## 4. DB 이관 · 스키마 변경

**스키마(RDS 는 timescaledb 미지원):** `backend/db.py`
- `CREATE EXTENSION timescaledb` 와 `create_hypertable(...)` 제거 → 일반 테이블.
- `PRIMARY KEY (symbol, ts)` 가 종목별 기간 조회와 `ON CONFLICT` 업서트를 담당하고, 날짜 횡단면 조회용으로 `idx_daily_candles_ts (ts DESC)` 를 추가했다.
- 수집 이력 테이블 `collection_status` 신설 (실행 시각 · trigger · 상태 · 종목/실패 수 · upsert/신규 행 수 · 최신 일자 · note).
- `/health` 는 timescaledb 버전 대신 `server_version` 을 돌려준다 (현재 `18.3`).

**데이터:** `backend/migrate_data.py` — 로컬 컨테이너에서 psycopg `COPY` 스트리밍으로 RDS 에 적재하고 행 수 대조표를 출력한다. hypertable 은 `COPY (SELECT ...)` 로 읽어 청크 구조와 무관하게 옮기고, `SERIAL` 시퀀스를 최대 id 로 맞춘다.

RDS 현재 행 수 (2026-12-03 13:50 KST):

| 테이블 | 행 수 | 비고 |
|---|---:|---|
| daily_candles | 180,242 | 100종목 · 2019-06-03 ~ 2026-12-02 · 1,842 거래일 |
| symbols | 100 | KOSPI100 |
| users | 1 | 관리자 |
| collection_status | 9 | 11/26 수동 5회 + 정기 4회 |
| w10_daily / history / metrics / models | 17,040 / 810 / 723 / 6 | Week 10 결과 |
| w11_feature_corr / feature_vif / meta / metrics / placebo | 578 / 34 / 5 / 1,118 / 40 | Week 11 결과 |
| accounts / user_accounts | 0 / 0 | 모의투자 계좌 연결은 Week 13 에서 |

> 이관 직후의 로컬↔RDS 대조표 원본은 보관하지 않았다. 12/3 에는 로컬 컨테이너가 꺼져 있어 재대조하지 못했다.

## 5. 장 마감 자동 수집

`backend/collector.py` (CLI · API 공통 진입점)
1. `running` 행을 먼저 넣는다. 최근 60분 안에 다른 `running` 이 있으면 실행하지 않는다(중복 실행 방지, CLI 종료코드 3 / API 409).
2. `scheduled` 이면서 주말이면 `skipped` 로 끝낸다 (KST 기준).
3. `universe.backfill()` 로 100종목을 마지막 적재일부터 이어 받아 `ON CONFLICT` 업서트.
4. 실행 전후 `count(*)` 차이를 `rows_new` 로 기록한다. 상태는 전 종목 성공 `success` / 일부 실패 `partial` / 전부 실패 또는 종목 0개 `failed`. **종목이 0개여도 조용히 성공 처리하지 않는다.**
5. 예외가 나도 `failed` 와 오류 메시지를 남긴 뒤 종료코드 1 로 끝나 systemd 에도 실패로 보인다.

서비스 제한: `TimeoutStartSec=30min`, `MemoryMax=500M`, `Nice=10`, `NoNewPrivileges=true`. API 와 수집 프로세스는 `KIS_TOKEN_CACHE` 로 같은 토큰 파일을 공유한다(KIS 토큰 발급 1분 1회 제한 대응).

## 6. 검증 기록

### 6-1. 이관 당일 수동 실행 (11/26) — 멱등성

| id | 시각(KST) | 상태 | 실패 | upsert | 신규 | 최신 일자 | 비고 |
|---:|---|---|---:|---:|---:|---|---|
| 1 | 18:31 | failed | 100/100 | 0 | 0 | 11/04 | 이관 직후 설정 단계 |
| 2 | 18:32 | failed | 100/100 | 0 | 0 | 11/04 | 〃 |
| 3 | 18:54 | failed | 100/100 | 0 | 0 | 11/04 | 재부팅 후에도 실패 |
| 4 | 18:57 | **success** | 0 | 1,700 | **1,600** | 11/26 | 18:56 `.env` 수정 · API 재시작 직후. 11/05~11/26 16거래일 백필 |
| 5 | 18:58 | **success** | 0 | 100 | **0** | 11/26 | **같은 날 재실행 → 신규 0행 (멱등 확인)** |

- 1~3회 실패는 100종목 전부가 실패한 설정 문제였고, `.env` 를 고친 직후 해결됐다. 종목별 오류 원문은 터미널에만 출력되어 남지 않았다 → 7절 개선 1.
- 실패해도 `failed` 로 정확히 기록되어 "0건인데 성공" 같은 조용한 실패는 없었다.

### 6-2. 재부팅 복구

11/26 18:34 `sudo reboot` → 18:34:35 부팅. `mts-api` · `nginx` · `mts-collector.timer` 모두 `enabled` 로 자동 기동, 이후 12/3 까지 재시작 0회, `/api/health` 정상.

### 6-3. 1주일 무인 적재 (11/27 ~ 12/2)

| 일자 | 실행 | 소요 | 상태 | 실패 | upsert / 신규 | `daily_candles` 해당일 행 |
|---|---|---|---|---:|---|---:|
| 11/27 (금) | 16:00:00 | 59초 | success | 0 | 200 / 100 | 100 |
| 11/28~29 (주말) | — | — | — | — | — | 0 (정상) |
| 11/30 (월) | 16:00:00 | 63초 | success | 0 | 200 / 100 | 100 |
| 12/01 (화) | 16:00:00 | 59초 | success | 0 | 200 / 100 | 100 |
| 12/02 (수) | 16:00:00 | 61초 | success | 0 | 200 / 100 | 100 |

- `journalctl -u mts-collector` 에 warning 이상 로그 · traceback 0건. 최대 메모리 120MB.
- 평일 누락 종목 0, OHLC 불일치/0 이하 가격/음수 거래량 0건. 중복은 PK 로 원천 차단.
- `Persistent=true` 보충 실행(16:00 이 아닌 실행)이 없다 = 기간 중 서버가 꺼진 적 없음.

### 6-4. 단위 테스트

`backend/tests/test_collector.py` (EC2 venv 에서 실행): `test_decide_status`(종목 0개 → failed 포함), `test_is_weekend_uses_kst` — 2/2 통과.

## 7. 한계와 개선 거리

1. **실패 원인이 DB 에 남지 않는다.** `note` 에는 실패 종목 코드만 있고 오류 메시지가 없다. 종목별 첫 오류 메시지를 `note` 에 함께 남겨야 한다 (Week 13 알람과 연결).
2. **휴장일 캘린더가 없다.** 평일 휴장일에도 실행되어 `success, rows_new=0, note=신규 행 없음` 으로 남는다. 지금은 "정상 휴장"과 "데이터가 안 들어옴"이 구분되지 않는다 → Week 13 데이터 미수집 알람의 조건으로 쓴다.
3. **배포가 git 이 아니라 파일 복사다.** EC2 의 `~/mini_trading_system` 에 `.git` 이 없어 서버 코드가 어느 커밋인지 알 수 없다. 이 커밋 이후 Deploy Key + `git pull && bash deploy/setup_server.sh` 로 바꾼다.
4. **SSH 출처 IP 가 바뀌면 접속이 끊긴다.** 12/3 에 실제로 발생했다. Tailscale(Week 13 확장 과제) 또는 SSM Session Manager 를 검토한다. 현재 SSM 은 인스턴스 역할이 없어 동작하지 않는다.
5. 알람이 아직 없다. 실패해도 사람이 로그를 보기 전까지 모른다 → Week 13 텔레그램 알람.

## 8. 재현 · 운영 명령

```bash
# 설치/갱신 (EC2, 재실행 안전)
cd ~/mini_trading_system && bash deploy/setup_server.sh

# 상태
systemctl status mts-api nginx --no-pager
systemctl list-timers mts-collector.timer --no-pager
journalctl -u mts-collector -n 50 --no-pager

# 수동 수집 + 멱등성 (두 번째 실행의 rows_new 가 0 이어야 한다)
cd ~/mini_trading_system/backend && set -a && . ../.env && set +a
../.venv/bin/python collector.py --trigger manual --force
curl -s localhost/api/collection-status | python3 -m json.tool | head -40

# 웹 화면 (내 PC)
ssh -L 8080:127.0.0.1:80 my-ec2    # → http://localhost:8080
```

설정 템플릿: `deploy/systemd/*.service|*.timer` (`@APP_DIR@`, `@RUN_USER@` 를 `setup_server.sh` 가 치환), `deploy/nginx/mts.conf`, `.env.example`.
