"""사용자/계좌 스키마 생성과 초기 관리자 시드."""
import os

import psycopg

import security

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id            SERIAL PRIMARY KEY,
    username      VARCHAR(50)  NOT NULL UNIQUE,
    password_hash VARCHAR(100) NOT NULL,
    role          VARCHAR(10)  NOT NULL DEFAULT 'user' CHECK (role IN ('admin', 'user')),
    created_at    TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS accounts (
    id             SERIAL PRIMARY KEY,
    account_number VARCHAR(20)  NOT NULL UNIQUE,
    account_name   VARCHAR(100) NOT NULL,
    created_at     TIMESTAMPTZ  NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS user_accounts (
    user_id    INTEGER NOT NULL REFERENCES users(id)    ON DELETE CASCADE,
    account_id INTEGER NOT NULL REFERENCES accounts(id) ON DELETE CASCADE,
    PRIMARY KEY (user_id, account_id)
);
CREATE INDEX IF NOT EXISTS idx_user_accounts_account ON user_accounts(account_id);

-- 일봉 OHLCV (수정주가 기준). 1행 = 1종목의 하루 캔들
-- 일반 PostgreSQL 테이블이다 (RDS/Neon 등 timescaledb 가 없는 DB 에서도 동작).
-- PRIMARY KEY (symbol, ts) 가 종목별 기간 조회와 ON CONFLICT 업서트를 모두 지원한다.
CREATE TABLE IF NOT EXISTS daily_candles (
    symbol VARCHAR(12)   NOT NULL,
    ts     DATE          NOT NULL,
    open   NUMERIC(14,2) NOT NULL,
    high   NUMERIC(14,2) NOT NULL,
    low    NUMERIC(14,2) NOT NULL,
    close  NUMERIC(14,2) NOT NULL,
    volume BIGINT        NOT NULL,
    PRIMARY KEY (symbol, ts)
);
CREATE INDEX IF NOT EXISTS idx_daily_candles_ts ON daily_candles (ts DESC);  -- 날짜 횡단면/최신일 조회용

-- 백테스트 유니버스 (예: KOSPI 100)
CREATE TABLE IF NOT EXISTS symbols (
    symbol   VARCHAR(12)  PRIMARY KEY,
    name     VARCHAR(100) NOT NULL,
    sector   VARCHAR(50),
    universe VARCHAR(30)  NOT NULL DEFAULT 'KOSPI100'
);

-- 장 마감 일일 수집 실행 이력 (스케줄러/수동 실행 공통). 1행 = 1회 실행
CREATE TABLE IF NOT EXISTS collection_status (
    id              SERIAL PRIMARY KEY,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at     TIMESTAMPTZ,
    trigger         VARCHAR(12) NOT NULL CHECK (trigger IN ('scheduled', 'manual')),
    status          VARCHAR(10) NOT NULL CHECK (status IN ('running', 'success', 'partial', 'failed', 'skipped')),
    symbols_total   INTEGER,
    symbols_failed  INTEGER,
    rows_upserted   INTEGER,   -- KIS 에서 받아 upsert 한 행 수 (재실행하면 같은 값이 나온다)
    rows_new        INTEGER,   -- 실행 전후 daily_candles 행 수 차이 (재실행하면 0 이어야 한다 = 멱등)
    latest_date     DATE,      -- 실행 후 daily_candles 의 최신 거래일
    note            TEXT
);
CREATE INDEX IF NOT EXISTS idx_collection_status_started ON collection_status (started_at DESC);

-- Week 13 모의투자 주문 생명주기. 1행 = KIS 에 보낸(또는 보내려다 막힌) 주문 1건 (신규·정정·취소 각각 1행)
-- 전송 전에 'pending' 으로 먼저 기록하고 응답에 따라 갱신한다 -> 응답 유실(타임아웃)도 'unknown' 으로 남는다.
CREATE TABLE IF NOT EXISTS paper_orders (
    id              SERIAL PRIMARY KEY,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    account_id      INTEGER REFERENCES accounts(id) ON DELETE SET NULL,
    user_id         INTEGER REFERENCES users(id)    ON DELETE SET NULL,
    source          VARCHAR(12) NOT NULL DEFAULT 'manual',   -- manual | verify | scheduler
    run_id          INTEGER,                                 -- 자동 운전 실행(trade_runs.id)
    action          VARCHAR(8)  NOT NULL CHECK (action IN ('new', 'revise', 'cancel')),
    parent_id       INTEGER REFERENCES paper_orders(id),     -- 정정·취소의 원주문 행
    symbol          VARCHAR(12) NOT NULL,
    side            VARCHAR(4)  NOT NULL CHECK (side IN ('buy', 'sell')),
    order_type      VARCHAR(6)  NOT NULL CHECK (order_type IN ('limit', 'market')),
    quantity        INTEGER     NOT NULL,
    requested_price INTEGER,                                 -- 사용자가 낸 가격 (호가 보정 전)
    price           INTEGER,                                 -- KIS 에 실제로 보낸 가격
    ref_price       NUMERIC(14,2),                           -- 백테스트가 가정한 체결가 (슬리피지 비교용)
    status          VARCHAR(10) NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'accepted', 'rejected', 'unknown', 'partial', 'filled', 'cancelled', 'replaced')),
    order_no        VARCHAR(20),
    krx_org_no      VARCHAR(10),
    kis_msg_cd      VARCHAR(20),
    kis_msg         TEXT,
    filled_qty      INTEGER     NOT NULL DEFAULT 0,
    avg_fill_price  NUMERIC(14,2)
);
CREATE INDEX IF NOT EXISTS idx_paper_orders_account ON paper_orders (account_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_paper_orders_order_no ON paper_orders (order_no);

-- WebSocket 실시간 체결통보 원문 기록. 1행 = 통보 1건 (접수·정정·취소·거부·체결)
CREATE TABLE IF NOT EXISTS order_notices (
    id            SERIAL PRIMARY KEY,
    received_at   TIMESTAMPTZ NOT NULL DEFAULT now(),
    order_no      VARCHAR(20),
    orig_order_no VARCHAR(20),
    symbol        VARCHAR(12),
    side          VARCHAR(4),
    is_fill       BOOLEAN NOT NULL,          -- true = 체결, false = 접수/정정/취소/거부 통보
    rejected      BOOLEAN NOT NULL DEFAULT false,
    qty           INTEGER,
    price         NUMERIC(14,2),
    fill_time     VARCHAR(6),
    raw           TEXT NOT NULL              -- 계좌번호·고객ID 필드는 가려서 저장
);
CREATE INDEX IF NOT EXISTS idx_order_notices_order_no ON order_notices (order_no);

-- 모의투자 자동 운전 실행 이력. 1행 = 실행 1회 (entry: D 장 마감 전 Top-K 매수 / exit: D+1 시가 청산)
CREATE TABLE IF NOT EXISTS trade_runs (
    id               SERIAL PRIMARY KEY,
    kind             VARCHAR(5)  NOT NULL CHECK (kind IN ('entry', 'exit')),
    trigger          VARCHAR(10) NOT NULL CHECK (trigger IN ('scheduled', 'manual', 'synthetic')),
    started_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at      TIMESTAMPTZ,
    trade_date       DATE        NOT NULL,
    status           VARCHAR(8)  NOT NULL CHECK (status IN ('running', 'success', 'partial', 'failed', 'skipped')),
    account_id       INTEGER REFERENCES accounts(id) ON DELETE SET NULL,
    entry_run_id     INTEGER REFERENCES trade_runs(id),   -- exit 가 청산한 entry
    signal_date      DATE,
    picks            JSONB,                               -- [{symbol, score, close, qty}]
    orders_planned   INTEGER NOT NULL DEFAULT 0,
    orders_accepted  INTEGER NOT NULL DEFAULT 0,
    orders_filled    INTEGER NOT NULL DEFAULT 0,
    note             TEXT
);
CREATE INDEX IF NOT EXISTS idx_trade_runs_started ON trade_runs (started_at DESC);

-- 관리자 제어값 (auto_trade = on/off). 행이 없으면 기본값(on)
CREATE TABLE IF NOT EXISTS app_settings (
    key        VARCHAR(30) PRIMARY KEY,
    value      TEXT NOT NULL,
    updated_by VARCHAR(50),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Telegram 알람 발송 이력 · 중복 방지. dedup_key 가 같으면 다시 보내지 않는다 (예: silent:2026-12-10:run42)
CREATE TABLE IF NOT EXISTS alerts (
    id         SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    kind       VARCHAR(20) NOT NULL,     -- silent_failure | order_failure | data_missing | signal_zero | run_missing
    dedup_key  VARCHAR(100) NOT NULL UNIQUE,
    message    TEXT NOT NULL,
    sent       BOOLEAN NOT NULL DEFAULT false,
    error      TEXT
);

-- 내부 포지션(paper_orders 체결 합계) <-> 증권사 잔고 정합 결과. 1행 = 정합 검사 1회
CREATE TABLE IF NOT EXISTS reconciliations (
    id          SERIAL PRIMARY KEY,
    checked_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    account_id  INTEGER REFERENCES accounts(id) ON DELETE SET NULL,
    ok          BOOLEAN NOT NULL,
    diffs       JSONB   NOT NULL             -- [{symbol, internal, broker}] 불일치 목록 (ok 면 [])
);
"""


def connect() -> psycopg.Connection:
    # 클라우드 DB(Neon 등)는 유휴 시 절전했다가 첫 접속이 느릴 수 있어 timeout 을 넉넉히 둔다.
    # DATABASE_URL 에 connect_timeout 이 이미 있으면 그 값이 우선한다.
    return psycopg.connect(os.environ["DATABASE_URL"], connect_timeout=int(os.environ.get("DB_CONNECT_TIMEOUT", "20")))


def init_schema() -> None:
    """테이블/인덱스만 만든다 (admin 시드 없음). 수집 CLI 등 API 밖에서도 안전하게 호출한다."""
    with connect() as conn:
        conn.execute(SCHEMA)


def init_db() -> None:
    admin_password = os.environ.get("ADMIN_INITIAL_PASSWORD", "admin1234")
    with connect() as conn:
        conn.execute(SCHEMA)
        # 이미 admin이 있으면 건드리지 않는다 (재시작 시 비밀번호가 덮어써지지 않도록)
        conn.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (%s, %s, 'admin') "
            "ON CONFLICT (username) DO NOTHING",
            ("admin", security.hash_password(admin_password)),
        )
