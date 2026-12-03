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
