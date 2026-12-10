import json
import os
import re
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

import pandas as pd
import psycopg
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Path, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator

import auth
import backtest
import candles
import collector
import db
import kis
import mission02
import mission03
import mission07
import ops
import orders
import universe


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.init_db()
    yield


app = FastAPI(title="KIS Data Mining API", lifespan=lifespan)
app.include_router(auth.router)
app.include_router(ops.router)
# 같은 origin(nginx /api 프록시)으로 서빙하면 CORS 가 필요 없다. 프론트를 따로 배포할 때만 CORS_ORIGINS 에 도메인을 쉼표로 적는다.
_cors = [o.strip() for o in os.environ.get("CORS_ORIGINS", "*").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=_cors, allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(kis.KISError)
def kis_error_handler(request, exc: kis.KISError):
    return JSONResponse(status_code=502, content={"error": "KIS API error", "kis_status": exc.status, "kis_response": exc.body})


@app.exception_handler(kis.KISOrderRejected)
def kis_order_rejected_handler(request, exc: kis.KISOrderRejected):
    return JSONResponse(
        status_code=400,
        content={"error": "KIS order rejected", "msg_cd": exc.msg_cd, "message": exc.msg, "kis_response": exc.body},
    )


@app.get("/health")
def health():
    with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
        version = conn.execute("SHOW server_version").fetchone()
    return {
        "status": "ok",
        "postgres": version[0],
        "kis_account": f"{os.environ.get('KIS_CANO')}-{os.environ.get('KIS_ACNT_PRDT_CD')}",
        "kis_app_key_loaded": bool(os.environ.get("KIS_APP_KEY")),
    }


@app.post("/kis/token")
def kis_token():
    """접근 토큰 발급 여부만 확인한다 (토큰 값 자체는 노출하지 않음)."""
    token = kis.get_token()
    return {"issued": True, "expires_at": token["expires_at"]}


@app.get("/kis/token/status")
def kis_token_status():
    """캐시된 토큰의 존재 여부/만료 시각/남은 시간 (신규 발급 없음)."""
    return kis.token_status()


@app.get("/kis/stock/{symbol}/price")
def kis_stock_price(symbol: str):
    if not re.fullmatch(r"\d{6}", symbol):
        raise HTTPException(status_code=422, detail="symbol must be a 6-digit stock code (e.g. 005930)")
    return kis.get_stock_price(symbol)


@app.get("/kis/stock/price", include_in_schema=False)
def kis_stock_price_legacy(code: str = Query("005930", pattern=r"^\d{6}$")):
    return kis.get_stock_price(code)


def require_mock():
    """실전 서버 차단: KIS_ENV=mock 이 아니면 잔고·주문 API 를 열지 않는다 (KIS_ENV 미설정 = 실전 이므로 거부)."""
    if not kis.is_mock():
        raise HTTPException(status_code=403, detail={
            "error": "Forbidden", "message": "모의투자 서버(KIS_ENV=mock)에서만 허용됩니다. 실전 계좌·키 사용 금지."})


def _configured_account() -> str:
    return f"{os.environ.get('KIS_CANO', '')}-{os.environ.get('KIS_ACNT_PRDT_CD', '')}"


@app.get("/accounts/{account_id}/balance", dependencies=[Depends(require_mock)])
def account_balance(account_id: int, user: dict = Depends(auth.current_user)):
    """본인에게 연결된 계좌의 잔고 (admin 은 전체). 타인 계좌 ID 를 직접 넣으면 403."""
    with db.connect() as conn:
        acct = auth.load_account(conn, user, account_id)
    if acct["account_number"] != _configured_account():
        raise HTTPException(status_code=409, detail={
            "error": "Conflict", "message": "이 서버에 앱키가 설정되지 않은 계좌라 잔고를 조회할 수 없습니다."})
    return {"account": acct, **kis.get_balance()}


@app.get("/kis/balance", dependencies=[Depends(require_mock)])
def kis_balance(user: dict = Depends(auth.require_admin)):
    """서버에 설정된 계좌(KIS_CANO/KIS_ACNT_PRDT_CD)의 잔고 — 관리자 전용. 일반 사용자는 /accounts/{id}/balance."""
    return kis.get_balance()


class OrderRequest(BaseModel):
    symbol: str = Field(pattern=r"^\d{6}$", description="종목코드 6자리")
    side: Literal["buy", "sell"]
    order_type: Literal["limit", "market"]
    quantity: int = Field(gt=0)
    price: int | None = None

    @model_validator(mode="after")
    def check_price(self):
        if self.order_type == "limit" and (self.price is None or self.price <= 0):
            raise ValueError("price must be > 0 for limit orders")
        if self.order_type == "market":
            self.price = None  # 시장가는 단가를 무시한다
        return self


@app.post("/kis/order", dependencies=[Depends(require_mock)])
def kis_order(req: OrderRequest, user: dict = Depends(auth.require_admin)):
    """서버 계좌로 직접 주문 — 관리자 전용 (일반 사용자는 /accounts/{id}/orders: 본인 계좌 검증 + DB 기록). 모의투자 서버(KIS_ENV=mock)에서만 열린다 (require_mock).

    KIS_ORDER_ENABLED=true 일 때만 동작한다 (기본 false, 호출 시점에 읽음).
    """
    require_orders_enabled()
    return kis.place_order(req.symbol, req.side, req.order_type, req.quantity, req.price)


def require_orders_enabled():
    if os.environ.get("KIS_ORDER_ENABLED", "false").strip().lower() not in ("1", "true", "yes", "on"):
        raise HTTPException(status_code=403, detail="주문 기능이 비활성화되어 있습니다 (KIS_ORDER_ENABLED=false)")


def _own_trading_account(conn, user: dict, account_id: int) -> dict:
    """RBAC(본인 계좌만, 타인 403) + 이 서버에 키가 있는 계좌인지(아니면 409)."""
    acct = auth.load_account(conn, user, account_id)
    if acct["account_number"] != _configured_account():
        raise HTTPException(status_code=409, detail={
            "error": "Conflict", "message": "이 서버에 앱키가 설정되지 않은 계좌라 주문할 수 없습니다."})
    return acct


class AccountOrderRequest(OrderRequest):
    tick_policy: Literal["adjust", "raw"] = Field("adjust", description="adjust=호가 단위 보정, raw=그대로 전송(거부 재현용)")
    ref_price: float | None = Field(None, gt=0, description="백테스트 가정 체결가 (슬리피지 비교)")


class ReviseRequest(BaseModel):
    price: int = Field(gt=0)
    tick_policy: Literal["adjust", "raw"] = "adjust"


def _order_in_account(conn, account_id: int, order_id: int) -> None:
    o = orders.get_order(conn, order_id)
    if o is None or o["account_id"] != account_id:  # 다른 계좌 주문 ID 를 섞어 넣어도 404
        raise HTTPException(status_code=404, detail={"error": "Not Found", "message": "주문이 없습니다."})


def _order_call(fn):
    try:
        return fn()
    except ValueError as e:
        raise HTTPException(status_code=409, detail={"error": "Conflict", "message": str(e)})


@app.post("/accounts/{account_id}/orders", status_code=201,
          dependencies=[Depends(require_mock), Depends(require_orders_enabled)])
def account_order(account_id: int, req: AccountOrderRequest, user: dict = Depends(auth.current_user)):
    """본인 모의계좌 신규 주문. 전송 전 DB(paper_orders)에 기록하고 접수/거부 결과로 갱신한다."""
    with db.connect() as conn:
        _own_trading_account(conn, user, account_id)
        return orders.place(conn, account_id=account_id, user_id=user["id"], symbol=req.symbol, side=req.side,
                            order_type=req.order_type, quantity=req.quantity, price=req.price,
                            tick_policy=req.tick_policy, ref_price=req.ref_price)


@app.get("/accounts/{account_id}/orders")
def account_orders(account_id: int, limit: int = Query(100, ge=1, le=500), user: dict = Depends(auth.current_user)):
    with db.connect() as conn:
        auth.load_account(conn, user, account_id)
        return orders.list_orders(conn, account_id, limit)


@app.post("/accounts/{account_id}/orders/{order_id}/revise", status_code=201,
          dependencies=[Depends(require_mock), Depends(require_orders_enabled)])
def account_order_revise(account_id: int, order_id: int, req: ReviseRequest, user: dict = Depends(auth.current_user)):
    with db.connect() as conn:
        _own_trading_account(conn, user, account_id)
        _order_in_account(conn, account_id, order_id)
        return _order_call(lambda: orders.revise(conn, order_id, req.price, user_id=user["id"], tick_policy=req.tick_policy))


@app.post("/accounts/{account_id}/orders/{order_id}/cancel", status_code=201,
          dependencies=[Depends(require_mock), Depends(require_orders_enabled)])
def account_order_cancel(account_id: int, order_id: int, user: dict = Depends(auth.current_user)):
    with db.connect() as conn:
        _own_trading_account(conn, user, account_id)
        _order_in_account(conn, account_id, order_id)
        return _order_call(lambda: orders.cancel(conn, order_id, user_id=user["id"]))


@app.post("/accounts/{account_id}/orders/sync", dependencies=[Depends(require_mock)])
def account_orders_sync(account_id: int, day: str | None = Query(None, pattern=r"^\d{8}$"), user: dict = Depends(auth.current_user)):
    """증권사 일별 주문체결 내역으로 체결수량·평균체결가·상태를 맞춘다."""
    with db.connect() as conn:
        _own_trading_account(conn, user, account_id)
        return orders.sync_fills(conn, account_id, day)


@app.get("/accounts/{account_id}/reconcile", dependencies=[Depends(require_mock)])
def account_reconcile(account_id: int, user: dict = Depends(auth.current_user)):
    """내부 포지션(체결 합계) vs 증권사 잔고 정합."""
    with db.connect() as conn:
        _own_trading_account(conn, user, account_id)
        return orders.reconcile(conn, account_id)


@app.get("/accounts/{account_id}/slippage")
def account_slippage(account_id: int, user: dict = Depends(auth.current_user)):
    """백테스트 가정 체결가 vs 실제 평균체결가 (bps, 불리하면 +)."""
    with db.connect() as conn:
        auth.load_account(conn, user, account_id)
        return orders.slippage(conn, account_id)


SYMBOL = Path(pattern=r"^\d{6}$", description="종목코드 6자리")
def YMD():
    """start/end 가 같은 Query 객체를 공유하면 FastAPI 가 마지막 파라미터명으로 덮어써 start 가 end 값을 읽는다 -> 호출마다 새로 만든다."""
    return Query(None, pattern=r"^\d{8}$", description="YYYYMMDD")


@app.get("/collection-status")
def collection_status(limit: int = Query(20, ge=1, le=200)):
    """장 마감 일일 수집 실행 이력 (최신순): 실행 시각 · 상태 · 갱신 행 수 · 신규 행 수 · 최신 데이터 날짜."""
    return {"runs": collector.recent_runs(limit)}


@app.post("/collection-status/run-now", status_code=202)
def collection_run_now(background: BackgroundTasks, user: dict = Depends(auth.require_admin)):
    """수동 즉시 수집 (관리자). 백그라운드로 실행하고 결과는 GET /collection-status 에서 확인한다.

    같은 날 2번 실행해도 rows_new 는 0 이어야 한다 (ON CONFLICT 멱등 업서트)."""
    with db.connect() as conn:
        busy = conn.execute(
            "SELECT 1 FROM collection_status WHERE status = 'running' AND started_at > now() - interval '60 minutes'"
        ).fetchone()
    if busy:
        raise HTTPException(status_code=409, detail="다른 수집이 이미 실행 중입니다.")
    background.add_task(collector.run_collection, "manual", True)
    return {"accepted": True, "message": "수집을 시작했습니다. GET /collection-status 로 진행 상태를 확인하세요."}


@app.post("/candles/{symbol}/collect")
def collect_candles(symbol: str = SYMBOL, start: str = Query(candles.DEFAULT_START, pattern=r"^\d{8}$"),
                    end: str | None = YMD(), user: dict = Depends(auth.current_user)):
    """KIS 일봉(FHKST03010100, 수정주가)을 받아 daily_candles 에 upsert 한다. 로그인 필요."""
    return candles.collect_daily_candles(symbol, start, end)


@app.get("/backtest/{symbol}/day-night")
def backtest_day_night(symbol: str = SYMBOL, start: str | None = YMD(), end: str | None = YMD()):
    """DB 일봉으로 단순보유 / 낮(장중) / 밤(종배) 누적수익률·승률·MDD 를 계산한다 (KIS 호출 없음)."""
    parse = lambda v: datetime.strptime(v, "%Y%m%d").date() if v else None
    df = candles.load_daily_candles(symbol, parse(start), parse(end))
    if len(df) < 2:
        raise HTTPException(status_code=404, detail="daily_candles 에 데이터가 부족합니다. 먼저 수집하세요.")
    result, rets = backtest.run_backtest(df)
    curve = rets[["cum_hold", "cum_day", "cum_night"]].round(6)
    return {"symbol": symbol, **result,
            "curve": [{"ts": ts.date().isoformat(), **row} for ts, row in curve.to_dict("index").items()]}


_cache: dict = {}


def _cached(name: str, fn):
    """daily_candles 가 바뀌지 않았으면 직전 계산 결과를 재사용한다 (유니버스 백테스트는 수 초 걸림).

    name 에 기간(start/end)이 들어 있으므로 기간별로 따로 캐시된다."""
    with db.connect() as conn:
        version = conn.execute("SELECT count(*), max(ts) FROM daily_candles").fetchone()
    hit = _cache.get(name)
    if hit and hit[0] == version:
        return hit[1]
    value = fn()
    _cache[name] = (version, value)
    return value


def _date_range(start: str | None, end: str | None):
    """YYYYMMDD 쿼리 -> (start, end) date. 시작이 종료보다 늦으면 422."""
    s, e = universe.parse_ymd(start), universe.parse_ymd(end)
    if s and e and s > e:
        raise HTTPException(status_code=422, detail="start 는 end 보다 늦을 수 없습니다")
    return s, e


def _curve(df) -> list[dict]:
    return [{"ts": ts.date().isoformat(), **row} for ts, row in df.round(6).to_dict("index").items()]


@app.get("/backtest/universe")
def backtest_universe(start: str | None = YMD(), end: str | None = YMD()):
    """MISSION 02: KOSPI 100 동일가중 낮/밤/보유 + 수수료 민감도 + 종목별 성과표 (DB 데이터만 사용). start/end 로 기간 지정."""
    s, e = _date_range(start, end)

    def compute():
        res = mission02.build(s, e, demo=False)
        ew = res["ew"][["hold", "day", "night"]]
        curve = (1 + ew).cumprod().add_prefix("cum_")
        table = res["table"].reset_index().astype(object).where(res["table"].reset_index().notna(), None)
        return {**mission02.summary_json(res), "curve": _curve(curve), "table": table.to_dict("records")}

    if not universe.list_symbols():
        raise HTTPException(status_code=404, detail="symbols 가 비어 있습니다. mission02.py 로 먼저 백필하세요.")
    return _cached(f"universe:{start}:{end}", compute)


@app.get("/backtest/top5")
def backtest_top5(start: str | None = YMD(), end: str | None = YMD()):
    """MISSION 03: Top-5 종배 선택 전략 리더보드 · 누적곡선 · 미래참조 점검 · 최신 후보. start/end 로 기간 지정."""
    s, e = _date_range(start, end)

    def compute():
        res = mission03.build(s, e)
        curve = (1 + res["curves"]).cumprod()
        for k, inv in res["invested"].items():  # 비용 차감용 포지션 보유 여부 (0/1)
            curve[f"inv_{k}"] = inv.reindex(curve.index).fillna(False).astype(int)
        return {
            "period": res["period"], "top_k": mission03.pf.TOP_K, "costs": mission03.pf.COSTS,
            "strategies": {k: v[0] for k, v in mission03.pf.STRATEGIES.items()},
            "board": mission03.board_json(res), "lookahead_check": res["lookahead"],
            "lookahead_cuts": res["lookahead_cuts"], "latest_date": res["latest_date"],
            "latest_picks": res["latest_picks"], "curve": _curve(curve),
        }

    if not universe.list_symbols():
        raise HTTPException(status_code=404, detail="symbols 가 비어 있습니다. mission02.py 로 먼저 백필하세요.")
    return _cached(f"top5:{start}:{end}", compute)


@app.get("/backtest/mission07")
def backtest_mission07(start: str | None = YMD(), end: str | None = YMD()):
    """Week 7 MISSION 02/03: 샘플 A~D · 강의가설 · 나만의 전략 1~3 리더보드 + 비용 0 기준 일별 수익률 (프론트가 비용 차감). start/end 로 기간 지정."""
    s, e = _date_range(start, end)
    if not universe.list_symbols():
        raise HTTPException(status_code=404, detail="symbols 가 비어 있습니다. mission02.py 로 먼저 백필하세요.")
    res = _cached(f"m07res:{start}:{end}", lambda: mission07.build(s, e))
    return _cached(f"m07:{start}:{end}", lambda: mission07.api_payload(res))


@app.get("/backtest/mission07/picks")
def backtest_mission07_picks(date: str = Query(pattern=r"^\d{8}$", description="신호일 YYYYMMDD (비거래일이면 직전 거래일)"),
                             start: str | None = YMD(), end: str | None = YMD()):
    """날짜별 종목 선정 내역: 각 전략이 그날 15:20 데이터로 뽑은 종목 · 팩터값 · 다음 거래일 밤 수익률."""
    s, e = _date_range(start, end)
    if not universe.list_symbols():
        raise HTTPException(status_code=404, detail="symbols 가 비어 있습니다. mission02.py 로 먼저 백필하세요.")
    res = _cached(f"m07res:{start}:{end}", lambda: mission07.build(s, e))
    try:
        return mission07.picks_on(res, pd.Timestamp(universe.parse_ymd(date)))
    except ValueError as err:
        raise HTTPException(status_code=422, detail=str(err))


@app.get("/backtest/week08")
def backtest_week08():
    """Week 8: 비ML 최고 vs ML 최고 vs 벤치마크·샘플 A~D (2020-01-02 ~ 2026-10-21 고정, 왕복 0.10%, 분할 없음).

    week08_report.py 가 만든 결과 파일을 그대로 돌려준다 (기간이 고정이라 매 요청 재계산하지 않는다)."""
    path = backtest.RESULTS_DIR / "week08_leaderboard.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="week08_leaderboard.json 이 없습니다. week08.py -> week08_ml.py -> week08_report.py 순서로 실행하세요.")
    return JSONResponse(json.loads(path.read_text(encoding="utf-8")))


@app.get("/backtest/week10")
def backtest_week10():
    """Week 10: 룰베이스 vs 전통 ML(Ridge·HistGB) vs 뉴럴 네트워크(MLP·GRU·Overfit_MLP) — DB(w10_*) 에 저장된 IS/OOS/Walk-Forward 결과.

    week10_nn.py -> week10_nn.py --curves -> week10_db.py 순서로 실행하면 채워진다."""
    import week10_db
    try:
        return JSONResponse(week10_db.payload())
    except psycopg.errors.UndefinedTable:
        raise HTTPException(status_code=404, detail="w10_* 테이블이 없습니다. week10_nn.py -> week10_nn.py --curves -> week10_db.py 순서로 실행하세요.")


@app.get("/backtest/week11")
def backtest_week11():
    """Week 11: 조기 종료 기준 교정(Val 손실 -> Val IC) 전/후 비교 · 5시드 GRU · Ridge+GRU 앙상블 · 비용/체결/Placebo 강건성 — DB(w11_*).

    week11_train.py (ic/loss/base) -> week11_analysis.py 순서로 실행하면 채워진다."""
    import week11_db
    try:
        return JSONResponse(week11_db.payload())
    except psycopg.errors.UndefinedTable:
        raise HTTPException(status_code=404, detail="w11_* 테이블이 없습니다. week11_train.py -> week11_analysis.py 순서로 실행하세요.")
