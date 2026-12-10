"""한국투자증권(KIS) Open API 클라이언트 (실전투자)."""
import json
import os
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests

BASE_URL_REAL = "https://openapi.koreainvestment.com:9443"
BASE_URL_MOCK = "https://openapivts.koreainvestment.com:29443"


def is_mock() -> bool:
    """KIS_ENV=mock 이면 모의투자 서버/tr_id 를 사용한다 (기본: 실전). 모의투자는 별도 앱키가 필요하다."""
    return os.environ.get("KIS_ENV", "real").lower() in ("mock", "paper", "vts")


def base_url() -> str:
    return BASE_URL_MOCK if is_mock() else BASE_URL_REAL


def balance_tr_id() -> str:
    return "VTTC8434R" if is_mock() else "TTTC8434R"


# 토큰 발급은 1분당 1회로 제한되고 유효기간이 24시간이라 파일로 캐시한다.
# (uvicorn --reload 재시작에도 유지되도록 컨테이너 /tmp 사용, 호스트 폴더에는 남기지 않음)
# 서버에서는 API 와 수집 CLI 가 별도 프로세스라 KIS_TOKEN_CACHE 로 같은 파일을 가리켜 토큰을 공유한다.
TOKEN_CACHE = Path(os.environ.get("KIS_TOKEN_CACHE", "/tmp/kis_token.json"))

# 만료 REFRESH_MARGIN 전까지는 캐시 토큰을 그대로 사용하고, 그 이후에만 재발급한다.
REFRESH_MARGIN = timedelta(minutes=5)

_lock = threading.Lock()
_memory: dict | None = None  # 프로세스 내 1차 캐시 (파일 읽기 생략)


class KISError(Exception):
    def __init__(self, status: int, body):
        super().__init__(f"KIS API error {status}: {body}")
        self.status = status
        self.body = body


class KISOrderRejected(KISError):
    """KIS 가 요청은 받았지만 비즈니스 사유(잔고부족/장마감/주문불가 등)로 거부한 경우."""

    def __init__(self, body):
        super().__init__(200, body)
        self.msg_cd = body.get("msg_cd")
        self.msg = body.get("msg1")


def _app_key() -> str:
    return os.environ["KIS_APP_KEY"]


def _app_secret() -> str:
    return os.environ["KIS_APP_SECRET"]


def _is_valid(data: dict | None) -> bool:
    """만료 5분 전 이전이면 재사용 가능."""
    if not data:
        return False
    try:
        return datetime.fromisoformat(data["expires_at"]) - REFRESH_MARGIN > datetime.now()
    except (KeyError, ValueError, TypeError):
        return False


def _read_cache() -> dict | None:
    """메모리 -> 파일 순으로 캐시를 읽는다 (만료 여부와 무관, 손상 시 None)."""
    global _memory
    if _memory:
        return _memory
    try:
        data = json.loads(TOKEN_CACHE.read_text())
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict) or "access_token" not in data or "expires_at" not in data:
        return None
    _memory = data
    return data


def _load_cached_token() -> dict | None:
    data = _read_cache()
    return data if _is_valid(data) else None


def _save_cache(data: dict) -> None:
    global _memory
    tmp = TOKEN_CACHE.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.chmod(0o600)
    tmp.replace(TOKEN_CACHE)  # 원자적 교체
    _memory = data


def clear_cache() -> None:
    global _memory
    with _lock:
        _memory = None
        TOKEN_CACHE.unlink(missing_ok=True)


def issue_token() -> dict:
    """POST /oauth2/tokenP 로 접근 토큰을 새로 발급받아 캐시한다."""
    resp = requests.post(
        f"{base_url()}/oauth2/tokenP",
        json={"grant_type": "client_credentials", "appkey": _app_key(), "appsecret": _app_secret()},
        timeout=10,
    )
    body = resp.json()
    if resp.status_code != 200 or "access_token" not in body:
        raise KISError(resp.status_code, body)
    data = {
        "access_token": body["access_token"],
        "expires_at": (datetime.now() + timedelta(seconds=int(body["expires_in"]))).isoformat(),
    }
    _save_cache(data)
    return data


def get_token() -> dict:
    with _lock:
        return _load_cached_token() or issue_token()


def token_status() -> dict:
    """캐시 상태만 조회한다. 발급 요청은 보내지 않고 토큰 값도 노출하지 않는다."""
    with _lock:
        data = _read_cache()
    if not data:
        return {"cached": False, "valid": False, "expires_at": None, "remaining_seconds": None, "remaining": None}
    expires_at = datetime.fromisoformat(data["expires_at"])
    remaining = max(0, int((expires_at - datetime.now()).total_seconds()))
    return {
        "cached": True,
        "valid": _is_valid(data),  # False 면 다음 호출 때 재발급됨
        "expires_at": data["expires_at"],
        "refresh_at": (expires_at - REFRESH_MARGIN).isoformat(),
        "remaining_seconds": remaining,
        "remaining": str(timedelta(seconds=remaining)),
    }


def _headers(tr_id: str) -> dict:
    return {
        "content-type": "application/json; charset=utf-8",
        "authorization": f"Bearer {get_token()['access_token']}",
        "appkey": _app_key(),
        "appsecret": _app_secret(),
        "tr_id": tr_id,
        "custtype": "P",
    }


RATE_LIMIT_MSG_CDS = ("EGW00201", "EGW00215")  # 초당 거래건수 초과 (앱키 한도 / 원장 한도)
RATE_LIMIT_RETRIES = 5


def _get(path: str, tr_id: str, params: dict) -> dict:
    """조회(멱등) 요청. 초당 호출 제한에 걸리면 지수 백오프로 재시도한다."""
    for attempt in range(RATE_LIMIT_RETRIES + 1):
        resp = requests.get(f"{base_url()}{path}", headers=_headers(tr_id), params=params, timeout=10)
        body = resp.json()
        if resp.status_code == 200 and body.get("rt_cd") == "0":
            return body
        if body.get("msg_cd") not in RATE_LIMIT_MSG_CDS or attempt == RATE_LIMIT_RETRIES:
            raise KISError(resp.status_code, body)
        time.sleep(0.5 * 2**attempt)


def _post(path: str, tr_id: str, payload: dict) -> dict:
    """주문 같은 비멱등 요청용. 절대 자동 재시도하지 않는다."""
    try:
        resp = requests.post(f"{base_url()}{path}", headers=_headers(tr_id), json=payload, timeout=10)
        body = resp.json()
    except (requests.RequestException, ValueError) as e:
        # 요청이 도달했는지 알 수 없으므로 재전송 대신 주문내역 확인을 안내한다.
        raise KISError(504, {"msg1": f"no valid response from KIS ({e!r}); order status unknown, check order history"})
    if resp.status_code != 200:
        raise KISError(resp.status_code, body)
    if body.get("rt_cd") != "0":
        raise KISOrderRejected(body)
    return body


def inquire_price(code: str) -> dict:
    """국내주식 현재가 시세 (tr_id FHKST01010100) 원본 output."""
    body = _get(
        "/uapi/domestic-stock/v1/quotations/inquire-price",
        "FHKST01010100",
        {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code},
    )
    return body["output"]


def get_stock_price(code: str) -> dict:
    """현재가 시세를 핵심 항목만 정규화해서 반환한다."""
    out = inquire_price(code)
    try:
        return {
            "code": code,
            "price": int(out["stck_prpr"]),
            "change": int(out["prdy_vrss"]),
            "change_rate": float(out["prdy_ctrt"]),
            "volume": int(out["acml_vol"]),
            "open": int(out["stck_oprc"]),
            "high": int(out["stck_hgpr"]),
            "low": int(out["stck_lwpr"]),
        }
    except (KeyError, ValueError, TypeError) as e:
        raise KISError(200, {"msg1": f"unexpected price response: {e!r}", "output": out})


def inquire_balance() -> dict:
    """국내주식 잔고 조회 원본 (실전 TTTC8434R / 모의 VTTC8434R)."""
    body = _get(
        "/uapi/domestic-stock/v1/trading/inquire-balance",
        balance_tr_id(),
        {
            "CANO": os.environ["KIS_CANO"],
            "ACNT_PRDT_CD": os.environ["KIS_ACNT_PRDT_CD"],
            "AFHR_FLPR_YN": "N",
            "OFL_YN": "",
            "INQR_DVSN": "02",
            "UNPR_DVSN": "01",
            "FUND_STTL_ICLD_YN": "N",
            "FNCG_AMT_AUTO_RDPT_YN": "N",
            "PRCS_DVSN": "00",
            "CTX_AREA_FK100": "",
            "CTX_AREA_NK100": "",
        },
    )
    return {"holdings": body["output1"], "summary": body["output2"]}


def _num(v, cast=int):
    """KIS 는 모든 값을 문자열로 준다. 빈 값은 0 으로 취급."""
    return cast(v) if v not in (None, "") else cast(0)


def get_balance() -> dict:
    """잔고 조회 결과를 summary / holdings 로 정규화한다."""
    raw = inquire_balance()
    try:
        s = (raw["summary"] or [{}])[0]
        purchase = _num(s.get("pchs_amt_smtl_amt"))
        profit = _num(s.get("evlu_pfls_smtl_amt"))
        summary = {
            "total_evaluation": _num(s.get("tot_evlu_amt")),  # 총평가금액
            "cash": _num(s.get("dnca_tot_amt")),  # 예수금
            "orderable_cash": _num(s.get("prvs_rcdl_excc_amt")),  # 가수도정산금액(D+2 예수금)
            "stock_evaluation": _num(s.get("scts_evlu_amt")),  # 유가평가금액
            "purchase_amount": purchase,  # 매입금액 합계
            "profit_loss": profit,  # 총손익금액
            "profit_rate": round(profit / purchase * 100, 2) if purchase else 0.0,  # 총수익률(%)
        }
        holdings = [
            {
                "code": h["pdno"],
                "name": h["prdt_name"],
                "quantity": _num(h["hldg_qty"]),
                "avg_price": _num(h["pchs_avg_pric"], float),
                "price": _num(h["prpr"]),
                "profit_loss": _num(h["evlu_pfls_amt"]),
                "profit_rate": _num(h["evlu_pfls_rt"], float),
            }
            for h in raw["holdings"]
            if _num(h.get("hldg_qty")) > 0
        ]
    except (KeyError, ValueError, TypeError, AttributeError) as e:
        raise KISError(200, {"msg1": f"unexpected balance response: {e!r}"})
    return {"summary": summary, "holdings": holdings}


# 매수/매도 tr_id: (실전, 모의투자)
ORDER_TR_IDS = {"buy": ("TTTC0802U", "VTTC0802U"), "sell": ("TTTC0801U", "VTTC0801U")}
ORDER_DVSN = {"limit": "00", "market": "01"}


def order_tr_id(side: str) -> str:
    return ORDER_TR_IDS[side][1 if is_mock() else 0]


def place_order(symbol: str, side: str, order_type: str, quantity: int, price: int | None = None) -> dict:
    """국내주식 현금 주문 (side: buy|sell, order_type: limit|market). 시장가는 단가 0."""
    if side not in ORDER_TR_IDS or order_type not in ORDER_DVSN:
        raise ValueError(f"invalid side/order_type: {side}/{order_type}")
    if quantity <= 0 or (order_type == "limit" and (price is None or price <= 0)):
        raise ValueError("quantity must be > 0 and limit orders need price > 0")
    body = _post(
        "/uapi/domestic-stock/v1/trading/order-cash",
        order_tr_id(side),
        {
            "CANO": os.environ["KIS_CANO"],
            "ACNT_PRDT_CD": os.environ["KIS_ACNT_PRDT_CD"],
            "PDNO": symbol,
            "ORD_DVSN": ORDER_DVSN[order_type],
            "ORD_QTY": str(quantity),
            "ORD_UNPR": str(price) if order_type == "limit" else "0",
        },
    )
    out = body.get("output") or {}
    if not out.get("ODNO"):
        raise KISError(200, {"msg1": "order response missing ODNO", **body})
    return {
        "order_no": out["ODNO"],
        "krx_org_no": out.get("KRX_FWDG_ORD_ORGNO"),
        "order_time": out.get("ORD_TMD"),
        "message": body.get("msg1"),
        "symbol": symbol,
        "side": side,
        "order_type": order_type,
        "quantity": quantity,
        "price": price if order_type == "limit" else None,
    }


# ---- Week 13: 호가 단위 · 정정/취소 · 주문체결 조회 · 실시간 체결통보 승인키 ----

# KRX 유가증권·코스닥 공통 호가가격단위 (2023-01-25 개편): (가격 상한 미만, 호가 단위)
TICK_TABLE = ((2_000, 1), (5_000, 5), (20_000, 10), (50_000, 50), (200_000, 100), (500_000, 500))


def tick_size(price: int) -> int:
    for upper, tick in TICK_TABLE:
        if price < upper:
            return tick
    return 1_000


def is_valid_tick(price: int) -> bool:
    return price > 0 and price % tick_size(price) == 0


def round_to_tick(price: int, side: str) -> int:
    """호가 단위에 맞춘다. 매수는 내림, 매도는 올림 (원래 의도보다 불리한 가격으로 체결되지 않게)."""
    t = tick_size(price)
    if price % t == 0:
        return price
    down = price - price % t
    # 구간 경계(2천·5천·2만·5만·20만·50만)는 모두 다음 구간 호가의 배수라 down + t 는 항상 유효하다.
    return down if side == "buy" else down + t


# 정정·취소 tr_id: (실전, 모의투자) / 일별 주문체결 조회 tr_id
REVISE_CANCEL_TR_IDS = ("TTTC0803U", "VTTC0803U")
# 구형 TTTC8001R/VTTC8001R 은 모의서버에서 오류 없이(rt_cd=0) 항상 0건을 돌려준다(2026-12-10 실측) → 신형만 쓴다.
DAILY_CCLD_TR_IDS = ("TTTC0081R", "VTTC0081R")
RVSE_CNCL_DVSN = {"revise": "01", "cancel": "02"}


def revise_cancel_order(kind: str, krx_org_no: str, order_no: str, quantity: int = 0, price: int | None = None,
                        all_qty: bool = True, order_type: str = "limit") -> dict:
    """원주문(order_no)을 정정(revise: 가격 변경) 또는 취소(cancel)한다. 성공 시 새 주문번호를 돌려준다."""
    if kind not in RVSE_CNCL_DVSN:
        raise ValueError(f"invalid kind: {kind}")
    if kind == "revise" and order_type == "limit" and (price is None or price <= 0):
        raise ValueError("revise needs price > 0")
    body = _post(
        "/uapi/domestic-stock/v1/trading/order-rvsecncl",
        REVISE_CANCEL_TR_IDS[1 if is_mock() else 0],
        {
            "CANO": os.environ["KIS_CANO"],
            "ACNT_PRDT_CD": os.environ["KIS_ACNT_PRDT_CD"],
            "KRX_FWDG_ORD_ORGNO": krx_org_no,
            "ORGN_ODNO": order_no,
            "ORD_DVSN": ORDER_DVSN[order_type],
            "RVSE_CNCL_DVSN_CD": RVSE_CNCL_DVSN[kind],
            "ORD_QTY": "0" if all_qty else str(quantity),
            "ORD_UNPR": str(price) if (kind == "revise" and order_type == "limit") else "0",
            "QTY_ALL_ORD_YN": "Y" if all_qty else "N",
        },
    )
    out = body.get("output") or {}
    if not out.get("ODNO"):
        raise KISError(200, {"msg1": "revise/cancel response missing ODNO", **body})
    return {"order_no": out["ODNO"], "krx_org_no": out.get("KRX_FWDG_ORD_ORGNO"),
            "order_time": out.get("ORD_TMD"), "message": body.get("msg1")}


def inquire_daily_ccld(start: str, end: str) -> list[dict]:
    """주식일별주문체결조회 — start~end(YYYYMMDD) 주문별 체결수량·평균체결가·잔량·취소여부를 정규화해 돌려준다."""
    rows, fk, nk = [], "", ""
    tr_id = DAILY_CCLD_TR_IDS[1 if is_mock() else 0]
    for _ in range(20):  # 연속조회 상한
        params = {
            "CANO": os.environ["KIS_CANO"], "ACNT_PRDT_CD": os.environ["KIS_ACNT_PRDT_CD"],
            "INQR_STRT_DT": start, "INQR_END_DT": end, "SLL_BUY_DVSN_CD": "00", "INQR_DVSN": "00",
            "PDNO": "", "CCLD_DVSN": "00", "ORD_GNO_BRNO": "", "ODNO": "", "INQR_DVSN_3": "00",
            "INQR_DVSN_1": "", "EXCG_ID_DVSN_CD": "KRX", "CTX_AREA_FK100": fk, "CTX_AREA_NK100": nk,
        }
        headers = _headers(tr_id) | ({"tr_cont": "N"} if nk else {})  # 2페이지부터는 연속조회 표시가 필요하다
        for attempt in range(RATE_LIMIT_RETRIES + 1):
            resp = requests.get(f"{base_url()}/uapi/domestic-stock/v1/trading/inquire-daily-ccld",
                                headers=headers, params=params, timeout=10)
            body = resp.json()
            if resp.status_code == 200 and body.get("rt_cd") == "0":
                break
            if body.get("msg_cd") not in RATE_LIMIT_MSG_CDS or attempt == RATE_LIMIT_RETRIES:
                raise KISError(resp.status_code, body)
            time.sleep(0.5 * 2**attempt)
        for r in body.get("output1") or []:
            if not r.get("odno"):
                continue
            rows.append({
                "order_date": r.get("ord_dt"), "order_no": r["odno"], "orig_order_no": r.get("orgn_odno") or None,
                "side": "sell" if r.get("sll_buy_dvsn_cd") == "01" else "buy", "symbol": r.get("pdno"),
                "order_qty": _num(r.get("ord_qty")), "order_price": _num(r.get("ord_unpr")),
                "filled_qty": _num(r.get("tot_ccld_qty")), "avg_fill_price": _num(r.get("avg_prvs"), float),
                "remaining_qty": _num(r.get("rmn_qty")), "cancelled": r.get("cncl_yn") == "Y",
                "rejected_qty": _num(r.get("rjct_qty")), "order_time": r.get("ord_tmd"),
            })
        if resp.headers.get("tr_cont") not in ("F", "M"):
            break
        fk, nk = body.get("ctx_area_fk100", ""), body.get("ctx_area_nk100", "")
        time.sleep(0.6 if is_mock() else 0.06)
    return rows


WS_URL_REAL = "ws://ops.koreainvestment.com:21000"
WS_URL_MOCK = "ws://ops.koreainvestment.com:31000"
FILL_NOTICE_TR_IDS = ("H0STCNI0", "H0STCNI9")  # 국내주식 실시간 체결통보 (실전, 모의)


def ws_url() -> str:
    return WS_URL_MOCK if is_mock() else WS_URL_REAL


def fill_notice_tr_id() -> str:
    return FILL_NOTICE_TR_IDS[1 if is_mock() else 0]


def get_approval_key() -> str:
    """실시간(WebSocket) 접속키 발급 (POST /oauth2/Approval). 접근 토큰과 별개다."""
    resp = requests.post(f"{base_url()}/oauth2/Approval",
                         json={"grant_type": "client_credentials", "appkey": _app_key(), "secretkey": _app_secret()},
                         timeout=10)
    body = resp.json()
    if resp.status_code != 200 or not body.get("approval_key"):
        raise KISError(resp.status_code, body)
    return body["approval_key"]


DAILY_CHART_MAX_ROWS = 100  # FHKST03010100 은 호출 1회당 최대 100건


def inquire_daily_chart(code: str, start: str, end: str, period: str = "D", adjusted: bool = True) -> list[dict]:
    """국내주식 기간별 시세 (tr_id FHKST03010100) 원본 output2 (최신 -> 과거 순).

    FID_ORG_ADJ_PRC="0" 으로 수정주가를 받는다. 원주가("1")를 쓰면 액면분할일에 가짜 폭락이 생긴다.
    adjusted=False 는 그 왜곡을 확인하는 검증용으로만 쓴다.
    """
    body = _get(
        "/uapi/domestic-stock/v1/quotations/inquire-daily-itemchartprice",
        "FHKST03010100",
        {
            "FID_COND_MRKT_DIV_CODE": "J",
            "FID_INPUT_ISCD": code,
            "FID_INPUT_DATE_1": start,
            "FID_INPUT_DATE_2": end,
            "FID_PERIOD_DIV_CODE": period,
            "FID_ORG_ADJ_PRC": "0" if adjusted else "1",
        },
    )
    # 데이터가 없는 구간이면 빈 dict 가 섞여 온다
    return [r for r in body.get("output2") or [] if r.get("stck_bsop_date")]


def get_daily_candles(code: str, start: str, end: str, pause: float | None = None) -> list[dict]:
    """start~end(YYYYMMDD) 일봉을 100건 단위로 끝 날짜를 당겨가며 모두 받아 날짜 오름차순으로 반환한다."""
    if pause is None:
        pause = 0.6 if is_mock() else 0.06  # 초당 호출 제한(실전 20건/모의 2건) 회피
    rows: dict[str, dict] = {}
    cursor = end
    while cursor >= start:
        page = inquire_daily_chart(code, start, cursor)
        if not page:
            break
        for r in page:
            try:
                rows[r["stck_bsop_date"]] = {
                    "symbol": code,
                    "ts": datetime.strptime(r["stck_bsop_date"], "%Y%m%d").date(),
                    "open": float(r["stck_oprc"]),
                    "high": float(r["stck_hgpr"]),
                    "low": float(r["stck_lwpr"]),
                    "close": float(r["stck_clpr"]),
                    "volume": _num(r["acml_vol"]),
                }
            except (KeyError, ValueError, TypeError) as e:
                raise KISError(200, {"msg1": f"unexpected daily chart row: {e!r}", "row": r})
        oldest = min(r["stck_bsop_date"] for r in page)
        if len(page) < DAILY_CHART_MAX_ROWS:
            break
        cursor = (datetime.strptime(oldest, "%Y%m%d") - timedelta(days=1)).strftime("%Y%m%d")
        time.sleep(pause)
    return [rows[k] for k in sorted(rows)]
