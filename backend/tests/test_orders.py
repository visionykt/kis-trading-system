"""Week 13 모의주문: 호가 단위 · 정정/취소 요청 형식 · 주문 생명주기 DB 기록 · 체결 동기화 · 정합 · 슬리피지 · 체결통보 파싱.

KIS 와 DB 는 가짜로 대체한다. 실제 모의서버 종단 검증은 backend/verify_orders.py (장중 EC2).
"""
import re
import sys
from datetime import datetime
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

import kis
import orders


# ---------- 호가 단위 ----------

@pytest.mark.parametrize("price,tick", [(1_999, 1), (2_000, 5), (4_995, 5), (5_000, 10), (19_990, 10), (20_000, 50),
                                        (49_950, 50), (50_000, 100), (199_900, 100), (200_000, 500), (499_500, 500),
                                        (500_000, 1_000), (1_234_000, 1_000)])
def test_tick_size(price, tick):
    assert kis.tick_size(price) == tick


@pytest.mark.parametrize("price,side,want", [
    (70_150, "buy", 70_100), (70_150, "sell", 70_200), (70_100, "buy", 70_100),
    (4_997, "buy", 4_995), (4_997, "sell", 5_000),          # 구간 경계를 넘는 올림도 유효한 호가
    (199_950, "sell", 200_000), (1_234, "buy", 1_234),
])
def test_round_to_tick(price, side, want):
    assert kis.round_to_tick(price, side) == want and kis.is_valid_tick(want)


def test_is_valid_tick():
    assert kis.is_valid_tick(70_100) and not kis.is_valid_tick(70_150) and not kis.is_valid_tick(0)


# ---------- KIS 요청 형식 ----------

@pytest.fixture(autouse=True)
def env(monkeypatch):
    for k, v in {"KIS_APP_KEY": "k", "KIS_APP_SECRET": "s", "KIS_CANO": "12345678", "KIS_ACNT_PRDT_CD": "01",
                 "KIS_ENV": "mock"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(kis, "get_token", lambda: {"access_token": "tok"})


def _resp(body, status=200, headers=None):
    r = MagicMock(status_code=status, headers=headers or {})
    r.json.return_value = body
    return r


@pytest.mark.parametrize("kind,code,price", [("revise", "01", "69900"), ("cancel", "02", "0")])
def test_revise_cancel_payload(kind, code, price):
    ok = {"rt_cd": "0", "msg1": "ok", "output": {"ODNO": "0000222", "KRX_FWDG_ORD_ORGNO": "00950"}}
    with patch("kis.requests.post", return_value=_resp(ok)) as p:
        out = kis.revise_cancel_order(kind, "00950", "0000111", price=69_900 if kind == "revise" else None)
    url, kw = p.call_args[0][0], p.call_args[1]
    assert url.endswith("/order-rvsecncl") and "openapivts" in url and kw["headers"]["tr_id"] == "VTTC0803U"
    j = kw["json"]
    assert j["ORGN_ODNO"] == "0000111" and j["KRX_FWDG_ORD_ORGNO"] == "00950" and j["RVSE_CNCL_DVSN_CD"] == code
    assert j["ORD_UNPR"] == price and j["QTY_ALL_ORD_YN"] == "Y" and out["order_no"] == "0000222"


def test_revise_needs_price():
    with pytest.raises(ValueError):
        kis.revise_cancel_order("revise", "1", "2")


def test_inquire_daily_ccld_normalize():
    body = {"rt_cd": "0", "output1": [
        {"ord_dt": "20261210", "odno": "0000123", "orgn_odno": "", "sll_buy_dvsn_cd": "02", "pdno": "005930",
         "ord_qty": "1", "ord_unpr": "0", "tot_ccld_qty": "1", "avg_prvs": "70100.0", "rmn_qty": "0",
         "cncl_yn": "N", "rjct_qty": "0", "ord_tmd": "093001"},
        {"odno": ""},  # 빈 행은 무시
    ]}
    with patch("kis.requests.get", return_value=_resp(body)) as g:
        rows = kis.inquire_daily_ccld("20261210", "20261210")
    assert g.call_args[1]["headers"]["tr_id"] == "VTTC0081R"
    assert rows == [{"order_date": "20261210", "order_no": "0000123", "orig_order_no": None, "side": "buy",
                     "symbol": "005930", "order_qty": 1, "order_price": 0, "filled_qty": 1, "avg_fill_price": 70100.0,
                     "remaining_qty": 0, "cancelled": False, "rejected_qty": 0, "order_time": "093001"}]


# ---------- 주문 생명주기 (가짜 DB) ----------

class FakeDB:
    """paper_orders / reconciliations 만 흉내 내는 최소 가짜 연결."""

    def __init__(self):
        self.rows: dict[int, dict] = {}
        self.recons: list[tuple] = []
        self.commits = 0
        self._res = []

    def commit(self):
        self.commits += 1

    def execute(self, sql, params=()):
        s = " ".join(sql.split())
        self._res = []
        if s.startswith("INSERT INTO paper_orders"):
            keys = [k.strip() for k in re.search(r"\(([^)]*)\) VALUES", s).group(1).split(",")]
            oid = len(self.rows) + 1
            row = {n: None for n in orders.NAMES} | {"status": "pending", "filled_qty": 0,
                                                     "created_at": datetime(2026, 12, 10, 9, 30)}
            row.update(dict(zip(keys, params)), id=oid)
            self.rows[oid] = row
            self._res = [(oid,)]
        elif s.startswith("UPDATE paper_orders SET"):
            keys = re.findall(r"(\w+) = %s", s.split(" WHERE ")[0])
            self.rows[params[-1]].update(dict(zip(keys, params[:-1])))
        elif s.startswith(f"SELECT {orders.COLS} FROM paper_orders WHERE id"):
            r = self.rows.get(params[0])
            self._res = [tuple(r[n] for n in orders.NAMES)] if r else []
        elif s.startswith("SELECT id, order_no, action, quantity, status FROM paper_orders"):
            self._res = [(r["id"], r["order_no"], r["action"], r["quantity"], r["status"])
                         for r in self.rows.values() if r["order_no"]]
        elif s.startswith("SELECT symbol, SUM("):
            pos = {}
            for r in self.rows.values():
                if r["action"] != "cancel":
                    pos[r["symbol"]] = pos.get(r["symbol"], 0) + (r["filled_qty"] if r["side"] == "buy" else -r["filled_qty"])
            self._res = list(pos.items())
        elif s.startswith("INSERT INTO reconciliations"):
            self.recons.append(params)
        elif s.startswith("SELECT id, created_at, symbol, side, filled_qty, ref_price, avg_fill_price"):
            self._res = [(r["id"], r["created_at"], r["symbol"], r["side"], r["filled_qty"], r["ref_price"],
                          r["avg_fill_price"], r["source"]) for r in self.rows.values()
                         if r["ref_price"] is not None and r["avg_fill_price"] is not None and r["filled_qty"] > 0]
        else:
            raise AssertionError(f"unexpected SQL: {s}")
        return self

    def fetchone(self):
        return self._res[0] if self._res else None

    def fetchall(self):
        return self._res


def accepted(no):
    return {"order_no": no, "krx_org_no": "00950", "order_time": "093000", "message": "주문 전송 완료"}


def place(conn, **kw):
    args = dict(account_id=3, user_id=8, symbol="005930", side="buy", order_type="limit", quantity=1, price=70_150)
    return orders.place(conn, **(args | kw))


def test_tick_error_recorded_then_adjusted_order_accepted():
    conn = FakeDB()
    rej = kis.KISOrderRejected({"rt_cd": "1", "msg_cd": "APBK0506", "msg1": "호가단위 오류"})
    with patch("kis.place_order", side_effect=rej) as po:
        with pytest.raises(kis.KISOrderRejected):
            place(conn, tick_policy="raw")
    assert po.call_args[0][4] == 70_150  # raw: 그대로 전송
    r1 = conn.rows[1]
    assert (r1["status"], r1["price"], r1["kis_msg_cd"]) == ("rejected", 70_150, "APBK0506")

    with patch("kis.place_order", return_value=accepted("0000111")) as po:
        o = place(conn)  # 기본 adjust
    assert po.call_args[0][4] == 70_100
    assert o["status"] == "accepted" and o["requested_price"] == 70_150 and o["price"] == 70_100 and o["order_no"] == "0000111"


def test_pending_row_committed_before_send_and_timeout_is_unknown():
    conn = FakeDB()

    def boom(*a):
        assert conn.rows[1]["status"] == "pending" and conn.commits == 1  # 전송 전에 이미 기록·커밋
        raise kis.KISError(504, {"msg1": "no valid response from KIS; order status unknown"})

    with patch("kis.place_order", side_effect=boom):
        with pytest.raises(kis.KISError):
            place(conn)
    assert conn.rows[1]["status"] == "unknown" and "unknown" in conn.rows[1]["kis_msg"]


def test_revise_then_cancel_lifecycle():
    conn = FakeDB()
    with patch("kis.place_order", return_value=accepted("0000111")):
        o1 = place(conn, price=60_000)
    with patch("kis.revise_cancel_order", return_value=accepted("0000222")) as rc:
        o2 = orders.revise(conn, o1["id"], 59_950, user_id=8)
    assert rc.call_args[0][:3] == ("revise", "00950", "0000111") and rc.call_args[1]["price"] == 59_900  # 매수 내림
    assert conn.rows[1]["status"] == "replaced" and o2["action"] == "revise" and o2["parent_id"] == 1
    with patch("kis.revise_cancel_order", return_value=accepted("0000333")) as rc:
        oc = orders.cancel(conn, o2["id"], user_id=8)
    assert rc.call_args[0][:3] == ("cancel", "00950", "0000222")
    assert conn.rows[2]["status"] == "cancelled" and oc["action"] == "cancel" and oc["status"] == "accepted"
    with pytest.raises(ValueError):  # 이미 취소된 주문은 다시 정정/취소 불가
        orders.cancel(conn, o2["id"], user_id=8)
    with pytest.raises(ValueError):  # 거부된 주문도 불가
        conn.rows[1]["status"] = "rejected"
        orders.revise(conn, 1, 59_000, user_id=8)


def test_sync_reconcile_slippage():
    conn = FakeDB()
    with patch("kis.place_order", side_effect=[accepted("0000501"), accepted("0000502"), accepted("0000503")]):
        b = place(conn, order_type="market", price=None, ref_price=70_000)
        s = place(conn, order_type="market", side="sell", price=None, ref_price=70_500)
        ghost = place(conn, symbol="000660", order_type="market", price=None)
    broker = [  # 증권사 쪽 주문번호는 앞자리 0 이 다를 수 있다
        {"order_no": "501", "filled_qty": 1, "avg_fill_price": 70_100.0},
        {"order_no": "0000502", "filled_qty": 1, "avg_fill_price": 70_400.0},
    ]
    with patch("kis.inquire_daily_ccld", return_value=broker):
        res = orders.sync_fills(conn, 3, "20261210")
    assert res["updated"] == 2 and res["missing_at_broker"] == ["0000503"]  # DB엔 접수인데 증권사엔 없음 → 조용한 실패 후보
    assert conn.rows[b["id"]]["status"] == "filled" and conn.rows[ghost["id"]]["status"] == "accepted"

    assert orders.reconcile(conn, 3, broker_holdings=[])["ok"]  # 1주 사고 1주 팔았으니 0 = 0
    bad = orders.reconcile(conn, 3, broker_holdings=[{"code": "005930", "quantity": 2}])
    assert not bad["ok"] and bad["diffs"] == [{"symbol": "005930", "internal": 0, "broker": 2}]
    assert [r[1] for r in conn.recons] == [True, False]

    sl = {r["side"]: r for r in orders.slippage(conn, 3)}
    assert sl["buy"]["slippage_bps"] == pytest.approx(14.3, abs=0.1) and sl["buy"]["cost_won"] == 100  # 비싸게 삼 = +
    assert sl["sell"]["slippage_bps"] == pytest.approx(14.2, abs=0.1) and sl["sell"]["cost_won"] == 100  # 싸게 팜 = +


# ---------- 체결통보 파싱 ----------

def test_fill_notice_decrypt_and_parse():
    pytest.importorskip("cryptography")
    import base64
    from cryptography.hazmat.primitives import padding
    from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

    import fill_listener

    key, iv = "k" * 32, "i" * 16
    fields = ["custid", "5012345601", "0000502", "0000000000", "02", "0", "00", "0", "005930", "1", "70100",
              "093001", "0", "2", "2", "00950", "1", "홍길동"]
    plain = "^".join(fields).encode()
    p = padding.PKCS7(128).padder()
    e = Cipher(algorithms.AES(key.encode()), modes.CBC(iv.encode())).encryptor()
    b64 = base64.b64encode(e.update(p.update(plain) + p.finalize()) + e.finalize()).decode()

    n = fill_listener.parse_notice(fill_listener.decrypt(key, iv, b64))
    assert (n["order_no"], n["orig_order_no"], n["side"], n["symbol"], n["is_fill"], n["rejected"], n["qty"], n["price"]) == \
        ("0000502", None, "buy", "005930", True, False, 1, 70100.0)
    assert "custid" not in n["raw"] and "5012345601" not in n["raw"] and "홍길동" not in n["raw"]  # 개인정보 미저장
