"""Week 13 자동 운전 · 조용한 실패 탐지 · Telegram 알람 (가짜 DB/전송)."""
import sys
from datetime import date, datetime
from pathlib import Path
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest

import alerts
import signal_ridge
import trader

KST = ZoneInfo("Asia/Seoul")
TODAY = date(2026, 12, 10)


# ---------- 상태 판정: 주문 0건은 절대 success 가 아니다 ----------

@pytest.mark.parametrize("planned,acc,filled,want", [
    (5, 5, 5, "success"), (5, 0, 0, "failed"), (0, 0, 0, "failed"), (5, 3, 3, "partial"), (5, 5, 4, "partial"),
])
def test_judge(planned, acc, filled, want):
    assert trader.judge(planned, acc, filled) == want


def test_size_equal_weight_with_budget_cap():
    picks = [{"symbol": "A", "close": 100_000.0}, {"symbol": "B", "close": 716_000.0}, {"symbol": "C", "close": 3_000_000.0}]
    legs = trader.size(picks, cash=10_000_000, budget=3_000_000)  # 종목당 100만원
    assert [l["qty"] for l in legs] == [10, 1, 0]  # 비싼 종목은 0주 → 주문 계획에서 빠진다


# ---------- Ridge 정규방정식 = sklearn Ridge ----------

def test_ridge_matches_reference():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 17))
    y = X @ rng.normal(size=17) * 0.01 + rng.normal(size=500) * 0.02 + 0.003
    b, c = signal_ridge.ridge_fit(X, y, alpha=100.0)
    try:
        from sklearn.linear_model import Ridge
        m = Ridge(alpha=100.0).fit(X, y)
        assert np.allclose(b, m.coef_, atol=1e-10) and np.isclose(c, m.intercept_)
    except ImportError:  # 서버엔 sklearn 이 없다 → 정규방정식 직접 확인
        Xc = X - X.mean(0)
        assert np.allclose((Xc.T @ Xc + 100 * np.eye(17)) @ b, Xc.T @ (y - y.mean()))
    b0, _ = signal_ridge.ridge_fit(X, y, alpha=0.0)  # alpha=0 → 최소제곱
    assert np.allclose(b0, np.linalg.lstsq(np.c_[X, np.ones(500)], y, rcond=None)[0][:17])


# ---------- 조용한 실패 탐지 ----------

class FakeConn:
    def __init__(self, runs=(), bad_orders=(), col=None, latest=TODAY, rec=None):
        self.rec = rec
        self.runs, self.bad, self.col, self.latest = list(runs), list(bad_orders), col, latest
        self.alerts: dict[str, dict] = {}
        self._r = []

    def execute(self, sql, params=()):
        s = " ".join(sql.split())
        if s.startswith("SELECT id, kind, trigger, status, picks"):
            self._r = self.runs
        elif s.startswith("SELECT id, symbol, side, status, kis_msg_cd"):
            self._r = self.bad
        elif s.startswith("SELECT status, note FROM collection_status"):
            self._r = [self.col] if self.col else []
        elif s.startswith("SELECT id, ok, diffs FROM reconciliations"):
            self._r = [self.rec] if self.rec else []
        elif s.startswith("SELECT max(ts)"):
            self._r = [(self.latest,)]
        elif s.startswith("INSERT INTO alerts"):
            kind, key, msg = params
            if key in self.alerts:  # ON CONFLICT ... WHERE sent = false
                self._r = [] if self.alerts[key]["sent"] else [(self.alerts[key]["id"],)]
            else:
                self.alerts[key] = {"id": len(self.alerts) + 1, "kind": kind, "sent": False, "error": None}
                self._r = [(self.alerts[key]["id"],)]
        elif s.startswith("UPDATE alerts SET sent"):
            next(a for a in self.alerts.values() if a["id"] == params[0])["sent"] = True
        elif s.startswith("UPDATE alerts SET error"):
            next(a for a in self.alerts.values() if a["id"] == params[1])["error"] = params[0]
        else:
            raise AssertionError(s)
        return self

    def fetchone(self):
        return self._r[0] if self._r else None

    def fetchall(self):
        return self._r

    def commit(self):
        pass


def at(h, m=0):
    return datetime(2026, 12, 10, h, m, tzinfo=KST)  # 목요일


def run(rid=1, kind="entry", trig="scheduled", status="success", picks=5, planned=5, acc=5, filled=5, note=None):
    return (rid, kind, trig, status, [{"symbol": "x"}] * picks, planned, acc, filled, note)


def kinds(conn, now):
    return sorted(k for k, _, _ in alerts.find_problems(conn, now))


def test_healthy_day_no_alerts():
    conn = FakeConn(runs=[run()], col=("success", None))
    assert kinds(conn, at(17)) == []


def test_silent_failure_success_with_zero_orders():
    conn = FakeConn(runs=[run(status="success", acc=0, filled=0)], col=("success", None))
    assert kinds(conn, at(15, 50)) == ["silent_failure"]


def test_signal_zero_and_failed_run():
    conn = FakeConn(runs=[run(status="failed", picks=0, planned=0, acc=0, filled=0)])
    assert kinds(conn, at(15, 50)) == ["order_failure", "signal_zero"]


def test_rejected_scheduler_order():
    conn = FakeConn(runs=[run(status="partial", acc=4, filled=4)], bad_orders=[(9, "005930", "buy", "rejected", "40580000", "장종료")])
    assert kinds(conn, at(15, 50)) == ["order_failure", "order_failure"]


def test_recon_mismatch():
    assert kinds(FakeConn(runs=[run()], rec=(3, False, [{"symbol": "005930", "internal": 0, "broker": 1}])), at(15, 50)) == ["recon_mismatch"]
    assert kinds(FakeConn(runs=[run()], rec=(4, True, [])), at(15, 50)) == []


def test_wait_fills_polls_until_filled_and_survives_sync_error(monkeypatch):
    """종가 단일가처럼 늦게 체결돼도 기다리고, 조회가 한 번 실패해도 주문 기록을 잃지 않는다."""
    monkeypatch.setattr(trader.time, "sleep", lambda s: None)
    monkeypatch.setattr(trader, "filled_count", MagicMock(side_effect=[0, 2, 5]))
    sync = MagicMock(side_effect=[RuntimeError("x"), {"missing_at_broker": []}, {"missing_at_broker": []}])
    monkeypatch.setattr(trader.orders, "sync_fills", sync)
    far = datetime(2099, 1, 1, tzinfo=KST)
    assert trader.wait_fills(MagicMock(), 1, 3, "buy", 5, far) == (5, "")
    assert sync.call_count == 3


def test_wait_fills_deadline_reports_missing(monkeypatch):
    monkeypatch.setattr(trader.time, "sleep", lambda s: None)
    monkeypatch.setattr(trader, "filled_count", lambda *a: 0)
    monkeypatch.setattr(trader.orders, "sync_fills", lambda *a: {"missing_at_broker": ["1"]})
    n, problem = trader.wait_fills(MagicMock(), 1, 3, "buy", 5, datetime(2000, 1, 1, tzinfo=KST))
    assert n == 0 and "1건" in problem


@pytest.mark.parametrize("col,latest,want", [
    (None, TODAY, ["data_missing"]),                      # 수집 실행 기록 없음
    (("failed", "x"), TODAY, ["data_missing"]),
    (("success", None), date(2026, 12, 9), ["data_missing"]),  # 성공이라는데 오늘 일봉 없음 = 조용한 실패
    (("skipped", "휴장"), date(2026, 12, 9), []),        # 휴장일은 정상
])
def test_data_missing(col, latest, want):
    conn = FakeConn(runs=[run()], col=col, latest=latest)
    assert kinds(conn, at(16, 45)) == want
    assert kinds(conn, at(16, 0)) == []  # 16:40 전에는 판단하지 않는다


def test_run_missing_only_after_1545_and_ignores_synthetic():
    assert kinds(FakeConn(), at(15, 30)) == []
    assert kinds(FakeConn(), at(15, 50)) == ["run_missing"]
    assert "run_missing" in kinds(FakeConn(runs=[run(trig="synthetic")]), at(15, 50))
    assert kinds(FakeConn(runs=[run(status="skipped", picks=0, planned=0, acc=0, filled=0)]), at(15, 50)) == []  # 휴장 skipped
    assert kinds(FakeConn(), datetime(2026, 12, 12, 16, 0, tzinfo=KST)) == []  # 토요일


def test_run_checks_dedup_and_send_failure_recorded():
    conn = FakeConn(runs=[run(status="success", acc=0, filled=0)])
    send = MagicMock(return_value=77)
    first = alerts.run_checks(conn, now=at(15, 50), send=send)
    assert [r["kind"] for r in first] == ["silent_failure"]  # entry 실행은 있으므로 run_missing 아님
    assert all(r["sent"] for r in first) and "조용한 실패" in send.call_args_list[0][0][0]
    assert alerts.run_checks(conn, now=at(15, 55), send=send) == []  # 같은 문제는 한 번만

    conn2 = FakeConn(runs=[run(status="failed", acc=0, filled=0)])
    res = alerts.run_checks(conn2, now=at(15, 50), send=MagicMock(side_effect=RuntimeError("boom")))
    assert res and not res[0]["sent"] and next(iter(conn2.alerts.values()))["error"] == "boom"
    retry = alerts.run_checks(conn2, now=at(15, 55), send=MagicMock(return_value=9))  # 발송 실패한 알람은 다음 검사 때 재발송
    assert retry and retry[0]["sent"] and alerts.run_checks(conn2, now=at(16, 0), send=MagicMock()) == []


def test_send_telegram_never_leaks_token(monkeypatch):
    monkeypatch.setenv("ALERT_TELEGRAM_BOT_TOKEN", "123:SECRET")
    monkeypatch.setenv("ALERT_TELEGRAM_CHAT_ID", "42")
    import requests
    with patch("alerts.requests.post", side_effect=requests.ConnectionError("https://api.telegram.org/bot123:SECRET/sendMessage")):
        with pytest.raises(RuntimeError) as e:
            alerts.send_telegram("x")
    assert "SECRET" not in str(e.value) and e.value.__cause__ is None
    ok = MagicMock()
    ok.json.return_value = {"ok": True, "result": {"message_id": 5}}
    with patch("alerts.requests.post", return_value=ok) as p:
        assert alerts.send_telegram("hi") == 5
    assert p.call_args[1]["json"]["chat_id"] == "42"


def test_send_telegram_requires_config(monkeypatch):
    monkeypatch.delenv("ALERT_TELEGRAM_BOT_TOKEN", raising=False)
    with pytest.raises(RuntimeError):
        alerts.send_telegram("x")
