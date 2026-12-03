import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import candles
import collector


def test_decide_status():
    assert collector.decide_status(100, 0) == "success"
    assert collector.decide_status(100, 3) == "partial"
    assert collector.decide_status(100, 100) == "failed"
    assert collector.decide_status(0, 0) == "failed"  # 종목이 없으면 조용히 성공 처리하지 않는다


def test_is_weekend_uses_kst():
    assert collector.is_weekend(datetime(2026, 11, 28, 16, 0, tzinfo=candles.KST))   # 토
    assert collector.is_weekend(datetime(2026, 11, 29, 16, 0, tzinfo=candles.KST))   # 일
    assert not collector.is_weekend(datetime(2026, 11, 27, 16, 0, tzinfo=candles.KST))  # 금
