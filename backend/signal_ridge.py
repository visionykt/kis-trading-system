"""Week 13 자동 운전 신호: Week 11 최종 후보 Ridge(alpha=100) 의 '오늘' Top-K.

Week 11 감사 결과 Walk-Forward 샤프가 Ridge 4.24 · Ridge+GRU 앙상블 4.22 로 구분되지 않아,
torch 없이 1GB 서버에서 매일 다시 학습할 수 있는 Ridge 를 운영 신호로 쓴다.

- 입력: Week 10 과 동일한 17개 팩터의 '당일 100종목 횡단면 순위 - 0.5' (스케일러 fit 없음 → 누수 없음)
- 타깃: 다음 날 밤 수익률(D 종가 → D+1 시가)의 횡단면 초과수익 (y_excess)
- 학습: 신호일 이전에 정답이 확정된 모든 (날짜, 종목) 샘플 (2020-01 ~ 어제 신호). 매 실행 정규방정식으로 다시 푼다(수 초).
- 장중 신호: 오늘 일봉이 아직 DB 에 없으면 snapshot(현재가 기반 임시 일봉)을 패널 끝에 붙여 오늘 피처를 만든다.
  백테스트는 '종가 확정 후 신호'이므로, 장 마감 전 신호는 종가 대신 15시대 가격을 쓰는 근사다 (보고서에 명시).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import universe
import week08 as w8
import week10_dataset as ds

ALPHA = 100.0  # week10_nn.make_sk("ridge") 와 동일


def ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float = ALPHA) -> tuple[np.ndarray, float]:
    """sklearn Ridge(alpha, fit_intercept=True) 와 같은 해: 절편은 벌점 없이, 중심화 후 (X'X + aI)b = X'y."""
    xm, ym = X.mean(0), y.mean()
    Xc = X - xm
    b = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return b, float(ym - xm @ b)


def append_snapshot(panel: dict[str, pd.DataFrame], day: pd.Timestamp, snap: dict[str, dict]) -> dict[str, pd.DataFrame]:
    """패널 끝에 day 행(임시 일봉)을 붙인다. snap = {symbol: {open, high, low, close, volume}}."""
    out = {}
    for f, df in panel.items():
        row = pd.DataFrame([{s: (snap.get(s) or {}).get(f, np.nan) for s in df.columns}], index=pd.DatetimeIndex([day]))
        out[f] = pd.concat([df, row.astype(float)])
    return out


def latest_picks(k: int = 5, panel: dict[str, pd.DataFrame] | None = None, snapshot: dict[str, dict] | None = None,
                 day: pd.Timestamp | None = None) -> dict:
    if panel is None:
        panel = universe.load_panel()
    last = panel["close"].index[-1]
    if snapshot is not None and day is not None and day > last:
        panel = append_snapshot(panel, day, snapshot)
    data = ds.build(panel, end=panel["close"].index[-1])
    cube, y, ok = data.cube, data.y_excess, data.ok_2d
    T = cube.shape[0]

    train = ok.copy()
    train[: data.eng.t0 + 1] = False          # 평가 시작(2020-01) 이전 신호 제외 — Week 10/11 과 같은 시작점
    train &= np.isfinite(y)                  # 정답(다음 날 밤 수익)이 확정된 샘플만 → 마지막 날은 자동 제외
    ti, ii = np.nonzero(train)
    b, c = ridge_fit(cube[ti, ii].astype(np.float64), y[ti, ii].astype(np.float64))

    t = T - 1
    valid = np.nonzero(ok[t])[0]
    if len(valid) == 0:
        return {"signal_date": str(panel["close"].index[t].date()), "picks": [], "n_train": int(len(ti)), "n_valid": 0}
    score = cube[t, valid].astype(np.float64) @ b + c
    order = np.argsort(-score)[:k]
    cols = data.eng.cols
    close = panel["close"].iloc[t]
    return {
        "signal_date": str(panel["close"].index[t].date()),
        "picks": [{"symbol": cols[valid[j]], "score": round(float(score[j]), 6), "close": float(close[cols[valid[j]]])}
                  for j in order],
        "n_train": int(len(ti)), "n_valid": int(len(valid)),
        "coef": {f: round(float(v), 6) for f, v in zip(data.features, b)},
    }


if __name__ == "__main__":
    import json
    import time
    t0 = time.time()
    r = latest_picks()
    r.pop("coef")
    print(json.dumps(r, ensure_ascii=False, indent=1), f"\n{time.time() - t0:.1f}s")
