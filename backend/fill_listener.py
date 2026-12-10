"""KIS 실시간 체결통보(WebSocket) 수신기 → order_notices 테이블 기록.

  cd ~/mini_trading_system/backend && set -a && . ../.env && set +a && ../.venv/bin/python fill_listener.py [--seconds N]

- 모의투자: ws://ops.koreainvestment.com:31000, tr_id H0STCNI9 / 실전: :21000, H0STCNI0 (이 프로그램은 모의만 허용)
- tr_key 는 계좌번호가 아니라 HTS ID (.env 의 KIS_HTS_ID).
- 통보 본문은 AES-256-CBC 로 암호화되어 오며, 구독 응답의 key/iv 로 복호화한다.
- PINGPONG 은 받은 그대로 돌려보낸다. 끊기면 지수 백오프로 재접속 (접속키도 새로 발급).
- 고객ID · 계좌번호 · 계좌명 필드는 DB 에 저장하지 않는다.
"""
import argparse
import asyncio
import base64
import json
import os
import sys
import time

import websockets
from cryptography.hazmat.primitives import padding
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

import db
import kis

# H0STCNI0/9 응답 필드 (앞 15개는 버전과 무관하게 고정 순서)
F_ORDER_NO, F_ORIG_NO, F_SIDE, F_RCTF, F_KIND, F_COND, F_SYMBOL, F_QTY, F_PRICE, F_TIME, F_REJECT, F_FILL, F_ACCEPT = range(2, 15)
SAFE_FIELDS = slice(2, 17)  # 0=고객ID, 1=계좌번호, 17~ 계좌명 등은 버린다
CONFIG_ERROR = 2  # 설정 오류: systemd 가 재시작하지 않는다 (RestartPreventExitStatus=2)


def decrypt(key: str, iv: str, b64: str) -> str:
    d = Cipher(algorithms.AES(key.encode()), modes.CBC(iv.encode())).decryptor()
    raw = d.update(base64.b64decode(b64)) + d.finalize()
    u = padding.PKCS7(128).unpadder()
    return (u.update(raw) + u.finalize()).decode("utf-8")


def parse_notice(plain: str) -> dict:
    f = plain.split("^")
    num = lambda s, cast=int: cast(s) if s and s.strip().lstrip("-").replace(".", "", 1).isdigit() else None
    return {
        "order_no": f[F_ORDER_NO] or None,
        "orig_order_no": f[F_ORIG_NO] if f[F_ORIG_NO].strip("0") else None,  # 신규 주문은 0000000000
        "symbol": f[F_SYMBOL],
        "side": "sell" if f[F_SIDE] == "01" else "buy",
        "is_fill": f[F_FILL] == "2",       # 2 = 체결, 1 = 주문·정정·취소·거부 접수 통보
        "rejected": f[F_REJECT] == "1",    # 0 = 승인, 1 = 거부
        "qty": num(f[F_QTY]),
        "price": num(f[F_PRICE], float),
        "fill_time": f[F_TIME] or None,
        "raw": "^".join(f[SAFE_FIELDS]),
    }


def save(n: dict) -> None:
    with db.connect() as conn:
        conn.execute(
            "INSERT INTO order_notices (order_no, orig_order_no, symbol, side, is_fill, rejected, qty, price, fill_time, raw) "
            "VALUES (%(order_no)s, %(orig_order_no)s, %(symbol)s, %(side)s, %(is_fill)s, %(rejected)s, %(qty)s, "
            "%(price)s, %(fill_time)s, %(raw)s)", n)


async def listen_once(hts_id: str, deadline: float | None) -> None:
    approval = await asyncio.to_thread(kis.get_approval_key)
    tr_id = kis.fill_notice_tr_id()
    async with websockets.connect(kis.ws_url(), ping_interval=None, open_timeout=15) as ws:
        await ws.send(json.dumps({
            "header": {"approval_key": approval, "custtype": "P", "tr_type": "1", "content-type": "utf-8"},
            "body": {"input": {"tr_id": tr_id, "tr_key": hts_id}},
        }))
        aes = None
        while True:
            timeout = None if deadline is None else max(0.1, deadline - time.time())
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout)
            except asyncio.TimeoutError:
                return
            if msg[0] in "01":  # 실시간 데이터: 암호화여부|tr_id|건수|본문
                enc, tid, _cnt, body = msg.split("|", 3)
                if tid != tr_id:
                    continue
                if enc == "1":
                    if aes is None:
                        print("암호키 수신 전 통보 — 건너뜀", flush=True)
                        continue
                    body = decrypt(*aes, body)
                n = parse_notice(body)
                await asyncio.to_thread(save, n)
                print(f"[{'체결' if n['is_fill'] else '통보'}{'·거부' if n['rejected'] else ''}] 주문 {n['order_no']} "
                      f"{n['side']} {n['symbol']} {n['qty']}주 @ {n['price']} ({n['fill_time']})", flush=True)
                continue
            j = json.loads(msg)
            tid = j.get("header", {}).get("tr_id")
            if tid == "PINGPONG":
                await ws.send(msg)
                continue
            b = j.get("body", {})
            if b.get("rt_cd") not in (None, "0"):
                raise RuntimeError(f"구독 실패: {b.get('msg_cd')} {b.get('msg1')}")
            out = b.get("output") or {}
            if out.get("key") and out.get("iv"):
                aes = (out["key"], out["iv"])
                print(f"구독 성공: {tid} ({b.get('msg1')})", flush=True)


async def main(seconds: int | None) -> int:
    if not kis.is_mock():
        print("KIS_ENV=mock 이 아닙니다. 체결통보 수신기는 모의투자에서만 실행합니다.", file=sys.stderr)
        return CONFIG_ERROR
    hts_id = os.environ.get("KIS_HTS_ID", "").strip()
    if not hts_id:
        print("KIS_HTS_ID 가 .env 에 없습니다 (체결통보 구독 키 = HTS ID).", file=sys.stderr)
        return CONFIG_ERROR
    deadline = time.time() + seconds if seconds else None
    backoff = 1
    while deadline is None or time.time() < deadline:
        started = time.time()
        try:
            await listen_once(hts_id, deadline)
        except Exception as e:  # 네트워크 끊김 등 → 재접속
            if time.time() - started > 60:
                backoff = 1  # 한동안 정상이었으면 처음 간격부터 다시
            print(f"연결 오류: {e!r} — {backoff}s 후 재접속", flush=True)
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 60)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=None, help="N 초 후 종료 (기본: 무한)")
    sys.exit(asyncio.run(main(ap.parse_args().seconds)))
