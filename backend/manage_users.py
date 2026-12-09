"""사용자 관리 CLI (서버에서 직접 실행). 비밀번호는 화면에 보이지 않게 입력받는다.

  python manage_users.py list
  python manage_users.py set-password admin          # 기본 비밀번호(admin1234) 교체
  python manage_users.py create alice [--role user]

API 에는 비밀번호 변경 엔드포인트가 없으므로 운영 서버의 관리자 비밀번호는 이 스크립트로 바꾼다.
"""
import argparse
import getpass
import sys

import db
import security


def _ask_password() -> str:
    pw = getpass.getpass("새 비밀번호 (12자 이상): ")
    if len(pw) < 12:
        sys.exit("12자 이상이어야 합니다.")
    if pw != getpass.getpass("한 번 더: "):
        sys.exit("두 입력이 다릅니다.")
    if pw in ("admin1234", "password1234"):
        sys.exit("기본/추측 쉬운 비밀번호는 쓸 수 없습니다.")
    return pw


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sp = sub.add_parser("set-password")
    sp.add_argument("username")
    cp = sub.add_parser("create")
    cp.add_argument("username")
    cp.add_argument("--role", choices=("admin", "user"), default="user")
    args = ap.parse_args(argv)

    with db.connect() as conn:
        if args.cmd == "list":
            for r in conn.execute("SELECT id, username, role, created_at FROM users ORDER BY id"):
                print(f"{r[0]:>3}  {r[1]:20} {r[2]:6} {r[3]:%Y-%m-%d}")
            return 0
        if args.cmd == "set-password":
            if not conn.execute("SELECT 1 FROM users WHERE username = %s", (args.username,)).fetchone():
                sys.exit(f"사용자 없음: {args.username}")
            conn.execute("UPDATE users SET password_hash = %s WHERE username = %s",
                         (security.hash_password(_ask_password()), args.username))
            print(f"{args.username} 비밀번호를 바꿨습니다. (이미 발급된 토큰은 만료 시각까지 유효)")
            return 0
        row = conn.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING RETURNING id",
            (args.username, security.hash_password(_ask_password()), args.role)).fetchone()
        if not row:
            sys.exit(f"이미 있음: {args.username}")
        print(f"생성: id={row[0]} {args.username} ({args.role})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
