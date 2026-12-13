"""Create the standard development accounts with random passwords.

  python -m scripts.create_dev_users --out <file outside the repository>

Writes usernames and passwords to --out (refuses to overwrite it). Move them into a password manager and
delete the file. Skips any username that already exists. Development only.
"""
import argparse
import secrets
import sys
from pathlib import Path

from sqlalchemy import select

from backend.app.database import SessionLocal
from backend.app.models import User
from scripts.seed_users import upsert_user

ACCOUNTS = [
    ("coordinator1", "coordinator"), ("coordinator2", "coordinator"), ("fieldworker1", "field_worker"),
    ("viewer1", "viewer"), ("auditor1", "auditor"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    if args.out.exists():
        sys.exit(f"Refusing to overwrite {args.out}")
    lines, skipped = [], []
    with SessionLocal() as db:
        for username, role in ACCOUNTS:
            if db.scalar(select(User.id).where(User.username == username)):
                skipped.append(username)
                continue
            password = secrets.token_urlsafe(16)
            upsert_user(db, username, role, password)
            lines.append(f"{username}\t{role}\t{password}")
    if lines:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("username\trole\tpassword\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print(f"created {len(lines)} account(s); skipped existing: {skipped or 'none'}; passwords written to {args.out if lines else '(nothing written)'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
