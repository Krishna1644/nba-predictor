"""
Freeze pre-tip predictions for games tipping within the next 60 minutes.

Uses ESPN injuries (cloud-safe). Keeps the first lock per game. Never writes
after tip. Exits nonzero if the injury fetch fails.

  python scripts/lock_predictions.py
"""

from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from nba_ml.serve import ensure_live_db, lock_predictions


def main() -> int:
    try:
        ensure_live_db()
    except FileNotFoundError as exc:
        print(f"[FAIL] {exc}")
        return 1
    code, msg = lock_predictions(fetch_injuries=True)
    prefix = "[OK]" if code == 0 else "[FAIL]"
    print(f"{prefix} {msg}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
