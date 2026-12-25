"""
Tonight's predictions with the production logistic matchup model.

Daily path writes injury-independent base features, then scores with the
morning injury list via score_with_injuries (same function Streamlit/lock use).
"""

from __future__ import annotations

import os
import sqlite3
import sys

import pandas as pd

from nba_ml.live_sources import LIVE_DIR, nba_today_str
from nba_ml.serve import (
    DB_NAME,
    HISTORY_DIR,
    build_base_features,
    ensure_live_db,
    load_live_csv,
    load_model_bundle,
    load_schedule_ctx,
    resolve_season_id,
    score_with_injuries,
    write_base_features,
)


def _slate_date(games: pd.DataFrame) -> str:
    if games is not None and not games.empty and "GAME_DATE_EST" in games.columns:
        raw = str(games["GAME_DATE_EST"].iloc[0])
        if raw and raw.lower() != "nan":
            return raw.split("T")[0]
    return nba_today_str()


def main() -> int:
    print("--- PREDICTING TONIGHT (logistic matchup) ---")
    try:
        bundle = load_model_bundle()
    except FileNotFoundError as exc:
        print(f"[FAIL] Missing model artifact: {exc}")
        return 1

    print(f"  Calibration (VAL-selected): {bundle['calibration']}")

    try:
        games = load_live_csv("todays_games.csv")
    except FileNotFoundError:
        print("[FAIL] todays_games.csv missing.")
        return 1
    try:
        rosters = load_live_csv("todays_rosters.csv")
    except FileNotFoundError:
        print("  [WARNING] todays_rosters.csv missing.")
        rosters = pd.DataFrame()
    try:
        injuries_raw = load_live_csv("injuries.csv")
    except FileNotFoundError:
        print("[FAIL] injuries.csv missing — injury extract is required.")
        return 1

    try:
        ensure_live_db(DB_NAME)
    except FileNotFoundError as exc:
        print(f"[FAIL] {exc}")
        return 1

    schedule_ctx = load_schedule_ctx()
    conn = sqlite3.connect(DB_NAME)
    season_id = resolve_season_id(conn)
    print(f"  Using season_id={season_id} for player priors")

    base = build_base_features(games, bundle["elo"], schedule_ctx, conn)
    conn.close()
    if base.empty:
        print("[FAIL] No base feature rows.")
        return 1

    day = _slate_date(games)
    dated = write_base_features(base, day=day)
    print(f"  Wrote {dated} ({len(base)} games)")

    out = score_with_injuries(
        base, injuries_raw, rosters=rosters, bundle=bundle, log_unmatched=True
    )
    if out.empty:
        print("[FAIL] No predictions generated.")
        return 1

    for _, pred in out.iterrows():
        print(
            f"  {pred['Away_Team']} @ {pred['Home_Team']}: "
            f"home {float(pred['Home_Win_Prob']):.1%} -> {pred['Predicted_Winner']} "
            f"(def {float(pred['Home_Player_Deficit']):.1f}/"
            f"{float(pred['Away_Player_Deficit']):.1f})"
        )

    os.makedirs(LIVE_DIR, exist_ok=True)
    live_pred = os.path.join(LIVE_DIR, "final_predictions.csv")
    out.to_csv(live_pred, index=False)
    os.makedirs(HISTORY_DIR, exist_ok=True)
    out.to_csv(os.path.join(HISTORY_DIR, f"preds_{day}.csv"), index=False)
    print(f"\n[SUCCESS] Wrote {live_pred} + history/preds_{day}.csv ({len(out)} games)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
