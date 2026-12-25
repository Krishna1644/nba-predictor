"""Late injury refresh, lock snapshots, and fetch-failure exits."""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from nba_ml.absence import canonicalize_injury_status
from nba_ml.features import compute_team_absence_deficit
from nba_ml.player_priors import serving_missing_ids_from_injuries
from nba_ml.serve import (
    game_has_started,
    lock_predictions,
    questionable_flags_for_team,
    refresh_unstarted_predictions,
    score_with_injuries,
)

ET = ZoneInfo("America/New_York")


def _has_live_stack() -> bool:
    return (
        os.path.exists("models/logistic_baseline.pkl")
        and os.path.exists("data/live/todays_games.csv")
        and os.path.exists("data/live/todays_rosters.csv")
        and os.path.exists("data/live/injuries.csv")
        and (os.path.exists("nba_stats.db") or os.path.exists("data/nba_stats_live.db.gz"))
    )


@pytest.mark.skipif(not _has_live_stack(), reason="live slate / model / DB missing")
def test_unchanged_injuries_refresh_matches_daily(tmp_path, monkeypatch):
    from nba_ml.serve import build_base_features, load_live_csv, load_model_bundle, load_schedule_ctx
    import sqlite3
    from nba_ml.serve import ensure_live_db, resolve_season_id

    ensure_live_db()
    games = load_live_csv("todays_games.csv")
    rosters = load_live_csv("todays_rosters.csv")
    injuries = load_live_csv("injuries.csv")
    bundle = load_model_bundle()
    conn = sqlite3.connect("nba_stats.db")
    resolve_season_id(conn)
    base = build_base_features(games, bundle["elo"], load_schedule_ctx(), conn)
    conn.close()
    daily = score_with_injuries(base, injuries, rosters=rosters, bundle=bundle)
    refresh = score_with_injuries(base, injuries.copy(), rosters=rosters, bundle=bundle)
    cols = ["GAME_ID", "Home_Win_Prob", "Predicted_Winner", "Home_Player_Deficit", "Away_Player_Deficit"]
    pd.testing.assert_frame_equal(
        daily[cols].reset_index(drop=True),
        refresh[cols].reset_index(drop=True),
        check_exact=False,
        rtol=0,
        atol=0,
    )


def test_out_to_available_removes_deficit():
    roster = pd.DataFrame(
        {"PLAYER_ID": [1, 2], "PLAYER": ["Star Player", "Role Player"], "TeamID": [10, 10]}
    )
    prior = {
        1: {"impact_eff": 20.0, "minutes": 32.0, "consecutive_misses": 0},
        2: {"impact_eff": 8.0, "minutes": 22.0, "consecutive_misses": 0},
    }
    out_inj = pd.DataFrame({"Player": ["Star Player"], "Status": ["Out"]})
    cleared = pd.DataFrame({"Player": ["Star Player"], "Status": ["Available"]})
    missing_out = serving_missing_ids_from_injuries(out_inj, roster, prior)
    missing_cleared = serving_missing_ids_from_injuries(cleared, roster, prior)
    assert 1 in missing_out
    assert 1 not in missing_cleared
    assert compute_team_absence_deficit(missing_out, prior, value_key="impact_eff") == 20.0
    assert compute_team_absence_deficit(missing_cleared, prior, value_key="impact_eff") == 0.0


def test_questionable_displayed_and_not_counted():
    roster = pd.DataFrame({"PLAYER_ID": [1], "PLAYER": ["Star Player"], "TeamID": [10]})
    injuries = pd.DataFrame(
        {
            "Player": ["Star Player"],
            "Status": ["Questionable"],
            "TeamID": [10],
            "Injury": ["Ankle"],
        }
    )
    prior = {1: {"impact_eff": 20.0, "minutes": 32.0, "consecutive_misses": 0}}
    missing = serving_missing_ids_from_injuries(injuries, roster, prior)
    assert missing == []
    assert compute_team_absence_deficit(missing, prior, value_key="impact_eff") == 0.0
    flags = questionable_flags_for_team(injuries, 10, roster)
    assert flags and "Star Player" in flags[0]
    assert canonicalize_injury_status("Questionable") == "Questionable"


def test_started_game_is_not_rescored(monkeypatch):
    tip = datetime(2026, 12, 4, 19, 0, tzinfo=ET)
    now = tip + timedelta(minutes=5)
    morning = pd.DataFrame(
        [
            {
                "GAME_ID": "401",
                "Home_Team": "Home",
                "Away_Team": "Away",
                "Home_Win_Prob": 0.61,
                "Away_Win_Prob": 0.39,
                "Predicted_Winner": "Home",
                "Win_Probability": 0.61,
                "Confidence": 0.61,
                "Home_Player_Deficit": 1.0,
                "Away_Player_Deficit": 2.0,
                "Reason": "morning",
            }
        ]
    )
    base = pd.DataFrame(
        [
            {
                "GAME_ID": "401",
                "TIP_TIME_ET": tip.isoformat(),
                "HOME_TEAM_ID": 1,
                "VISITOR_TEAM_ID": 2,
                "Home_Team": "Home",
                "Away_Team": "Away",
                "elo_diff": 0,
                "rest_diff": 0,
                "b2b_diff": 0,
                "g7_diff": 0,
                "form_pts_diff": 0,
                "form_reb_diff": 0,
                "form_ast_diff": 0,
                "form_pm_diff": 0,
                "Home_Rest": 2,
                "Away_Rest": 2,
                "Home_B2B": 0,
                "Away_B2B": 0,
                "Home_G7": 3,
                "Away_G7": 3,
            }
        ]
    )

    def boom(*_a, **_k):
        return pd.DataFrame(
            [
                {
                    "GAME_ID": "401",
                    "Home_Win_Prob": 0.10,
                    "Away_Win_Prob": 0.90,
                    "Predicted_Winner": "Away",
                    "Win_Probability": 0.90,
                    "Confidence": 0.90,
                    "Home_Player_Deficit": 99.0,
                    "Away_Player_Deficit": 0.0,
                    "Reason": "rescored",
                }
            ]
        )

    monkeypatch.setattr("nba_ml.serve.score_with_injuries", boom)
    out = refresh_unstarted_predictions(
        morning, base, pd.DataFrame(), now=now, rosters=pd.DataFrame()
    )
    assert float(out.iloc[0]["Home_Win_Prob"]) == 0.61
    assert out.iloc[0]["Predicted_Winner"] == "Home"
    assert bool(out.iloc[0]["Game_Started"]) is True
    assert game_has_started(base.iloc[0], now=now)


def test_lock_keeps_first_snapshot_and_skips_after_tip(tmp_path, monkeypatch):
    tip = datetime(2026, 12, 4, 20, 0, tzinfo=ET)
    first_now = tip - timedelta(minutes=45)
    later_now = tip - timedelta(minutes=10)
    after_tip = tip + timedelta(minutes=1)
    day = tip.date().isoformat()
    live = tmp_path / "data" / "live"
    hist = tmp_path / "history"
    live.mkdir(parents=True)
    hist.mkdir()
    base = pd.DataFrame(
        [
            {
                "GAME_ID": "777",
                "TIP_TIME_ET": tip.isoformat(),
                "HOME_TEAM_ID": 1,
                "VISITOR_TEAM_ID": 2,
                "Home_Team": "Home",
                "Away_Team": "Away",
                "elo_diff": 10.0,
                "rest_diff": 0,
                "b2b_diff": 0,
                "g7_diff": 0,
                "form_pts_diff": 0,
                "form_reb_diff": 0,
                "form_ast_diff": 0,
                "form_pm_diff": 0,
                "Home_Rest": 2,
                "Away_Rest": 2,
                "Home_B2B": 0,
                "Away_B2B": 0,
                "Home_G7": 3,
                "Away_G7": 3,
            }
        ]
    )
    base.to_csv(live / "base_features.csv", index=False)
    base.to_csv(live / f"base_features_{day}.csv", index=False)

    monkeypatch.setattr("nba_ml.serve.LIVE_DIR", str(live))
    monkeypatch.setattr("nba_ml.live_sources.LIVE_DIR", str(live))

    calls = {"n": 0}

    def fake_score(base_rows, injuries_df, **_k):
        calls["n"] += 1
        p = 0.70 if calls["n"] == 1 else 0.55
        return pd.DataFrame(
            [
                {
                    "GAME_ID": "777",
                    "Home_Team": "Home",
                    "Away_Team": "Away",
                    "Home_Win_Prob": p,
                    "Away_Win_Prob": 1 - p,
                    "Predicted_Winner": "Home",
                    "Win_Probability": p,
                    "Confidence": p,
                }
            ]
        )

    monkeypatch.setattr("nba_ml.serve.score_with_injuries", fake_score)
    injuries = pd.DataFrame({"Player": ["A"], "Status": ["Out"]})

    code, _ = lock_predictions(
        now=first_now,
        injuries_df=injuries,
        fetch_injuries=False,
        history_dir=str(hist),
    )
    assert code == 0
    locked = pd.read_csv(hist / f"preds_final_{day}.csv")
    assert float(locked.iloc[0]["Home_Win_Prob"]) == 0.70

    code, _ = lock_predictions(
        now=later_now,
        injuries_df=injuries,
        fetch_injuries=False,
        history_dir=str(hist),
    )
    assert code == 0
    locked2 = pd.read_csv(hist / f"preds_final_{day}.csv")
    assert len(locked2) == 1
    assert float(locked2.iloc[0]["Home_Win_Prob"]) == 0.70

    code, msg = lock_predictions(
        now=after_tip,
        injuries_df=injuries,
        fetch_injuries=False,
        history_dir=str(hist),
    )
    assert code == 0
    locked3 = pd.read_csv(hist / f"preds_final_{day}.csv")
    assert float(locked3.iloc[0]["Home_Win_Prob"]) == 0.70
    assert "already locked" in msg or "No games" in msg


def test_lock_exits_nonzero_when_injury_fetch_fails(monkeypatch, tmp_path):
    live = tmp_path / "data" / "live"
    live.mkdir(parents=True)
    pd.DataFrame(
        [{"GAME_ID": "1", "TIP_TIME_ET": "2026-12-04T20:00:00-05:00"}]
    ).to_csv(live / "base_features.csv", index=False)
    monkeypatch.setattr("nba_ml.serve.LIVE_DIR", str(live))

    def boom():
        raise RuntimeError("espn down")

    monkeypatch.setattr("nba_ml.serve.fetch_espn_injuries_or_raise", boom)
    code, msg = lock_predictions(fetch_injuries=True, history_dir=str(tmp_path / "history"))
    assert code != 0
    assert "fetch failed" in msg.lower()


def test_fetch_live_exits_nonzero_when_injury_fetch_fails(monkeypatch):
    import scripts.fetch_live as fetch_live

    def boom(*_a, **_k):
        raise RuntimeError("espn injuries failed")

    monkeypatch.setattr(fetch_live, "fetch_with_fallback", boom)
    monkeypatch.setattr(
        "sys.argv",
        ["fetch_live.py", "--source", "espn", "--skip-stats"],
    )
    assert fetch_live.main() != 0
