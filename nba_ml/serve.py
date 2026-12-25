"""
Serving helpers: injury-independent base features + score_with_injuries.

Daily pipeline writes base rows. Streamlit / lock jobs recompute only absence
columns via compute_team_absence_deficit, then score the saved logistic model.
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import sqlite3
from datetime import datetime, timedelta
from typing import Iterable
from zoneinfo import ZoneInfo

import joblib
import pandas as pd

from nba_ml.absence import canonicalize_injury_status, is_exact_out_status
from nba_ml.features import LOOKBACK, REST_DAYS_CAP, compute_team_absence_deficit
from nba_ml.live_sources import LIVE_DIR, nba_today_str
from nba_ml.player_priors import (
    annotate_consecutive_misses,
    build_prior_lookup_from_db,
    match_name_key,
    serving_missing_ids_from_injuries,
)
from nba_ml.team_ids import team_abbr, team_name

DB_NAME = "nba_stats.db"
SLIM_DB_GZ = os.path.join("data", "nba_stats_live.db.gz")
MODELS_DIR = "models"
HISTORY_DIR = "history"
LIVE_SEASON_ID = "22026"
NBA_TZ = ZoneInfo("America/New_York")
LOCK_WINDOW_MINUTES = 60

BASE_FEATURE_COLS = [
    "elo_diff",
    "rest_diff",
    "b2b_diff",
    "g7_diff",
    "form_pts_diff",
    "form_reb_diff",
    "form_ast_diff",
    "form_pm_diff",
]
ABSENCE_FEATURE_COLS = [
    "player_deficit_diff",
    "player_deficit_eff_diff",
    "player_deficit_minutes_diff",
    "missing_starter_diff",
]
FLAG_STATUSES = {"Questionable", "Doubtful", "Day-To-Day"}


def ensure_live_db(db_path: str = DB_NAME, gz_path: str = SLIM_DB_GZ) -> str:
    """Unpack the committed slim DB if the working copy is missing."""
    if os.path.exists(db_path):
        return db_path
    if os.path.exists(gz_path):
        with gzip.open(gz_path, "rb") as f_in, open(db_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        return db_path
    raise FileNotFoundError(
        f"Missing {db_path} and {gz_path}. Unpack the slim live DB first."
    )


def _read_csv_first(*paths: str) -> pd.DataFrame:
    for p in paths:
        if p and os.path.exists(p):
            return pd.read_csv(p)
    raise FileNotFoundError(paths[0] if paths else "csv")


def load_live_csv(name: str) -> pd.DataFrame:
    return _read_csv_first(os.path.join(LIVE_DIR, name), name)


def load_model_bundle() -> dict:
    model_path = os.path.join(MODELS_DIR, "logistic_baseline.pkl")
    elo_path = os.path.join(MODELS_DIR, "elo_ratings.json")
    cols_path = os.path.join(MODELS_DIR, "logistic_feature_columns.json")
    coef_path = os.path.join(MODELS_DIR, "logistic_coefficients.json")
    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)
    if not os.path.exists(elo_path):
        raise FileNotFoundError(elo_path)
    model = joblib.load(model_path)
    with open(elo_path, encoding="utf-8") as f:
        elo = json.load(f)
    value_key = "impact_eff"
    calib = "none"
    feature_cols = BASE_FEATURE_COLS + ["player_deficit_eff_diff"]
    if os.path.exists(cols_path):
        with open(cols_path, encoding="utf-8") as f:
            meta = json.load(f)
        feature_cols = meta["columns"]
        value_key = meta.get("value_key", value_key)
        calib = meta.get("calibration", "none")
    coefs = {}
    if os.path.exists(coef_path):
        with open(coef_path, encoding="utf-8") as f:
            coefs = json.load(f)
    return {
        "model": model,
        "elo": elo,
        "feature_cols": feature_cols,
        "value_key": value_key,
        "calibration": calib,
        "coefs": coefs,
    }


def load_schedule_ctx() -> dict:
    try:
        ctx = load_live_csv("schedule_context.csv")
    except FileNotFoundError:
        return {}
    out = {}
    for r in ctx.itertuples():
        rest = int(min(int(r.rest_days), REST_DAYS_CAP))
        out[int(r.TEAM_ID)] = {
            "rest_days": rest,
            "is_back_to_back": int(r.is_back_to_back),
            "games_last_7": int(r.games_last_7),
        }
    return out


def rolling_form_from_db(conn, abbr: str) -> dict:
    q = """
        SELECT Game_ID, GAME_DATE,
               SUM(PTS) as team_pts, SUM(REB) as team_reb, SUM(AST) as team_ast,
               AVG(PLUS_MINUS) as plus_minus
        FROM player_logs
        WHERE MATCHUP LIKE ?
        GROUP BY Game_ID, GAME_DATE
        ORDER BY GAME_DATE DESC
        LIMIT ?
    """
    hist = pd.read_sql(q, conn, params=(f"{abbr} %", LOOKBACK))
    if hist.empty:
        return {"form_pts": 110.0, "form_reb": 44.0, "form_ast": 25.0, "form_pm": 0.0}
    return {
        "form_pts": float(hist["team_pts"].mean()),
        "form_reb": float(hist["team_reb"].mean()),
        "form_ast": float(hist["team_ast"].mean()),
        "form_pm": float(hist["plus_minus"].mean()),
    }


def resolve_season_id(conn) -> str:
    rows = pd.read_sql(
        "SELECT SEASON_ID, MAX(GAME_DATE) mx FROM player_logs GROUP BY SEASON_ID ORDER BY mx DESC",
        conn,
    )
    if rows.empty:
        return LIVE_SEASON_ID
    ids = set(rows["SEASON_ID"].astype(str))
    if LIVE_SEASON_ID in ids:
        return LIVE_SEASON_ID
    return str(rows.iloc[0]["SEASON_ID"])


def injuries_for_tonight(
    injuries: pd.DataFrame,
    team_ids: list[int],
    rosters: pd.DataFrame,
) -> pd.DataFrame:
    if injuries is None or injuries.empty:
        return pd.DataFrame()
    tonight = set(int(t) for t in team_ids)
    if "TeamID" in injuries.columns and injuries["TeamID"].notna().any():
        return injuries[
            injuries["TeamID"].apply(lambda x: pd.notna(x) and int(x) in tonight)
        ].copy()
    if rosters is None or rosters.empty or "PLAYER" not in rosters.columns:
        return injuries.copy()
    keys = {match_name_key(str(p)) for p in rosters["PLAYER"].tolist()}
    return injuries[
        injuries["Player"].map(lambda n: match_name_key(str(n)) in keys)
    ].copy()


def team_absence_deficit_for_serve(
    conn,
    season_id: str,
    team_id: int,
    abbr: str,
    rosters: pd.DataFrame,
    injuries: pd.DataFrame,
    min_minutes: float,
    value_key: str = "impact",
    unmatched_out: list[str] | None = None,
) -> float:
    roster = rosters[rosters["TeamID"] == team_id]
    if roster.empty:
        return 0.0
    team_inj = injuries
    if injuries is not None and not injuries.empty and "TeamID" in injuries.columns:
        team_inj = injuries[
            injuries["TeamID"].apply(lambda x: pd.notna(x) and int(x) == int(team_id))
        ]
    pids = [int(x) for x in roster["PLAYER_ID"].tolist()]
    prior_lookup = build_prior_lookup_from_db(conn, season_id, pids)
    prior_lookup = annotate_consecutive_misses(
        conn,
        season_id,
        abbr,
        prior_lookup,
        miss_season_id=LIVE_SEASON_ID,
    )
    adjusted = {
        pid: {**p, "minutes": p["minutes"] if p["minutes"] >= min_minutes else 0.0}
        for pid, p in prior_lookup.items()
    }
    missing_ids = serving_missing_ids_from_injuries(
        team_inj, roster, adjusted, unmatched_out=unmatched_out
    )
    return compute_team_absence_deficit(
        missing_ids, prior_lookup, value_key=value_key
    )


def biggest_feature_reason(row: dict, coefs: dict, home_name: str, away_name: str) -> str:
    if not coefs:
        return "Model blend of Elo, rest, form, and absences."
    scored = []
    for feat, coef in coefs.items():
        if feat not in row:
            continue
        contrib = float(coef) * float(row[feat])
        scored.append((abs(contrib), feat, contrib, row[feat]))
    if not scored:
        return "Model blend of Elo, rest, form, and absences."
    scored.sort(reverse=True)
    _, feat, contrib, raw = scored[0]
    favors_home = contrib > 0
    side = home_name if favors_home else away_name
    labels = {
        "elo_diff": f"Elo edge for {side}",
        "rest_diff": f"Rest edge for {side}",
        "b2b_diff": f"Back-to-back load favors {side}",
        "g7_diff": f"Schedule density favors {side}",
        "player_deficit_eff_diff": (
            f"Absence hole larger for {away_name if favors_home else home_name}"
            if abs(float(raw)) > 0.05
            else f"Absence differential favors {side}"
        ),
        "player_deficit_diff": f"Absence differential favors {side}",
        "form_pts_diff": f"Recent scoring form favors {side}",
        "form_reb_diff": f"Recent rebound form favors {side}",
        "form_ast_diff": f"Recent assist form favors {side}",
        "form_pm_diff": f"Recent plus/minus favors {side}",
    }
    return labels.get(feat, f"{feat} favors {side}")


def tip_from_status_text(status: str, game_date: str) -> str:
    """Parse '11/20 - 7:00 PM EST' + slate date into an ET ISO timestamp."""
    import re

    text = str(status or "")
    m = re.search(r"(\d{1,2}):(\d{2})\s*(AM|PM)", text, flags=re.I)
    if not m or not game_date:
        return ""
    hour = int(m.group(1)) % 12
    if m.group(3).upper() == "PM":
        hour += 12
    minute = int(m.group(2))
    day = str(game_date).split("T")[0]
    try:
        dt = datetime.fromisoformat(day).replace(
            hour=hour, minute=minute, tzinfo=NBA_TZ
        )
        return dt.isoformat()
    except Exception:
        return ""


def parse_tip_et(value) -> datetime | None:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    raw = str(value).strip()
    if not raw or raw.lower() == "nan":
        return None
    ts = pd.Timestamp(raw)
    if ts.tzinfo is None:
        ts = ts.tz_localize(NBA_TZ)
    else:
        ts = ts.tz_convert(NBA_TZ)
    return ts.to_pydatetime()


def now_et() -> datetime:
    return datetime.now(NBA_TZ)


def game_has_started(row, now: datetime | None = None) -> bool:
    now = now or now_et()
    tip = parse_tip_et(row.get("TIP_TIME_ET") if hasattr(row, "get") else row["TIP_TIME_ET"])
    if tip is not None:
        if now.tzinfo is None:
            now = now.replace(tzinfo=NBA_TZ)
        return now >= tip
    status = str(row.get("GAME_STATUS_TEXT", "") if hasattr(row, "get") else "").lower()
    return any(
        k in status
        for k in ("final", "halftime", "in progress", "end of", "q1", "q2", "q3", "q4")
    )


def game_in_lock_window(
    row, now: datetime | None = None, window_minutes: int = LOCK_WINDOW_MINUTES
) -> bool:
    """True when tip is still ahead and within the next `window_minutes`."""
    now = now or now_et()
    if now.tzinfo is None:
        now = now.replace(tzinfo=NBA_TZ)
    tip = parse_tip_et(row.get("TIP_TIME_ET") if hasattr(row, "get") else row["TIP_TIME_ET"])
    if tip is None:
        return False
    if now >= tip:
        return False
    return tip <= now + timedelta(minutes=window_minutes)


def questionable_flags_for_team(
    injuries: pd.DataFrame, team_id: int, roster: pd.DataFrame | None = None
) -> list[str]:
    if injuries is None or injuries.empty:
        return []
    df = injuries
    if "TeamID" in df.columns:
        df = df[df["TeamID"].apply(lambda x: pd.notna(x) and int(x) == int(team_id))]
    elif roster is not None and not roster.empty:
        keys = {match_name_key(str(p)) for p in roster["PLAYER"].tolist()}
        df = df[df["Player"].map(lambda n: match_name_key(str(n)) in keys)]
    flags = []
    for _, r in df.iterrows():
        status = canonicalize_injury_status(r.get("Status", ""))
        raw = str(r.get("Status", "")).strip()
        if status in FLAG_STATUSES or raw in FLAG_STATUSES or "day-to-day" in raw.lower():
            flags.append(f"{r.get('Player')} ({status if status in FLAG_STATUSES else raw})")
    return flags


def build_base_features(
    games: pd.DataFrame,
    elo: dict,
    schedule_ctx: dict,
    conn,
) -> pd.DataFrame:
    """Injury-independent per-game features + ids / tip time."""
    rows = []
    for _, g in games.iterrows():
        home_id, away_id = int(g["HOME_TEAM_ID"]), int(g["VISITOR_TEAM_ID"])
        home_abbr = team_abbr(home_id)
        away_abbr = team_abbr(away_id)
        if not home_abbr or not away_abbr:
            continue
        hs = schedule_ctx.get(
            home_id, {"rest_days": 2, "is_back_to_back": 0, "games_last_7": 3}
        )
        as_ = schedule_ctx.get(
            away_id, {"rest_days": 2, "is_back_to_back": 0, "games_last_7": 3}
        )
        hf = rolling_form_from_db(conn, home_abbr)
        af = rolling_form_from_db(conn, away_abbr)
        home_elo = float(elo.get(home_abbr, 1500))
        away_elo = float(elo.get(away_abbr, 1500))
        tip = g["TIP_TIME_ET"] if "TIP_TIME_ET" in g.index else ""
        if tip is None or (isinstance(tip, float) and pd.isna(tip)) or str(tip).strip() in ("", "nan"):
            tip = tip_from_status_text(
                str(g.get("GAME_STATUS_TEXT", "")),
                str(g.get("GAME_DATE_EST", "")),
            )
        rows.append(
            {
                "GAME_ID": g["GAME_ID"],
                "GAME_DATE_EST": g.get("GAME_DATE_EST", ""),
                "TIP_TIME_ET": tip,
                "GAME_STATUS_TEXT": g.get("GAME_STATUS_TEXT", ""),
                "HOME_TEAM_ID": home_id,
                "VISITOR_TEAM_ID": away_id,
                "Home_Team": team_name(home_id),
                "Away_Team": team_name(away_id),
                "elo_diff": home_elo - away_elo,
                "rest_diff": hs["rest_days"] - as_["rest_days"],
                "b2b_diff": hs["is_back_to_back"] - as_["is_back_to_back"],
                "g7_diff": hs["games_last_7"] - as_["games_last_7"],
                "form_pts_diff": hf["form_pts"] - af["form_pts"],
                "form_reb_diff": hf["form_reb"] - af["form_reb"],
                "form_ast_diff": hf["form_ast"] - af["form_ast"],
                "form_pm_diff": hf["form_pm"] - af["form_pm"],
                "Home_Rest": hs["rest_days"],
                "Away_Rest": as_["rest_days"],
                "Home_B2B": hs["is_back_to_back"],
                "Away_B2B": as_["is_back_to_back"],
                "Home_G7": hs["games_last_7"],
                "Away_G7": as_["games_last_7"],
            }
        )
    return pd.DataFrame(rows)


def write_base_features(base: pd.DataFrame, day: str | None = None) -> str:
    os.makedirs(LIVE_DIR, exist_ok=True)
    stamp = day or nba_today_str()
    dated = os.path.join(LIVE_DIR, f"base_features_{stamp}.csv")
    latest = os.path.join(LIVE_DIR, "base_features.csv")
    base.to_csv(dated, index=False)
    base.to_csv(latest, index=False)
    return dated


def load_base_features(day: str | None = None) -> pd.DataFrame:
    candidates = []
    if day:
        candidates.append(os.path.join(LIVE_DIR, f"base_features_{day}.csv"))
    candidates.extend(
        [
            os.path.join(LIVE_DIR, "base_features.csv"),
        ]
    )
    for p in candidates:
        if os.path.exists(p):
            return pd.read_csv(p)
    raise FileNotFoundError("base_features.csv")


def score_with_injuries(
    base_rows: pd.DataFrame,
    injuries_df: pd.DataFrame,
    *,
    rosters: pd.DataFrame | None = None,
    db_path: str = DB_NAME,
    bundle: dict | None = None,
    log_unmatched: bool = False,
) -> pd.DataFrame:
    """
    Recompute absence columns from injuries_df, then score the saved model.

    Base feature columns are reused unchanged. If injuries_df matches the
    morning file, output matches the daily pipeline.
    """
    if base_rows is None or base_rows.empty:
        return pd.DataFrame()
    ensure_live_db(db_path)
    bundle = bundle or load_model_bundle()
    model = bundle["model"]
    feature_cols = bundle["feature_cols"]
    value_key = bundle["value_key"]
    calib = bundle["calibration"]
    coefs = bundle.get("coefs") or {}

    if rosters is None:
        rosters = load_live_csv("todays_rosters.csv")

    team_ids = (
        pd.concat([base_rows["HOME_TEAM_ID"], base_rows["VISITOR_TEAM_ID"]])
        .astype(int)
        .unique()
        .tolist()
    )
    injuries = injuries_for_tonight(injuries_df, team_ids, rosters)

    conn = sqlite3.connect(db_path)
    season_id = resolve_season_id(conn)
    preds = []
    unmatched_all: list[str] = []
    for _, base in base_rows.iterrows():
        home_id = int(base["HOME_TEAM_ID"])
        away_id = int(base["VISITOR_TEAM_ID"])
        home_abbr = team_abbr(home_id)
        away_abbr = team_abbr(away_id)
        home_name = base.get("Home_Team") or team_name(home_id)
        away_name = base.get("Away_Team") or team_name(away_id)
        unmatched_h: list[str] = []
        unmatched_a: list[str] = []
        hm = team_absence_deficit_for_serve(
            conn,
            season_id,
            home_id,
            home_abbr,
            rosters,
            injuries,
            10.0,
            value_key,
            unmatched_out=unmatched_h,
        )
        am = team_absence_deficit_for_serve(
            conn,
            season_id,
            away_id,
            away_abbr,
            rosters,
            injuries,
            10.0,
            value_key,
            unmatched_out=unmatched_a,
        )
        if log_unmatched and "TeamID" in getattr(injuries, "columns", []):
            for name in unmatched_h:
                print(f"  [unmatched Out] {home_abbr}: {name}")
                unmatched_all.append(f"{home_abbr}:{name}")
            for name in unmatched_a:
                print(f"  [unmatched Out] {away_abbr}: {name}")
                unmatched_all.append(f"{away_abbr}:{name}")

        deficit_diff = hm - am
        row = {c: float(base[c]) for c in BASE_FEATURE_COLS}
        row["player_deficit_diff"] = deficit_diff
        row["player_deficit_eff_diff"] = deficit_diff
        row["player_deficit_minutes_diff"] = deficit_diff
        row["missing_starter_diff"] = deficit_diff

        X = pd.DataFrame([{c: row[c] for c in feature_cols}])
        # Saved pickle is the VAL-selected estimator (raw logistic or calibrator).
        home_prob = float(model.predict_proba(X)[0, 1])
        away_prob = 1.0 - home_prob
        winner = home_name if home_prob >= away_prob else away_name
        conf = max(home_prob, away_prob)
        reason = biggest_feature_reason(row, coefs, home_name, away_name)
        preds.append(
            {
                "GAME_ID": base["GAME_ID"],
                "Home_Team": home_name,
                "Away_Team": away_name,
                "Home_Win_Prob": home_prob,
                "Away_Win_Prob": away_prob,
                "Predicted_Winner": winner,
                "Win_Probability": conf,
                "Confidence": conf,
                "Model": f"logistic_matchup_{calib}",
                "Home_Player_Deficit": hm,
                "Away_Player_Deficit": am,
                "Reason": reason,
                "Home_Rest": int(base.get("Home_Rest", 0)),
                "Away_Rest": int(base.get("Away_Rest", 0)),
                "Home_B2B": int(base.get("Home_B2B", 0)),
                "Away_B2B": int(base.get("Away_B2B", 0)),
                "Home_G7": int(base.get("Home_G7", 0)),
                "Away_G7": int(base.get("Away_G7", 0)),
                "TIP_TIME_ET": base.get("TIP_TIME_ET", ""),
                "HOME_TEAM_ID": home_id,
                "VISITOR_TEAM_ID": away_id,
            }
        )
    conn.close()
    if unmatched_all:
        print(f"  Unmatched Out names ({len(unmatched_all)}): {unmatched_all[:20]}")
    return pd.DataFrame(preds)


def _gid(val) -> str:
    s = str(val).replace(".0", "").lstrip("0")
    return s or "0"


def refresh_unstarted_predictions(
    morning_preds: pd.DataFrame,
    base_rows: pd.DataFrame,
    injuries_df: pd.DataFrame,
    *,
    now: datetime | None = None,
    rosters: pd.DataFrame | None = None,
    db_path: str = DB_NAME,
) -> pd.DataFrame:
    """Rescore only games that have not tipped. Started games keep morning rows."""
    now = now or now_et()
    scored = score_with_injuries(
        base_rows, injuries_df, rosters=rosters, db_path=db_path
    )
    scored_map = {_gid(r.GAME_ID): r for _, r in scored.iterrows()}
    base_map = {_gid(r.GAME_ID): r for _, r in base_rows.iterrows()}
    out_rows = []
    for _, morning in morning_preds.iterrows():
        gid = _gid(morning["GAME_ID"])
        base = base_map.get(gid)
        started = False
        if base is not None:
            started = game_has_started(base, now=now)
        row = morning.to_dict()
        row["Changed_Since_Morning"] = False
        row["Game_Started"] = started
        if (not started) and gid in scored_map:
            fresh = scored_map[gid]
            changed = (
                str(fresh["Predicted_Winner"]) != str(morning["Predicted_Winner"])
                or abs(float(fresh["Home_Win_Prob"]) - float(morning["Home_Win_Prob"]))
                > 1e-12
            )
            for col in (
                "Home_Win_Prob",
                "Away_Win_Prob",
                "Predicted_Winner",
                "Win_Probability",
                "Confidence",
                "Home_Player_Deficit",
                "Away_Player_Deficit",
                "Reason",
            ):
                if col in fresh.index:
                    row[col] = fresh[col]
            row["Changed_Since_Morning"] = bool(changed)
        if base is not None:
            row["TIP_TIME_ET"] = base.get("TIP_TIME_ET", row.get("TIP_TIME_ET", ""))
            row["HOME_TEAM_ID"] = int(base["HOME_TEAM_ID"])
            row["VISITOR_TEAM_ID"] = int(base["VISITOR_TEAM_ID"])
        out_rows.append(row)
    return pd.DataFrame(out_rows)


def fetch_espn_injuries_or_raise() -> pd.DataFrame:
    from nba_ml.live_sources import EspnSource

    df = EspnSource().fetch_injuries()
    if df is None:
        raise RuntimeError("ESPN injury fetch returned no dataframe")
    return df


def lock_predictions(
    *,
    now: datetime | None = None,
    injuries_df: pd.DataFrame | None = None,
    fetch_injuries: bool = True,
    history_dir: str = HISTORY_DIR,
    window_minutes: int = LOCK_WINDOW_MINUTES,
) -> tuple[int, str]:
    """
    Freeze first pre-tip snapshot for games in the lock window.

    Returns (exit_code, message). Fetch failures -> exit 1.
    """
    now = now or now_et()
    day = now.astimezone(NBA_TZ).date().isoformat()
    try:
        base = load_base_features(day)
    except FileNotFoundError:
        # Allow locking yesterday's late games still on the live slate
        try:
            base = load_base_features()
        except FileNotFoundError as exc:
            return 1, f"Missing base features: {exc}"

    if fetch_injuries:
        try:
            injuries_df = fetch_espn_injuries_or_raise()
        except Exception as exc:
            return 1, f"ESPN injury fetch failed: {exc}"
    elif injuries_df is None:
        return 1, "No injuries provided"

    os.makedirs(history_dir, exist_ok=True)
    final_path = os.path.join(history_dir, f"preds_final_{day}.csv")
    existing = pd.read_csv(final_path) if os.path.exists(final_path) else pd.DataFrame()
    locked_ids = set()
    if not existing.empty and "GAME_ID" in existing.columns:
        locked_ids = {_gid(x) for x in existing["GAME_ID"].tolist()}

    to_score = []
    for _, row in base.iterrows():
        gid = _gid(row["GAME_ID"])
        if gid in locked_ids:
            continue
        if game_has_started(row, now=now):
            continue
        if game_in_lock_window(row, now=now, window_minutes=window_minutes):
            to_score.append(row)

    if not to_score:
        return 0, "No games in lock window (or already locked)."

    scored = score_with_injuries(pd.DataFrame(to_score), injuries_df)
    if scored.empty:
        return 1, "Lock scoring produced no rows."
    scored = scored.copy()
    scored["Locked_At_ET"] = now.astimezone(NBA_TZ).isoformat()
    if existing.empty:
        out = scored
    else:
        out = pd.concat([existing, scored], ignore_index=True)
    out.to_csv(final_path, index=False)
    return 0, f"Locked {len(scored)} game(s) → {final_path}"
