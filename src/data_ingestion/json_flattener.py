"""
JSON Flattener — Phase 1 of Data Ingestion
Converts 1,175+ Cricsheet JSON match files into two structured CSVs:
  1. matches.csv   — match-level metadata
  2. deliveries.csv — ball-by-ball delivery records
"""

import json
import os
import pandas as pd
from pathlib import Path
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent.parent.parent          # ipl_prediction_engine/
RAW_JSON_DIR = BASE_DIR / "data" / "raw" / "ipl_json"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def parse_match_info(data: dict, match_id: str) -> dict:
    """Extract match-level information from a single JSON file."""
    info = data.get("info", {})

    # Outcome
    outcome = info.get("outcome", {})
    winner = outcome.get("winner", None)
    by = outcome.get("by", {})
    win_by_runs = by.get("runs", 0) if "runs" in by else 0
    win_by_wickets = by.get("wickets", 0) if "wickets" in by else 0

    # Toss
    toss = info.get("toss", {})

    # Teams
    teams = info.get("teams", [None, None])

    # Date — take first date
    dates = info.get("dates", [None])

    return {
        "match_id": match_id,
        "season": info.get("season", None),
        "date": dates[0] if dates else None,
        "venue": info.get("venue", None),
        "city": info.get("city", None),
        "team1": teams[0] if len(teams) > 0 else None,
        "team2": teams[1] if len(teams) > 1 else None,
        "toss_winner": toss.get("winner", None),
        "toss_decision": toss.get("decision", None),
        "winner": winner,
        "win_by_runs": win_by_runs,
        "win_by_wickets": win_by_wickets,
    }


def parse_deliveries(data: dict, match_id: str) -> list[dict]:
    """Flatten innings → overs → deliveries into a list of row dicts."""
    rows = []
    innings_list = data.get("innings", [])

    for inning_idx, inning in enumerate(innings_list, start=1):
        overs = inning.get("overs", [])
        for over_obj in overs:
            over_num = over_obj.get("over", 0)
            deliveries = over_obj.get("deliveries", [])
            ball_num = 0
            for delivery in deliveries:
                ball_num += 1
                runs = delivery.get("runs", {})
                extras = delivery.get("extras", {})

                # Wicket info
                wickets = delivery.get("wickets", [])
                player_dismissed = None
                dismissal_kind = None
                if wickets:
                    first_wkt = wickets[0]
                    player_dismissed = first_wkt.get("player_out", None)
                    dismissal_kind = first_wkt.get("kind", None)

                rows.append({
                    "match_id": match_id,
                    "inning": inning_idx,
                    "over": over_num,
                    "ball": ball_num,
                    "batter": delivery.get("batter", None),
                    "bowler": delivery.get("bowler", None),
                    "non_striker": delivery.get("non_striker", None),
                    "runs_off_bat": runs.get("batter", 0),
                    "extras": runs.get("extras", 0),
                    "wides": extras.get("wides", 0),
                    "noballs": extras.get("noballs", 0),
                    "player_dismissed": player_dismissed,
                    "dismissal_kind": dismissal_kind,
                })
    return rows


def flatten_all_json(json_dir: Path = RAW_JSON_DIR,
                     output_dir: Path = PROCESSED_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Parse every JSON file in *json_dir* and write two CSVs to *output_dir*.
    Returns (matches_df, deliveries_df).
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    json_files = sorted(json_dir.glob("*.json"))
    # Exclude README or non-match files
    json_files = [f for f in json_files if f.stem.isdigit()]

    print(f"[Flattener] Found {len(json_files)} match JSON files.")

    match_rows = []
    delivery_rows = []

    for fpath in tqdm(json_files, desc="Flattening JSON"):
        match_id = fpath.stem
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        match_rows.append(parse_match_info(data, match_id))
        delivery_rows.extend(parse_deliveries(data, match_id))

    matches_df = pd.DataFrame(match_rows)
    deliveries_df = pd.DataFrame(delivery_rows)

    # Save
    matches_path = output_dir / "matches.csv"
    deliveries_path = output_dir / "deliveries.csv"
    matches_df.to_csv(matches_path, index=False)
    deliveries_df.to_csv(deliveries_path, index=False)

    print(f"[Flattener] matches.csv   → {len(matches_df):,} rows saved to {matches_path}")
    print(f"[Flattener] deliveries.csv → {len(deliveries_df):,} rows saved to {deliveries_path}")
    return matches_df, deliveries_df


# ---------------------------------------------------------------------------
# Standalone execution
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    flatten_all_json()
