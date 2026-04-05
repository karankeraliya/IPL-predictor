"""
Ball-by-Ball Feature Engineering — For the In-Play Live Match Model.
Converts deliveries.csv and matches.csv into a ball-by-ball state dataset.
Produces: data/features/in_play_features.csv
"""

import pandas as pd
import numpy as np
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FEATURES_DIR = BASE_DIR / "data" / "features"


def build_ball_by_ball_features():
    """Build the ball-by-ball feature dataset."""
    print("🚀 [In-Play Features] Starting ball-by-ball feature engineering...")

    matches_path = PROCESSED_DIR / "matches.csv"
    deliveries_path = PROCESSED_DIR / "deliveries.csv"
    impact_path = PROCESSED_DIR / "player_impact_scores.json"
    features_path = FEATURES_DIR / "match_features.csv" # Pre-match features

    if not all(p.exists() for p in [matches_path, deliveries_path, features_path]):
        raise FileNotFoundError("Missing prerequisite processed files.")

    matches = pd.read_csv(matches_path)
    deliveries = pd.read_csv(deliveries_path)
    pre_match_features = pd.read_csv(features_path)

    # Load player impacts
    impact_scores = {}
    if impact_path.exists():
        with open(impact_path, "r") as f:
            impact_scores = json.load(f)

    # 1. Sort deliveries chronologically within each match
    deliveries = deliveries.sort_values(by=["match_id", "inning", "over", "ball"]).reset_index(drop=True)

    # 2. Compute ball level metrics
    deliveries["total_runs_on_ball"] = deliveries["runs_off_bat"] + deliveries["extras"]
    deliveries["is_wicket"] = deliveries["player_dismissed"].notna().astype(int)
    
    # Is legal delivery for over counting? (Wides don't count, No-balls don't count towards balls bowled)
    # Cricsheet: wides and noballs fields. If they are > 0, it's not a legal ball for the over boundary.
    deliveries["is_legal_ball"] = ((deliveries["wides"].fillna(0) == 0) & (deliveries["noballs"].fillna(0) == 0)).astype(int)

    # Cumsums per inning
    deliveries["runs_scored_so_far"] = deliveries.groupby(["match_id", "inning"])["total_runs_on_ball"].cumsum()
    deliveries["wickets_lost_so_far"] = deliveries.groupby(["match_id", "inning"])["is_wicket"].cumsum()
    deliveries["legal_balls_bowled"] = deliveries.groupby(["match_id", "inning"])["is_legal_ball"].cumsum()

    # Derived metrics
    deliveries["balls_remaining"] = 120 - deliveries["legal_balls_bowled"]
    deliveries["current_run_rate"] = np.where(
        deliveries["legal_balls_bowled"] > 0,
        (deliveries["runs_scored_so_far"] / deliveries["legal_balls_bowled"]) * 6,
        0
    )

    # 3. Determine First Innings Targets
    # Get total score of 1st inning per match
    first_innings = deliveries[deliveries["inning"] == 1].groupby("match_id")["total_runs_on_ball"].sum().reset_index()
    first_innings = first_innings.rename(columns={"total_runs_on_ball": "target_score"})
    first_innings["target_score"] += 1  # Target is 1st innings score + 1

    deliveries = deliveries.merge(first_innings, on="match_id", how="left")

    # Required Run Rate for 2nd Innings
    deliveries["runs_required"] = np.where(
        deliveries["inning"] == 2,
        deliveries["target_score"] - deliveries["runs_scored_so_far"],
        0
    )
    # Cap negative runs required at 0 (match won)
    deliveries["runs_required"] = deliveries["runs_required"].clip(lower=0)

    deliveries["required_run_rate"] = np.where(
        (deliveries["inning"] == 2) & (deliveries["balls_remaining"] > 0),
        (deliveries["runs_required"] / deliveries["balls_remaining"]) * 6,
        0
    )

    # Ensure we only keep normal 2 innings (exclude super overs: innings 3, 4)
    deliveries = deliveries[deliveries["inning"].isin([1, 2])].copy()

    # 4. Integrate Pre-Match Baseline & Determine Winner
    # From pre_match_features we need: elo_diff, pace_advantage, and who was team1 vs team2
    pmf = pre_match_features[["match_id", "team1", "team2", "elo_diff", "pace_advantage", "winner"]].copy()
    deliveries = deliveries.merge(pmf, on="match_id", how="left")

    # Drop matches with no result
    deliveries = deliveries.dropna(subset=["winner"])

    # Determine Batting Team
    # We map toss_decision and innings
    match_toss = matches[["match_id", "toss_winner", "toss_decision"]].copy()
    deliveries = deliveries.merge(match_toss, on="match_id", how="left")

    def _get_batting_team(row):
        t1, t2 = row["team1"], row["team2"]
        tw, td = row["toss_winner"], row["toss_decision"]
        bat_first = tw if td == "bat" else (t1 if tw == t2 else t2)
        bat_second = t1 if bat_first == t2 else t2
        return bat_first if row["inning"] == 1 else bat_second

    deliveries["batting_team"] = deliveries.apply(_get_batting_team, axis=1)

    # 5. Determine Target Variable
    # 1 if Batting Team is the Winner, 0 Otherwise.  The model will predict P(Batting Team Wins)
    deliveries["target"] = (deliveries["batting_team"] == deliveries["winner"]).astype(int)

    # Adjust Elo Diff Relative to Batting Team
    # Pre-match elo_diff is team1_elo - team2_elo.
    # If batting team == team1: diff remains. If batting team == team2: diff is inverted.
    deliveries["batting_team_elo_diff"] = np.where(
        deliveries["batting_team"] == deliveries["team1"],
        deliveries["elo_diff"],
        -deliveries["elo_diff"]
    )

    # 6. Player Impact Lookup
    def get_impact(name, role):
        s = impact_scores.get(name, {})
        if role == "bat":
            return s.get("bat_impact", 30)
        return s.get("bowl_impact", 30)
    
    deliveries["striker_impact"] = deliveries["batter"].apply(lambda x: get_impact(x, "bat"))
    deliveries["non_striker_impact"] = deliveries["non_striker"].apply(lambda x: get_impact(x, "bat"))
    deliveries["bowler_impact"] = deliveries["bowler"].apply(lambda x: get_impact(x, "bowl"))

    # Cleanup and Select Features
    feature_cols = [
        "match_id", "inning", "over", "ball", "legal_balls_bowled",
        "runs_scored_so_far", "wickets_lost_so_far", "balls_remaining",
        "current_run_rate", "required_run_rate", "target_score", "runs_required",
        "striker_impact", "non_striker_impact", "bowler_impact",
        "batting_team_elo_diff", "pace_advantage",
        "target"
    ]

    final_df = deliveries[feature_cols].copy()
    final_df["pace_advantage"] = final_df["pace_advantage"].fillna(0)

    # Cap infinity in run rates (if division by zero occurred somehow)
    final_df.replace([np.inf, -np.inf], 0, inplace=True)
    
    # Drop NAs
    final_df = final_df.dropna()

    out_path = FEATURES_DIR / "in_play_features.csv"
    final_df.to_csv(out_path, index=False)
    
    print(f"✅ [In-Play Features] Extracted {len(final_df):,} deliveries")
    print(f"✅ Saved to: {out_path}")
    return final_df

if __name__ == "__main__":
    build_ball_by_ball_features()
