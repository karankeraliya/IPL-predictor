"""
Pitch Model — Feature Engineering
Classifies venues as pace-friendly, spin-friendly, or batting-friendly
based on historical dismissal and scoring patterns.
"""

import pandas as pd
import numpy as np
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"

# Common pace/spin dismissal types
PACE_DISMISSALS = {"bowled", "caught", "lbw", "caught and bowled", "hit wicket"}
SPIN_DISMISSALS = {"bowled", "caught", "lbw", "stumped", "caught and bowled"}


def classify_venues(matches_csv: Path = None,
                    deliveries_csv: Path = None) -> pd.DataFrame:
    """
    Analyze each venue's historical data to build a pitch profile:
      - avg_score: average total score (both innings)
      - pace_wicket_pct: % of wickets from pace-like overs (0-5, 16-19)
      - spin_wicket_pct: % of wickets from spin-like overs (6-15)
      - pitch_type: 'pace_friendly' / 'spin_friendly' / 'batting_friendly'
      - pace_advantage: numeric score [-1, 1] (positive = pace-friendly)
    """
    if matches_csv is None:
        matches_csv = PROCESSED_DIR / "matches.csv"
    if deliveries_csv is None:
        deliveries_csv = PROCESSED_DIR / "deliveries.csv"

    matches = pd.read_csv(matches_csv)
    deliveries = pd.read_csv(deliveries_csv)

    # Merge venue info into deliveries
    deliveries = deliveries.merge(matches[["match_id", "venue"]], on="match_id", how="left")

    # Total runs per match per venue
    deliveries["total_runs"] = deliveries["runs_off_bat"] + deliveries["extras"]
    match_scores = deliveries.groupby(["match_id", "venue"])["total_runs"].sum().reset_index()
    venue_avg_score = match_scores.groupby("venue")["total_runs"].mean().reset_index()
    venue_avg_score.columns = ["venue", "avg_match_score"]

    # Wicket analysis by phase (proxy for pace vs spin)
    # Pace overs: 0-5 (powerplay) and 16-19 (death) — predominantly pace bowlers
    # Spin overs: 6-15 (middle) — predominantly spin bowlers
    wickets = deliveries[deliveries["player_dismissed"].notna()].copy()
    wickets["is_pace_phase"] = wickets["over"].apply(lambda o: o <= 5 or o >= 16)
    wickets["is_spin_phase"] = wickets["over"].apply(lambda o: 6 <= o <= 15)

    venue_wickets = wickets.groupby("venue").agg(
        total_wickets=("player_dismissed", "count"),
        pace_phase_wickets=("is_pace_phase", "sum"),
        spin_phase_wickets=("is_spin_phase", "sum"),
    ).reset_index()

    venue_wickets["pace_wicket_pct"] = (
        venue_wickets["pace_phase_wickets"] / venue_wickets["total_wickets"]
    ).round(4)
    venue_wickets["spin_wicket_pct"] = (
        venue_wickets["spin_phase_wickets"] / venue_wickets["total_wickets"]
    ).round(4)

    # Merge
    pitch_profile = venue_avg_score.merge(venue_wickets, on="venue", how="left")

    # Classify pitch type
    def _classify(row):
        avg = row.get("avg_match_score", 300)
        pace_pct = row.get("pace_wicket_pct", 0.5)
        spin_pct = row.get("spin_wicket_pct", 0.5)

        if avg > 340:  # ~170 per innings
            return "batting_friendly"
        elif pace_pct > 0.6:
            return "pace_friendly"
        elif spin_pct > 0.55:
            return "spin_friendly"
        else:
            return "balanced"

    pitch_profile["pitch_type"] = pitch_profile.apply(_classify, axis=1)
    pitch_profile["pace_advantage"] = (
        pitch_profile["pace_wicket_pct"] - pitch_profile["spin_wicket_pct"]
    ).round(4)
    pitch_profile["avg_match_score"] = pitch_profile["avg_match_score"].round(2)

    out_path = PROCESSED_DIR / "venue_pitch_profile.csv"
    pitch_profile.to_csv(out_path, index=False)

    # Summary
    type_counts = pitch_profile["pitch_type"].value_counts()
    print(f"[Pitch] Classified {len(pitch_profile)} venues:")
    for ptype, count in type_counts.items():
        print(f"       {ptype}: {count}")
    print(f"[Pitch] Saved → {out_path}")

    return pitch_profile


if __name__ == "__main__":
    classify_venues()
