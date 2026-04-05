"""
Venue Stats — Feature Engineering
Calculate per-venue statistics:
  - Average first-innings score
  - Win ratio batting first vs bowling first (Dew Factor proxy)
"""

import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def calculate_venue_stats(matches_csv: Path = None,
                          deliveries_csv: Path = None) -> pd.DataFrame:
    """
    Compute venue-level features and save to venue_stats.csv.
    Returns DataFrame with venue-level stats.
    """
    if matches_csv is None:
        matches_csv = PROCESSED_DIR / "matches.csv"
    if deliveries_csv is None:
        deliveries_csv = PROCESSED_DIR / "deliveries.csv"

    matches = pd.read_csv(matches_csv)
    deliveries = pd.read_csv(deliveries_csv)

    # --- Average first-innings score per venue ---
    first_inn = deliveries[deliveries["inning"] == 1].copy()
    first_inn["total_runs"] = first_inn["runs_off_bat"] + first_inn["extras"]
    first_inn_totals = first_inn.groupby("match_id")["total_runs"].sum().reset_index()
    first_inn_totals.columns = ["match_id", "first_inn_score"]

    merged = matches.merge(first_inn_totals, on="match_id", how="left")

    venue_avg = merged.groupby("venue").agg(
        matches_played=("match_id", "count"),
        avg_first_inn_score=("first_inn_score", "mean"),
    ).reset_index()

    # --- Bat-first vs bowl-first win ratios ---
    # Determine who batted first (team listed as batting in inning 1)
    inning1_teams = deliveries[deliveries["inning"] == 1].groupby("match_id").first().reset_index()
    # We need to figure out which team batted first from the deliveries
    # The team is not directly in deliveries, so we'll use matches + toss

    matches["bat_first"] = matches.apply(
        lambda r: r["team1"] if (
            (r["toss_winner"] == r["team1"] and r["toss_decision"] == "bat") or
            (r["toss_winner"] == r["team2"] and r["toss_decision"] == "field")
        ) else r["team2"],
        axis=1,
    )

    matches["bat_first_won"] = (matches["winner"] == matches["bat_first"]).astype(int)

    venue_win = matches.groupby("venue").agg(
        bat_first_wins=("bat_first_won", "sum"),
        total_decided=("bat_first_won", "count"),
    ).reset_index()

    venue_win["win_ratio_bat_first"] = (
        venue_win["bat_first_wins"] / venue_win["total_decided"]
    ).round(4)
    venue_win["win_ratio_bowl_first"] = (
        1 - venue_win["win_ratio_bat_first"]
    ).round(4)

    # Merge
    venue_stats = venue_avg.merge(
        venue_win[["venue", "win_ratio_bat_first", "win_ratio_bowl_first"]],
        on="venue", how="left",
    )
    venue_stats["avg_first_inn_score"] = venue_stats["avg_first_inn_score"].round(2)

    # Save
    out_path = PROCESSED_DIR / "venue_stats.csv"
    venue_stats.to_csv(out_path, index=False)
    print(f"[Venue] Computed stats for {len(venue_stats)} venues → {out_path}")

    return venue_stats


if __name__ == "__main__":
    calculate_venue_stats()
