"""
Build Features — Assembles all engineered features into a single ML-ready CSV.
Merges: Elo ratings + Venue stats + Team player aggregates + Toss info + Career stats
Output: data/features/match_features.csv
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FEATURES_DIR = BASE_DIR / "data" / "features"


def load_career_stats_mapping() -> dict:
    """Load the fuzzy-matched player_stats_lookup.json → {cricsheet: kaggle}"""
    lookup_path = PROCESSED_DIR / "player_stats_lookup.json"
    if not lookup_path.exists():
        print("[Features] WARNING: player_stats_lookup.json not found, skipping career stats")
        return {}
    with open(lookup_path, "r") as f:
        data = json.load(f)
    return data.get("lookup", {})


def build_career_aggregates(matches_csv: Path, deliveries_csv: Path,
                            lookup: dict) -> pd.DataFrame:
    """
    For each match, compute team-level career stat aggregates from 
    cricket_data_2026.csv using the player lookup mapping.
    """
    career_csv = RAW_DIR / "cricket_data_2026.csv"
    if not career_csv.exists():
        print("[Features] WARNING: cricket_data_2026.csv not found")
        return pd.DataFrame()

    career = pd.read_csv(career_csv)
    matches = pd.read_csv(matches_csv)
    deliveries = pd.read_csv(deliveries_csv)

    # Get latest stats per player (most recent year)
    career = career.sort_values(["Player_Name", "Year"], ascending=[True, False])
    latest_career = career.groupby("Player_Name").first().reset_index()

    def _safe_float(val, default=0.0):
        """Safely convert a value to float, returning default on failure."""
        try:
            result = float(val)
            return result if not np.isnan(result) else default
        except (ValueError, TypeError):
            return default

    # Build kaggle name → stats
    career_stats = {}
    for _, row in latest_career.iterrows():
        career_stats[row["Player_Name"]] = {
            "career_bat_avg": _safe_float(row.get("Batting_Average", 0)),
            "career_sr": _safe_float(row.get("Batting_Strike_Rate", 0)),
            "career_bowl_avg": _safe_float(row.get("Bowling_Average", 0)),
            "career_economy": _safe_float(row.get("Economy_Rate", 0)),
        }

    # For each match & team, aggregate career stats of the playing XI
    records = []
    for match_id in matches["match_id"].unique():
        match_del = deliveries[deliveries["match_id"] == match_id]
        match_info = matches[matches["match_id"] == match_id].iloc[0]

        for team_col in ["team1", "team2"]:
            team = match_info[team_col]
            # All players who played for this team (batted or bowled)
            team_players = set()
            team_players.update(match_del["batter"].dropna().unique())
            team_players.update(match_del["bowler"].dropna().unique())
            team_players.update(match_del["non_striker"].dropna().unique())

            bat_avgs, srs, bowl_avgs, econs = [], [], [], []
            for player in team_players:
                kaggle_name = lookup.get(player, player)
                stats = career_stats.get(kaggle_name, None)
                if stats:
                    if stats["career_bat_avg"] > 0:
                        bat_avgs.append(stats["career_bat_avg"])
                    if stats["career_sr"] > 0:
                        srs.append(stats["career_sr"])
                    if stats["career_bowl_avg"] > 0:
                        bowl_avgs.append(stats["career_bowl_avg"])
                    if stats["career_economy"] > 0:
                        econs.append(stats["career_economy"])

            records.append({
                "match_id": match_id,
                "team": team,
                "team_avg_bat_avg": round(np.mean(bat_avgs), 2) if bat_avgs else 0,
                "team_avg_sr": round(np.mean(srs), 2) if srs else 0,
                "team_avg_bowl_avg": round(np.mean(bowl_avgs), 2) if bowl_avgs else 0,
                "team_avg_economy": round(np.mean(econs), 2) if econs else 0,
            })

    return pd.DataFrame(records)


def build_match_features() -> pd.DataFrame:
    """
    Master feature builder. Merges all components into match_features.csv.
    Target: team1 wins → 1, team2 wins → 0
    """
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)

    matches_csv = PROCESSED_DIR / "matches.csv"
    deliveries_csv = PROCESSED_DIR / "deliveries.csv"
    matches = pd.read_csv(matches_csv)

    # --- 1. Elo ---
    elo_path = PROCESSED_DIR / "match_elo.csv"
    if elo_path.exists():
        elo = pd.read_csv(elo_path)[["match_id", "team1_elo", "team2_elo", "elo_diff"]]
        matches = matches.merge(elo, on="match_id", how="left")
    else:
        matches["team1_elo"] = 1500
        matches["team2_elo"] = 1500
        matches["elo_diff"] = 0

    # --- 2. Venue stats ---
    venue_path = PROCESSED_DIR / "venue_stats.csv"
    if venue_path.exists():
        venue = pd.read_csv(venue_path)
        matches = matches.merge(venue, on="venue", how="left")
    else:
        matches["avg_first_inn_score"] = 0
        matches["win_ratio_bat_first"] = 0.5
        matches["win_ratio_bowl_first"] = 0.5

    # --- 3. Team player aggregates (phase stats) ---
    agg_path = PROCESSED_DIR / "team_player_aggregates.csv"
    if agg_path.exists():
        agg = pd.read_csv(agg_path)
        # Pivot: team1 stats and team2 stats
        for prefix, team_col in [("t1", "team1"), ("t2", "team2")]:
            team_agg = agg.copy()
            team_agg = team_agg.rename(columns={
                "avg_powerplay_sr": f"{prefix}_pp_sr",
                "avg_middle_sr": f"{prefix}_mid_sr",
                "avg_death_sr": f"{prefix}_death_sr",
                "avg_powerplay_econ": f"{prefix}_pp_econ",
                "avg_middle_econ": f"{prefix}_mid_econ",
                "avg_death_econ": f"{prefix}_death_econ",
            })
            merge_cols = ["match_id"] + [c for c in team_agg.columns if c.startswith(prefix)]
            # Match on match_id + team name
            team_agg["_merge_team"] = team_agg["team"]
            matches["_merge_team"] = matches[team_col]
            matches = matches.merge(
                team_agg[["match_id", "_merge_team"] + [c for c in team_agg.columns if c.startswith(prefix)]],
                on=["match_id", "_merge_team"],
                how="left",
            )
            matches.drop(columns=["_merge_team"], inplace=True, errors="ignore")

    # --- 4. Career stat aggregates ---
    lookup = load_career_stats_mapping()
    if lookup:
        career_agg = build_career_aggregates(matches_csv, deliveries_csv, lookup)
        if not career_agg.empty:
            for prefix, team_col in [("t1", "team1"), ("t2", "team2")]:
                ca = career_agg.copy()
                ca = ca.rename(columns={
                    "team_avg_bat_avg": f"{prefix}_career_bat_avg",
                    "team_avg_sr": f"{prefix}_career_sr",
                    "team_avg_bowl_avg": f"{prefix}_career_bowl_avg",
                    "team_avg_economy": f"{prefix}_career_economy",
                })
                ca["_merge_team"] = ca["team"]
                matches["_merge_team"] = matches[team_col]
                matches = matches.merge(
                    ca[["match_id", "_merge_team"] + [c for c in ca.columns if c.startswith(prefix)]],
                    on=["match_id", "_merge_team"],
                    how="left",
                )
                matches.drop(columns=["_merge_team"], inplace=True, errors="ignore")

    # --- 5. Head-to-head records ---
    h2h_path = PROCESSED_DIR / "h2h_records.csv"
    if h2h_path.exists():
        h2h = pd.read_csv(h2h_path)
        matches = matches.merge(h2h, on="match_id", how="left")
    else:
        matches["h2h_t1_win_ratio"] = 0.5
        matches["h2h_matches"] = 0
        matches["h2h_dominance"] = 0

    # --- 6. Recent form ---
    form_path = PROCESSED_DIR / "recent_form.csv"
    if form_path.exists():
        form = pd.read_csv(form_path)
        matches = matches.merge(form, on="match_id", how="left")

    # --- 7. Pitch profile ---
    pitch_path = PROCESSED_DIR / "venue_pitch_profile.csv"
    if pitch_path.exists():
        pitch = pd.read_csv(pitch_path)[["venue", "pace_advantage", "avg_match_score"]]
        pitch = pitch.rename(columns={"avg_match_score": "venue_avg_total"})
        matches = matches.merge(pitch, on="venue", how="left")

    # --- 8. Toss features ---
    matches["toss_winner_is_team1"] = (matches["toss_winner"] == matches["team1"]).astype(int)
    matches["toss_bat"] = (matches["toss_decision"] == "bat").astype(int)

    # --- 9. Target variable ---
    matches["target"] = (matches["winner"] == matches["team1"]).astype(int)

    # Drop rows without a result
    matches = matches.dropna(subset=["winner"])

    # Select final feature columns
    feature_cols = [
        "match_id", "season", "date", "venue", "team1", "team2", "winner",
        # Elo
        "team1_elo", "team2_elo", "elo_diff",
        # Venue
        "avg_first_inn_score", "win_ratio_bat_first", "win_ratio_bowl_first",
        # H2H
        "h2h_t1_win_ratio", "h2h_matches", "h2h_dominance",
        # Pitch
        "pace_advantage", "venue_avg_total",
        # Toss
        "toss_winner_is_team1", "toss_bat",
        # Target
        "target",
    ]

    # Add phase stats if available
    phase_cols = [c for c in matches.columns if c.startswith(("t1_", "t2_"))]
    feature_cols.extend(phase_cols)

    # Keep only existing columns
    feature_cols = [c for c in feature_cols if c in matches.columns]
    final = matches[feature_cols].copy()

    # Fill NaN features with 0
    numeric_cols = final.select_dtypes(include=[np.number]).columns
    final[numeric_cols] = final[numeric_cols].fillna(0)

    out_path = FEATURES_DIR / "match_features.csv"
    final.to_csv(out_path, index=False)

    print(f"[Features] Final feature set: {final.shape[0]} matches × {final.shape[1]} columns")
    print(f"[Features] Saved to {out_path}")
    print(f"[Features] Feature columns: {list(final.columns)}")

    return final


if __name__ == "__main__":
    build_match_features()
