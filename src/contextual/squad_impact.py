"""
Squad Impact — Computes player impact scores and team strength adjustments
based on the specific playing XI provided for an upcoming match.
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RAW_DIR = BASE_DIR / "data" / "raw"


def build_player_impact_scores(deliveries_csv: Path = None) -> dict:
    """
    Compute an impact score for every player based on historical data.
    Impact = weighted combination of batting SR, bowling economy, and consistency.
    Returns: {player_name: impact_score}
    """
    if deliveries_csv is None:
        deliveries_csv = PROCESSED_DIR / "deliveries.csv"

    df = pd.read_csv(deliveries_csv)
    df["is_legal"] = ((df["wides"] == 0) | df["wides"].isna()).astype(int)

    # --- Batting impact ---
    bat_stats = df.groupby("batter").agg(
        balls_faced=("is_legal", "sum"),
        runs=("runs_off_bat", "sum"),
        matches=("match_id", "nunique"),
    ).reset_index()
    bat_stats = bat_stats[bat_stats["balls_faced"] >= 30]
    bat_stats["bat_sr"] = bat_stats["runs"] / bat_stats["balls_faced"] * 100
    bat_stats["runs_per_match"] = bat_stats["runs"] / bat_stats["matches"]
    # Normalize to 0-100
    bat_stats["bat_impact"] = (
        bat_stats["bat_sr"].clip(0, 200) / 200 * 50 +
        bat_stats["runs_per_match"].clip(0, 50) / 50 * 50
    ).round(2)

    # --- Bowling impact ---
    df["is_wicket"] = df["player_dismissed"].notna().astype(int)
    df["total_runs"] = df["runs_off_bat"] + df["extras"]
    bowl_stats = df.groupby("bowler").agg(
        balls_bowled=("bowler", "count"),
        runs_conceded=("total_runs", "sum"),
        wickets=("is_wicket", "sum"),
        matches=("match_id", "nunique"),
    ).reset_index()
    bowl_stats = bowl_stats[bowl_stats["balls_bowled"] >= 30]
    bowl_stats["economy"] = bowl_stats["runs_conceded"] / (bowl_stats["balls_bowled"] / 6)
    bowl_stats["wickets_per_match"] = bowl_stats["wickets"] / bowl_stats["matches"]
    # Lower economy is better, higher wickets is better
    bowl_stats["bowl_impact"] = (
        (1 - bowl_stats["economy"].clip(4, 12) / 12) * 50 +
        bowl_stats["wickets_per_match"].clip(0, 3) / 3 * 50
    ).round(2)

    # --- Combine ---
    impact_scores = {}

    for _, row in bat_stats.iterrows():
        name = row["batter"]
        impact_scores[name] = {"bat_impact": row["bat_impact"], "bowl_impact": 0}

    for _, row in bowl_stats.iterrows():
        name = row["bowler"]
        if name in impact_scores:
            impact_scores[name]["bowl_impact"] = row["bowl_impact"]
        else:
            impact_scores[name] = {"bat_impact": 0, "bowl_impact": row["bowl_impact"]}

    # Total impact = max(bat, bowl) + 0.3 * min(bat, bowl) (reward all-rounders)
    for name, scores in impact_scores.items():
        bat = scores["bat_impact"]
        bowl = scores["bowl_impact"]
        scores["total_impact"] = round(max(bat, bowl) + 0.3 * min(bat, bowl), 2)
        scores["role"] = "allrounder" if bat > 20 and bowl > 20 else (
            "batter" if bat > bowl else "bowler"
        )

    # Save
    out_path = PROCESSED_DIR / "player_impact_scores.json"
    with open(out_path, "w") as f:
        json.dump(impact_scores, f, indent=2)
    print(f"[Impact] Computed impact for {len(impact_scores)} players → {out_path}")

    return impact_scores


def compute_team_strength(playing_xi: list[str],
                          impact_scores: dict = None) -> dict:
    """
    Compute team strength from a specific playing XI.
    Returns: {total_strength, avg_bat_impact, avg_bowl_impact, star_count}
    """
    if impact_scores is None:
        score_path = PROCESSED_DIR / "player_impact_scores.json"
        if score_path.exists():
            with open(score_path, "r") as f:
                impact_scores = json.load(f)
        else:
            print("[Impact] No impact scores found. Run build_player_impact_scores() first.")
            return {"total_strength": 50, "avg_bat_impact": 50, "avg_bowl_impact": 50}

    bat_impacts = []
    bowl_impacts = []
    total_impacts = []
    missing = []

    for player in playing_xi:
        # Try exact match first, then fuzzy
        scores = impact_scores.get(player, None)
        if scores is None:
            # Try partial match
            for known_name, s in impact_scores.items():
                if player.lower() in known_name.lower() or known_name.lower() in player.lower():
                    scores = s
                    break

        if scores:
            bat_impacts.append(scores.get("bat_impact", 0))
            bowl_impacts.append(scores.get("bowl_impact", 0))
            total_impacts.append(scores.get("total_impact", 0))
        else:
            missing.append(player)
            total_impacts.append(30)  # Default for unknown player

    if missing:
        print(f"[Impact] Unknown players (using default score): {missing}")

    return {
        "total_strength": round(np.mean(total_impacts), 2) if total_impacts else 50,
        "avg_bat_impact": round(np.mean(bat_impacts), 2) if bat_impacts else 50,
        "avg_bowl_impact": round(np.mean(bowl_impacts), 2) if bowl_impacts else 50,
        "star_count": sum(1 for t in total_impacts if t > 60),  # High-impact players
        "xi_size": len(playing_xi),
        "known_players": len(playing_xi) - len(missing),
    }


if __name__ == "__main__":
    scores = build_player_impact_scores()
    # Demo
    demo_xi = ["V Kohli", "AB de Villiers", "JJ Bumrah", "RA Jadeja", "MS Dhoni"]
    print(f"\nDemo team strength: {compute_team_strength(demo_xi, scores)}")
