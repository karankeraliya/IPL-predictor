"""
Player Match-ups — Feature Engineering
Calculates:
  A) Batter vs bowling type performance
  B) Phase strength — strike rate in Powerplay (0-5), Middle (6-15), Death (16-19)
Aggregates to team-level averages.
"""

import pandas as pd
import numpy as np
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def _classify_phase(over: int) -> str:
    """Classify the over number into a match phase."""
    if over <= 5:
        return "powerplay"
    elif over <= 15:
        return "middle"
    else:
        return "death"


def calculate_phase_stats(deliveries_csv: Path = None) -> pd.DataFrame:
    """
    Calculate batter strike rate by phase (Powerplay / Middle / Death).
    Returns DataFrame: batter, phase, balls_faced, runs_scored, strike_rate
    """
    if deliveries_csv is None:
        deliveries_csv = PROCESSED_DIR / "deliveries.csv"

    df = pd.read_csv(deliveries_csv)

    # Exclude wides from balls faced (wides don't count as a ball for batter)
    df["is_legal_ball"] = ((df["wides"] == 0) | (df["wides"].isna())).astype(int)
    df["phase"] = df["over"].apply(_classify_phase)

    phase_stats = df.groupby(["batter", "phase"]).agg(
        balls_faced=("is_legal_ball", "sum"),
        runs_scored=("runs_off_bat", "sum"),
    ).reset_index()

    # Minimum 10 balls to compute SR
    phase_stats = phase_stats[phase_stats["balls_faced"] >= 10].copy()
    phase_stats["strike_rate"] = (
        phase_stats["runs_scored"] / phase_stats["balls_faced"] * 100
    ).round(2)

    return phase_stats


def calculate_bowler_economy(deliveries_csv: Path = None) -> pd.DataFrame:
    """
    Calculate bowler economy and strike rate by phase.
    Returns DataFrame: bowler, phase, balls_bowled, runs_conceded, wickets, economy, bowling_sr
    """
    if deliveries_csv is None:
        deliveries_csv = PROCESSED_DIR / "deliveries.csv"

    df = pd.read_csv(deliveries_csv)
    df["phase"] = df["over"].apply(_classify_phase)
    df["total_runs"] = df["runs_off_bat"] + df["extras"]
    df["is_wicket"] = df["player_dismissed"].notna().astype(int)

    bowler_stats = df.groupby(["bowler", "phase"]).agg(
        balls_bowled=("bowler", "count"),
        runs_conceded=("total_runs", "sum"),
        wickets=("is_wicket", "sum"),
    ).reset_index()

    bowler_stats = bowler_stats[bowler_stats["balls_bowled"] >= 12].copy()
    bowler_stats["economy"] = (
        bowler_stats["runs_conceded"] / (bowler_stats["balls_bowled"] / 6)
    ).round(2)
    bowler_stats["bowling_sr"] = np.where(
        bowler_stats["wickets"] > 0,
        (bowler_stats["balls_bowled"] / bowler_stats["wickets"]).round(2),
        999.0,
    )

    return bowler_stats


def aggregate_team_player_stats(matches_csv: Path = None,
                                 deliveries_csv: Path = None) -> pd.DataFrame:
    """
    For each match, aggregate the playing XI's batting and bowling
    strength into team-level features.

    Returns DataFrame with per-match team aggregates:
        match_id, team, avg_powerplay_sr, avg_middle_sr, avg_death_sr,
        avg_powerplay_econ, avg_middle_econ, avg_death_econ
    """
    if matches_csv is None:
        matches_csv = PROCESSED_DIR / "matches.csv"
    if deliveries_csv is None:
        deliveries_csv = PROCESSED_DIR / "deliveries.csv"

    deliveries = pd.read_csv(deliveries_csv)
    matches = pd.read_csv(matches_csv)

    # Pre-compute career-level phase stats for batters and bowlers
    phase_bat = calculate_phase_stats(deliveries_csv)
    phase_bowl = calculate_bowler_economy(deliveries_csv)

    # Build a mapping: batter → {phase: strike_rate}
    bat_sr = phase_bat.pivot_table(
        index="batter", columns="phase", values="strike_rate"
    ).to_dict("index")

    # Build a mapping: bowler → {phase: economy}
    bowl_econ = phase_bowl.pivot_table(
        index="bowler", columns="phase", values="economy"
    ).to_dict("index")

    # For each match, identify the playing XI from deliveries
    records = []
    for match_id in matches["match_id"].unique():
        match_del = deliveries[deliveries["match_id"] == match_id]
        match_info = matches[matches["match_id"] == match_id].iloc[0]

        for team_col in ["team1", "team2"]:
            team = match_info[team_col]

            # Batters who played for this team: batters in innings where
            # the team was batting
            team_batters = set()
            team_bowlers = set()

            for inn_num in [1, 2]:
                inn_data = match_del[match_del["inning"] == inn_num]
                if inn_data.empty:
                    continue
                # Determine batting team for this inning
                # Inning 1 batters belong to one team, inning 2 to the other
                batting_team = match_info["team1"] if inn_num == 1 else match_info["team2"]
                # Adjust for toss
                if match_info["toss_decision"] == "field" and match_info["toss_winner"] == match_info["team1"]:
                    batting_team = match_info["team2"] if inn_num == 1 else match_info["team1"]
                elif match_info["toss_decision"] == "bat" and match_info["toss_winner"] == match_info["team2"]:
                    batting_team = match_info["team2"] if inn_num == 1 else match_info["team1"]

                if batting_team == team:
                    team_batters.update(inn_data["batter"].dropna().unique())
                else:
                    team_bowlers.update(inn_data["bowler"].dropna().unique())

            # Aggregate batting SR by phase
            phases = ["powerplay", "middle", "death"]
            avg_sr = {}
            for phase in phases:
                srs = [bat_sr.get(b, {}).get(phase, np.nan) for b in team_batters]
                srs = [s for s in srs if not np.isnan(s)]
                avg_sr[phase] = round(np.mean(srs), 2) if srs else 0.0

            # Aggregate bowling economy by phase
            avg_econ = {}
            for phase in phases:
                econs = [bowl_econ.get(b, {}).get(phase, np.nan) for b in team_bowlers]
                econs = [e for e in econs if not np.isnan(e)]
                avg_econ[phase] = round(np.mean(econs), 2) if econs else 0.0

            records.append({
                "match_id": match_id,
                "team": team,
                "avg_powerplay_sr": avg_sr.get("powerplay", 0),
                "avg_middle_sr": avg_sr.get("middle", 0),
                "avg_death_sr": avg_sr.get("death", 0),
                "avg_powerplay_econ": avg_econ.get("powerplay", 0),
                "avg_middle_econ": avg_econ.get("middle", 0),
                "avg_death_econ": avg_econ.get("death", 0),
            })

    team_agg = pd.DataFrame(records)
    out_path = PROCESSED_DIR / "team_player_aggregates.csv"
    team_agg.to_csv(out_path, index=False)
    print(f"[Matchups] Team aggregates for {len(team_agg)} team-match rows → {out_path}")
    return team_agg


if __name__ == "__main__":
    aggregate_team_player_stats()
