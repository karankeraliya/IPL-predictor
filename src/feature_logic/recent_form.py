"""
Recent Form & Momentum — Feature Engineering
Rolling last-5-match stats and win/loss streaks per team.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from collections import defaultdict


BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def calculate_recent_form(matches_csv: Path = None,
                          deliveries_csv: Path = None,
                          window: int = 5) -> pd.DataFrame:
    """
    For each match, compute team-level recent form (looking back *window* matches):
      - form_win_pct: win % in last N matches
      - form_avg_score: average total score in last N matches
      - streak: current win (+) or loss (-) streak length
    """
    if matches_csv is None:
        matches_csv = PROCESSED_DIR / "matches.csv"
    if deliveries_csv is None:
        deliveries_csv = PROCESSED_DIR / "deliveries.csv"

    matches = pd.read_csv(matches_csv)
    matches["date"] = pd.to_datetime(matches["date"], errors="coerce")
    matches = matches.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    deliveries = pd.read_csv(deliveries_csv)

    # Pre-compute each team's total score per match
    deliveries["total_runs"] = deliveries["runs_off_bat"] + deliveries["extras"]
    match_team_scores = deliveries.groupby(["match_id", "inning"])["total_runs"].sum().reset_index()

    # Map inning 1 → batting team (team1 or team2 based on toss)
    team_scores = {}
    for _, row in matches.iterrows():
        mid = row["match_id"]
        t1, t2 = row["team1"], row["team2"]

        # Determine who batted first
        if row["toss_decision"] == "bat":
            bat_first = row["toss_winner"]
        else:
            bat_first = t1 if row["toss_winner"] == t2 else t2
        bat_second = t1 if bat_first == t2 else t2

        inn1 = match_team_scores[(match_team_scores["match_id"] == mid) &
                                  (match_team_scores["inning"] == 1)]
        inn2 = match_team_scores[(match_team_scores["match_id"] == mid) &
                                  (match_team_scores["inning"] == 2)]

        score1 = inn1["total_runs"].values[0] if len(inn1) > 0 else 0
        score2 = inn2["total_runs"].values[0] if len(inn2) > 0 else 0

        team_scores[(mid, bat_first)] = score1
        team_scores[(mid, bat_second)] = score2

    # Track rolling form per team
    team_history: dict[str, list] = defaultdict(list)  # team → [(win/loss, score), ...]

    records = []
    for _, row in matches.iterrows():
        mid = row["match_id"]
        winner = row.get("winner", None)

        for team_col in ["team1", "team2"]:
            team = row[team_col]
            prefix = "t1" if team_col == "team1" else "t2"
            history = team_history[team]

            # Compute form from last N matches
            recent = history[-window:] if len(history) >= window else history

            if recent:
                wins = sum(1 for r in recent if r[0] == "W")
                form_win_pct = round(wins / len(recent), 4)
                form_avg_score = round(np.mean([r[1] for r in recent]), 2)

                # Current streak
                streak = 0
                for r in reversed(history):
                    if r[0] == history[-1][0]:
                        streak += 1
                    else:
                        break
                if history[-1][0] == "L":
                    streak = -streak
            else:
                form_win_pct = 0.5
                form_avg_score = 160.0  # IPL average
                streak = 0

            records.append({
                "match_id": mid,
                "team": team,
                f"{prefix}_form_win_pct": form_win_pct,
                f"{prefix}_form_avg_score": form_avg_score,
                f"{prefix}_streak": streak,
                f"{prefix}_form_matches": len(recent),
            })

            # Update history after recording
            score = team_scores.get((mid, team), 0)
            result = "W" if winner == team else "L"
            if pd.notna(winner):
                team_history[team].append((result, score))

    # Pivot: combine t1 and t2 rows for same match
    form_df = pd.DataFrame(records)

    # Separate t1 and t2 records
    t1_cols = [c for c in form_df.columns if c.startswith("t1_")]
    t2_cols = [c for c in form_df.columns if c.startswith("t2_")]

    t1_records = form_df[form_df[t1_cols].notna().any(axis=1)][["match_id"] + t1_cols].dropna(subset=t1_cols)
    t2_records = form_df[form_df[t2_cols].notna().any(axis=1)][["match_id"] + t2_cols].dropna(subset=t2_cols)

    final = t1_records.merge(t2_records, on="match_id", how="outer")

    out_path = PROCESSED_DIR / "recent_form.csv"
    final.to_csv(out_path, index=False)
    print(f"[Form] Computed recent form for {len(final):,} matches → {out_path}")
    return final


if __name__ == "__main__":
    calculate_recent_form()
