"""
Head-to-Head Records — Feature Engineering
Computes historical win/loss record between every team pair.
"""

import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def calculate_h2h_records(matches_csv: Path = None) -> pd.DataFrame:
    """
    Compute head-to-head features for every match:
      - h2h_matches: total previous meetings
      - h2h_t1_wins: team1's wins in previous meetings
      - h2h_t1_win_ratio: team1's win ratio in previous meetings
    """
    if matches_csv is None:
        matches_csv = PROCESSED_DIR / "matches.csv"

    df = pd.read_csv(matches_csv)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date").reset_index(drop=True)

    # Track running H2H records
    # Key: frozenset({team1, team2}) → {team1_wins, team2_wins, total}
    h2h_tracker: dict[frozenset, dict] = {}

    records = []
    for _, row in df.iterrows():
        t1, t2 = row["team1"], row["team2"]
        winner = row.get("winner", None)
        pair = frozenset({t1, t2})

        # Get current H2H before this match
        history = h2h_tracker.get(pair, {})
        t1_prev_wins = history.get(t1, 0)
        t2_prev_wins = history.get(t2, 0)
        total_prev = t1_prev_wins + t2_prev_wins

        records.append({
            "match_id": row["match_id"],
            "h2h_matches": total_prev,
            "h2h_t1_wins": t1_prev_wins,
            "h2h_t2_wins": t2_prev_wins,
            "h2h_t1_win_ratio": round(t1_prev_wins / total_prev, 4) if total_prev > 0 else 0.5,
            "h2h_dominance": t1_prev_wins - t2_prev_wins,
        })

        # Update tracker with this match result
        if pd.notna(winner):
            if pair not in h2h_tracker:
                h2h_tracker[pair] = {}
            h2h_tracker[pair][winner] = h2h_tracker[pair].get(winner, 0) + 1

    h2h_df = pd.DataFrame(records)
    out_path = PROCESSED_DIR / "h2h_records.csv"
    h2h_df.to_csv(out_path, index=False)
    print(f"[H2H] Computed head-to-head for {len(h2h_df):,} matches → {out_path}")
    return h2h_df


if __name__ == "__main__":
    calculate_h2h_records()
