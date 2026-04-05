"""
Elo Ratings — Feature Engineering
Calculates Team Elo ratings using match results chronologically.
Formula: R' = R + K * (S - E)
  where E = 1 / (1 + 10^((R_opp - R) / 400))
K = 32 for seasons >= 2020, K = 20 for older seasons.
"""

import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def calculate_elo_ratings(matches_csv: Path = None,
                          initial_elo: float = 1500.0) -> pd.DataFrame:
    """
    Process matches chronologically and compute Elo for both teams
    at the time of each match.

    Returns DataFrame with columns:
        match_id, team1, team2, team1_elo, team2_elo, elo_diff
    """
    if matches_csv is None:
        matches_csv = PROCESSED_DIR / "matches.csv"

    df = pd.read_csv(matches_csv)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "winner"]).sort_values("date").reset_index(drop=True)

    # Current Elo for each team
    elo = {}

    records = []
    for _, row in df.iterrows():
        t1 = row["team1"]
        t2 = row["team2"]

        # Initialize if first appearance
        if t1 not in elo:
            elo[t1] = initial_elo
        if t2 not in elo:
            elo[t2] = initial_elo

        r1 = elo[t1]
        r2 = elo[t2]

        # Record pre-match Elo
        records.append({
            "match_id": row["match_id"],
            "date": row["date"],
            "season": row["season"],
            "team1": t1,
            "team2": t2,
            "team1_elo": round(r1, 2),
            "team2_elo": round(r2, 2),
            "elo_diff": round(r1 - r2, 2),
        })

        # Determine K factor
        try:
            season_int = int(row["season"])
        except (ValueError, TypeError):
            season_int = 2020  # default to higher K
        K = 32 if season_int >= 2020 else 20

        # Expected scores
        e1 = 1 / (1 + 10 ** ((r2 - r1) / 400))
        e2 = 1 / (1 + 10 ** ((r1 - r2) / 400))

        # Actual scores
        winner = row["winner"]
        if winner == t1:
            s1, s2 = 1, 0
        elif winner == t2:
            s1, s2 = 0, 1
        else:
            s1, s2 = 0.5, 0.5  # draw / no result

        # Update
        elo[t1] = r1 + K * (s1 - e1)
        elo[t2] = r2 + K * (s2 - e2)

    elo_df = pd.DataFrame(records)

    # Save final Elo standings
    final_elo = pd.DataFrame([
        {"team": team, "final_elo": round(rating, 2)}
        for team, rating in sorted(elo.items(), key=lambda x: -x[1])
    ])
    final_elo.to_csv(PROCESSED_DIR / "team_elo_final.csv", index=False)
    elo_df.to_csv(PROCESSED_DIR / "match_elo.csv", index=False)

    print(f"[Elo] Computed Elo for {len(elo_df):,} matches across {len(elo)} teams")
    print(f"[Elo] Top 5 teams by final Elo:")
    for _, r in final_elo.head().iterrows():
        print(f"       {r['team']}: {r['final_elo']}")

    return elo_df


if __name__ == "__main__":
    calculate_elo_ratings()
