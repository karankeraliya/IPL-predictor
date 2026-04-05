"""
Monte Carlo Simulation — Phase 6
Runs the ensemble model 10,000 times per match with form variation
to produce win probability, confidence level, and upset risk.
"""

import numpy as np
import pandas as pd
import joblib
import json
from pathlib import Path
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent.parent.parent
FEATURES_DIR = BASE_DIR / "data" / "features"
MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def load_model_artifacts() -> dict:
    """Load trained ensemble and preprocessing artifacts."""
    model_path = MODELS_DIR / "ipl_ensemble.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}. Run training first.")
    return joblib.load(model_path)


def get_match_features(team1: str, team2: str, venue: str,
                       features_csv: Path = None) -> dict | None:
    """
    Look up the most recent feature vector for a team1 vs team2 matchup.
    If no exact match found, builds features from the latest available data.
    """
    if features_csv is None:
        features_csv = FEATURES_DIR / "match_features.csv"

    df = pd.read_csv(features_csv)

    # Try exact past match
    mask = (
        ((df["team1"] == team1) & (df["team2"] == team2)) |
        ((df["team1"] == team2) & (df["team2"] == team1))
    )
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        matches = df[mask].sort_values("date", ascending=False)
    else:
        matches = df[mask]

    if matches.empty:
        print(f"[MC] No historical data for {team1} vs {team2}")
        return None

    # Take most recent and ensure team1 orientation is correct
    latest = matches.iloc[0].to_dict()

    # If teams are swapped in the data, swap the features
    if latest.get("team1") != team1:
        # Swap team1/team2 features
        swapped = {}
        for k, v in latest.items():
            if k.startswith("t1_"):
                swapped[k.replace("t1_", "t2_")] = v
            elif k.startswith("t2_"):
                swapped[k.replace("t2_", "t1_")] = v
            elif k == "team1_elo":
                swapped["team2_elo"] = v
            elif k == "team2_elo":
                swapped["team1_elo"] = v
            elif k == "elo_diff":
                swapped["elo_diff"] = -v
            elif k == "toss_winner_is_team1":
                swapped[k] = 1 - v
            else:
                swapped[k] = v
        swapped["team1"] = team1
        swapped["team2"] = team2
        latest = swapped

    # Update venue stats if different
    if venue:
        venue_path = PROCESSED_DIR / "venue_stats.csv"
        if venue_path.exists():
            vs = pd.read_csv(venue_path)
            venue_row = vs[vs["venue"].str.contains(venue, case=False, na=False)]
            if not venue_row.empty:
                vr = venue_row.iloc[0]
                latest["avg_first_inn_score"] = vr.get("avg_first_inn_score", latest.get("avg_first_inn_score", 0))
                latest["win_ratio_bat_first"] = vr.get("win_ratio_bat_first", latest.get("win_ratio_bat_first", 0.5))
                latest["win_ratio_bowl_first"] = vr.get("win_ratio_bowl_first", latest.get("win_ratio_bowl_first", 0.5))

    return latest


def simulate_match(team1: str, team2: str, venue: str = "",
                   n_simulations: int = 10000,
                   form_variation: float = 0.05) -> dict:
    """
    Run Monte Carlo simulation for a match prediction.

    Args:
        team1: Name of team 1
        team2: Name of team 2
        venue: Venue name (optional)
        n_simulations: Number of simulation runs
        form_variation: ±% variation in player form stats

    Returns:
        dict with prediction results
    """
    artifacts = load_model_artifacts()
    ensemble = artifacts["ensemble"]
    scaler = artifacts["scaler"]
    feature_cols = artifacts["feature_cols"]

    # Get base features
    base_features = get_match_features(team1, team2, venue)
    if base_features is None:
        return {
            "error": f"No historical data for {team1} vs {team2}",
            "prediction": None,
        }

    # Extract feature vector
    base_vector = np.array([base_features.get(col, 0) for col in feature_cols], dtype=float)

    # Run simulations
    team1_wins = 0
    probabilities = []

    for _ in range(n_simulations):
        # Add random noise to simulate form variation
        noise = np.random.uniform(1 - form_variation, 1 + form_variation, size=len(base_vector))
        varied_vector = base_vector * noise

        # Scale and predict
        scaled = scaler.transform(varied_vector.reshape(1, -1))
        prob = ensemble.predict_proba(scaled)[0]  # [prob_class_0, prob_class_1]

        # Class 1 = team1 wins
        t1_prob = prob[1] if len(prob) > 1 else prob[0]
        probabilities.append(t1_prob)

        if t1_prob > 0.5:
            team1_wins += 1

    team2_wins = n_simulations - team1_wins
    team1_pct = team1_wins / n_simulations * 100
    team2_pct = team2_wins / n_simulations * 100
    avg_prob = np.mean(probabilities) * 100

    # Determine winner and confidence
    if team1_wins > team2_wins:
        predicted_winner = team1
        confidence = team1_pct
    else:
        predicted_winner = team2
        confidence = team2_pct

    # Upset risk: if the Elo favourite is predicted to lose, it's an upset
    elo_diff = base_features.get("elo_diff", 0)
    elo_fav = team1 if elo_diff > 0 else team2
    upset_risk = predicted_winner != elo_fav

    # Key factors
    key_factors = _identify_key_factors(base_features, feature_cols)

    result = {
        "team1": team1,
        "team2": team2,
        "venue": venue or "N/A",
        "simulations": n_simulations,
        "predicted_winner": predicted_winner,
        "team1_wins": team1_wins,
        "team2_wins": team2_wins,
        "team1_pct": round(team1_pct, 1),
        "team2_pct": round(team2_pct, 1),
        "confidence": round(confidence, 1),
        "avg_win_probability": round(avg_prob, 1),
        "upset_risk": upset_risk,
        "elo_favourite": elo_fav,
        "key_factors": key_factors,
    }

    return result


def _identify_key_factors(features: dict, feature_cols: list) -> list[str]:
    """Identify and describe the key factors driving the prediction."""
    factors = []

    elo_diff = features.get("elo_diff", 0)
    if abs(elo_diff) > 50:
        better = "Team 1" if elo_diff > 0 else "Team 2"
        factors.append(f"Strong Elo advantage ({better}, diff={elo_diff:.0f})")
    elif abs(elo_diff) > 20:
        better = "Team 1" if elo_diff > 0 else "Team 2"
        factors.append(f"Slight Elo edge ({better}, diff={elo_diff:.0f})")

    bat_first_wr = features.get("win_ratio_bat_first", 0.5)
    if bat_first_wr > 0.6:
        factors.append(f"Bat-first venue advantage (win ratio={bat_first_wr:.2f})")
    elif bat_first_wr < 0.4:
        factors.append(f"Bowl-first venue advantage (win ratio={1 - bat_first_wr:.2f})")

    avg_score = features.get("avg_first_inn_score", 0)
    if avg_score > 175:
        factors.append(f"High-scoring venue (avg 1st inn={avg_score:.0f})")
    elif avg_score < 145:
        factors.append(f"Low-scoring venue (avg 1st inn={avg_score:.0f})")

    t1_death_sr = features.get("t1_death_sr", 0)
    t2_death_sr = features.get("t2_death_sr", 0)
    if t1_death_sr > 0 and t2_death_sr > 0:
        if t1_death_sr - t2_death_sr > 15:
            factors.append(f"Team 1 stronger death batting (SR {t1_death_sr:.0f} vs {t2_death_sr:.0f})")
        elif t2_death_sr - t1_death_sr > 15:
            factors.append(f"Team 2 stronger death batting (SR {t2_death_sr:.0f} vs {t1_death_sr:.0f})")

    if not factors:
        factors.append("Evenly matched teams — close contest expected")

    return factors


def generate_pre_match_report(result: dict) -> str:
    """Generate a formatted Pre-Match Analysis report."""
    if result.get("error"):
        return f"ERROR: {result['error']}"

    lines = [
        "=" * 60,
        "         PRE-MATCH ANALYSIS REPORT",
        "=" * 60,
        f"  {result['team1']}  vs  {result['team2']}",
        f"  Venue: {result['venue']}",
        "-" * 60,
        "",
        f"  PREDICTED WINNER:  {result['predicted_winner']}",
        f"  CONFIDENCE LEVEL:  {result['confidence']}%",
        f"  UPSET RISK:        {'⚠ YES' if result['upset_risk'] else '✓ No'}",
        "",
        f"  Simulation Results ({result['simulations']:,} runs):",
        f"    {result['team1']}: {result['team1_wins']:,} wins ({result['team1_pct']}%)",
        f"    {result['team2']}: {result['team2_wins']:,} wins ({result['team2_pct']}%)",
        "",
        f"  Elo Favourite: {result['elo_favourite']}",
        "",
        "  KEY FACTORS:",
    ]
    for i, factor in enumerate(result["key_factors"], 1):
        lines.append(f"    {i}. {factor}")

    lines.extend(["", "=" * 60])

    return "\n".join(lines)


if __name__ == "__main__":
    # Demo prediction
    import sys
    if len(sys.argv) >= 3:
        t1, t2 = sys.argv[1], sys.argv[2]
        venue = sys.argv[3] if len(sys.argv) > 3 else ""
    else:
        t1 = "Mumbai Indians"
        t2 = "Chennai Super Kings"
        venue = "Wankhede Stadium, Mumbai"

    print(f"\n[MC] Simulating: {t1} vs {t2} at {venue}")
    result = simulate_match(t1, t2, venue)
    report = generate_pre_match_report(result)
    print(report)
