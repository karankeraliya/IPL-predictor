"""
In-Play Model Training
Trains an XGBoost Classifier on ball-by-ball data to predict
the probability of the **Batting Team** winning from any given state.
"""

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


BASE_DIR = Path(__file__).resolve().parent.parent.parent
FEATURES_DIR = BASE_DIR / "data" / "features"
MODELS_DIR = BASE_DIR / "models"


def train_in_play_model():
    print("🚀 [In-Play Model] Loading dataset...")
    features_path = FEATURES_DIR / "in_play_features.csv"
    if not features_path.exists():
        raise FileNotFoundError(f"Missing {features_path}. Run ball_by_ball.py first.")

    df = pd.read_csv(features_path)

    # Feature selection
    feature_cols = [
        "inning", "legal_balls_bowled",
        "runs_scored_so_far", "wickets_lost_so_far", "balls_remaining",
        "current_run_rate", "required_run_rate", "target_score", "runs_required",
        "striker_impact", "non_striker_impact", "bowler_impact",
        "batting_team_elo_diff", "pace_advantage"
    ]
    
    X = df[feature_cols].values
    y = df["target"].values

    # Train/Test Split (80/20 Chronological-ish, random is fine for ball-by-ball generalized states)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print(f"   Train: {len(X_train):,} balls | Test: {len(X_test):,} balls")

    # We use XGBoost because we need smooth probability tracking and non-linear relationships
    # Between things like Wickets Lost and Runs Required.
    print("🚀 [In-Play Model] Training model...")
    model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )

    model.fit(X_train, y_train)
    
    # Evaluate Accuracy
    acc = model.score(X_test, y_test)
    print(f"✅ [In-Play Model] Test Accuracy: {acc*100:.2f}%")

    # Feature Importance
    importances = pd.DataFrame({
        "feature": feature_cols,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)
    
    print("\n[In-Play Model] Top 5 Features:")
    for _, r in importances.head(5).iterrows():
        print(f"    {r['feature']}: {r['importance']:.3f}")

    # Save mapping and model
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = {
        "model": model,
        "feature_cols": feature_cols
    }
    
    out_path = MODELS_DIR / "in_play_model.joblib"
    joblib.dump(artifacts, out_path)
    print(f"\n✅ [In-Play Model] Saved to {out_path}")

if __name__ == "__main__":
    train_in_play_model()
