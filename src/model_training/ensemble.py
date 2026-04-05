"""
Ensemble Model Training — Phase 5
Trains four models: XGBoost, Random Forest, Logistic Regression, Gradient Boosting.
Uses soft-voting ensemble (average predicted probabilities).
Cross-validates on 2024-2025 seasons.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier


BASE_DIR = Path(__file__).resolve().parent.parent.parent
FEATURES_DIR = BASE_DIR / "data" / "features"
MODELS_DIR = BASE_DIR / "models"


# Feature columns used for training (exclude metadata and target)
EXCLUDE_COLS = ["match_id", "season", "date", "venue", "team1", "team2", "winner", "target"]


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return numeric feature columns suitable for ML training."""
    return [c for c in df.select_dtypes(include=[np.number]).columns if c not in EXCLUDE_COLS]


def train_ensemble(features_csv: Path = None,
                   test_seasons: list = None) -> dict:
    """
    Train the 4-model ensemble.

    Args:
        features_csv: Path to match_features.csv
        test_seasons: Seasons held out for validation (default: [2024, 2025])

    Returns:
        dict with keys: models, scaler, feature_cols, metrics
    """
    if features_csv is None:
        features_csv = FEATURES_DIR / "match_features.csv"
    if test_seasons is None:
        test_seasons = ["2024", "2025", 2024, 2025]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(features_csv)
    feature_cols = get_feature_columns(df)

    print(f"[Model] Total matches: {len(df)}")
    print(f"[Model] Feature columns ({len(feature_cols)}): {feature_cols}")

    # Split: train on older seasons, test on recent
    df["season_str"] = df["season"].astype(str)
    train_mask = ~df["season_str"].isin([str(s) for s in test_seasons])
    test_mask = df["season_str"].isin([str(s) for s in test_seasons])

    X_train = df.loc[train_mask, feature_cols].values
    y_train = df.loc[train_mask, "target"].values
    X_test = df.loc[test_mask, feature_cols].values
    y_test = df.loc[test_mask, "target"].values

    print(f"[Model] Train: {len(X_train)}, Test: {len(X_test)}")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Define models
    models = {
        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            verbosity=0,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_split=5,
            random_state=42,
            n_jobs=-1,
        ),
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=42,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42,
        ),
    }

    # Train and evaluate each model
    metrics = {}
    for name, model in models.items():
        print(f"\n[Model] Training {name} ...")
        model.fit(X_train_scaled, y_train)

        train_acc = model.score(X_train_scaled, y_train)
        test_acc = model.score(X_test_scaled, y_test)

        # Cross-val on training set
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="accuracy")

        metrics[name] = {
            "train_accuracy": round(train_acc * 100, 2),
            "test_accuracy": round(test_acc * 100, 2),
            "cv_mean": round(cv_scores.mean() * 100, 2),
            "cv_std": round(cv_scores.std() * 100, 2),
        }
        print(f"       Train: {metrics[name]['train_accuracy']}%  "
              f"Test: {metrics[name]['test_accuracy']}%  "
              f"CV: {metrics[name]['cv_mean']}% ± {metrics[name]['cv_std']}%")

    # --- Ensemble (soft-voting) ---
    print(f"\n[Model] Building soft-voting ensemble ...")
    ensemble = VotingClassifier(
        estimators=[(n, m) for n, m in models.items()],
        voting="soft",
    )
    ensemble.fit(X_train_scaled, y_train)
    ens_train = ensemble.score(X_train_scaled, y_train)
    ens_test = ensemble.score(X_test_scaled, y_test)
    metrics["ensemble"] = {
        "train_accuracy": round(ens_train * 100, 2),
        "test_accuracy": round(ens_test * 100, 2),
    }
    print(f"       Ensemble Train: {metrics['ensemble']['train_accuracy']}%  "
          f"Test: {metrics['ensemble']['test_accuracy']}%")

    # Save everything
    artifacts = {
        "ensemble": ensemble,
        "models": models,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "metrics": metrics,
    }
    model_path = MODELS_DIR / "ipl_ensemble.joblib"
    joblib.dump(artifacts, model_path)
    print(f"\n[Model] All models saved to {model_path}")

    # Feature importance from XGBoost
    xgb_model = models["xgboost"]
    importances = pd.DataFrame({
        "feature": feature_cols,
        "importance": xgb_model.feature_importances_,
    }).sort_values("importance", ascending=False)
    print(f"\n[Model] Top 10 features (XGBoost):")
    for _, r in importances.head(10).iterrows():
        print(f"       {r['feature']}: {r['importance']:.4f}")

    return artifacts


if __name__ == "__main__":
    train_ensemble()
