"""
Main Pipeline — IPL Prediction Engine (v2)
Orchestrates all phases: Ingest → Align → Engineer Features → Train → Predict
Includes: H2H, Recent Form, Pitch Model, Player Impact Scores
"""

import sys
import time
from pathlib import Path

# Add src to path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.data_ingestion.json_flattener import flatten_all_json
from src.data_alignment.player_registry import run_player_registry_pipeline
from src.data_alignment.fuzzy_matcher import build_player_stats_lookup
from src.feature_logic.elo_ratings import calculate_elo_ratings
from src.feature_logic.venue_stats import calculate_venue_stats
from src.feature_logic.player_matchups import aggregate_team_player_stats
from src.feature_logic.head_to_head import calculate_h2h_records
from src.feature_logic.recent_form import calculate_recent_form
from src.feature_logic.pitch_model import classify_venues
from src.feature_logic.build_features import build_match_features
from src.model_training.ensemble import train_ensemble
from src.contextual.squad_impact import build_player_impact_scores
from src.simulation.monte_carlo import simulate_match, generate_pre_match_report


def main():
    overall_start = time.time()

    print("\n" + "=" * 60)
    print("  IPL PREDICTION ENGINE v2 — MAIN PIPELINE")
    print("=" * 60)

    # ── Phase 1: JSON Flattening ──────────────────────────────────
    print("\n" + "─" * 60)
    print("  PHASE 1: Data Ingestion (JSON Flattener)")
    print("─" * 60)
    t = time.time()
    matches_df, deliveries_df = flatten_all_json()
    print(f"  ✓ Phase 1 complete in {time.time() - t:.1f}s")

    # ── Phase 2: Player Registry Bridge ───────────────────────────
    print("\n" + "─" * 60)
    print("  PHASE 2: Player Registry Bridge")
    print("─" * 60)
    t = time.time()
    name_mapping = run_player_registry_pipeline()
    print(f"  ✓ Phase 2 complete in {time.time() - t:.1f}s")

    # ── Phase 3: Fuzzy Matching ───────────────────────────────────
    print("\n" + "─" * 60)
    print("  PHASE 3: Career Stats Alignment (Fuzzy Matching)")
    print("─" * 60)
    t = time.time()
    player_lookup = build_player_stats_lookup()
    print(f"  ✓ Phase 3 complete in {time.time() - t:.1f}s")

    # ── Phase 4: Feature Engineering ──────────────────────────────
    print("\n" + "─" * 60)
    print("  PHASE 4: Feature Engineering")
    print("─" * 60)
    t = time.time()

    print("  → Computing Elo ratings ...")
    elo_df = calculate_elo_ratings()

    print("  → Computing venue stats ...")
    venue_df = calculate_venue_stats()

    print("  → Computing player matchup aggregates ...")
    team_agg = aggregate_team_player_stats()

    print("  → Computing head-to-head records ...")
    h2h_df = calculate_h2h_records()

    print("  → Computing recent form & momentum ...")
    form_df = calculate_recent_form()

    print("  → Classifying venue pitch profiles ...")
    pitch_df = classify_venues()

    print("  → Building player impact scores ...")
    impact_scores = build_player_impact_scores()

    print("  → Building final feature set ...")
    features_df = build_match_features()
    print(f"  ✓ Phase 4 complete in {time.time() - t:.1f}s")

    # ── Phase 5: Model Training ───────────────────────────────────
    print("\n" + "─" * 60)
    print("  PHASE 5: Model Training")
    print("─" * 60)
    t = time.time()
    artifacts = train_ensemble()
    print(f"  ✓ Phase 5 complete in {time.time() - t:.1f}s")

    # ── Phase 6: Sample Prediction ────────────────────────────────
    print("\n" + "─" * 60)
    print("  PHASE 6: Sample Monte Carlo Prediction")
    print("─" * 60)
    t = time.time()
    result = simulate_match(
        team1="Mumbai Indians",
        team2="Chennai Super Kings",
        venue="Wankhede Stadium, Mumbai",
        n_simulations=10000,
    )
    report = generate_pre_match_report(result)
    print(report)
    print(f"  ✓ Phase 6 complete in {time.time() - t:.1f}s")

    # ── Summary ───────────────────────────────────────────────────
    total = time.time() - overall_start
    print("\n" + "=" * 60)
    print(f"  PIPELINE COMPLETE — Total time: {total:.1f}s")
    print("=" * 60)

    # Print model accuracy summary
    metrics = artifacts.get("metrics", {})
    if metrics:
        print("\n  Model Accuracy Summary (Test Set):")
        for name, m in metrics.items():
            test_acc = m.get("test_accuracy", "N/A")
            print(f"    {name:25s}: {test_acc}%")

    print("\n  To make predictions, run:")
    print("    python predict.py MI CSK --venue \"Wankhede Stadium, Mumbai\"")
    print("    python predict.py RCB SRH --scrape --weather")


if __name__ == "__main__":
    main()
