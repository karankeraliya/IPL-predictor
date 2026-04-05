"""
Fuzzy Matcher — Phase 3 of Data Alignment
Joins Cricsheet player names with Kaggle career stats (cricket_data_2026.csv)
using RapidFuzz string similarity.
"""

import json
import pandas as pd
from pathlib import Path
from rapidfuzz import process, fuzz


BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def load_cricsheet_players(deliveries_csv: Path = None) -> list[str]:
    """Get unique player names from processed deliveries."""
    if deliveries_csv is None:
        deliveries_csv = PROCESSED_DIR / "deliveries.csv"
    df = pd.read_csv(deliveries_csv)
    names = set()
    for col in ["batter", "bowler"]:
        names.update(df[col].dropna().unique())
    return sorted(names)


def load_kaggle_players(career_csv: Path = None) -> list[str]:
    """Get unique player names from Kaggle career stats."""
    if career_csv is None:
        career_csv = RAW_DIR / "cricket_data_2026.csv"
    df = pd.read_csv(career_csv)
    return sorted(df["Player_Name"].dropna().unique())


def fuzzy_match_players(cricsheet_names: list[str],
                        kaggle_names: list[str],
                        auto_threshold: int = 90,
                        review_threshold: int = 80) -> dict:
    """
    Match Cricsheet player names to Kaggle names using fuzzy matching.

    Returns dict: {
        "auto_linked": {cricsheet_name: kaggle_name, ...},
        "needs_review": {cricsheet_name: (kaggle_name, score), ...},
        "unmatched": [cricsheet_name, ...]
    }
    """
    auto_linked = {}
    needs_review = {}
    unmatched = []

    for cname in cricsheet_names:
        result = process.extractOne(cname, kaggle_names, scorer=fuzz.token_sort_ratio)
        if result is None:
            unmatched.append(cname)
            continue

        best_match, score, _ = result
        if score >= auto_threshold:
            auto_linked[cname] = best_match
        elif score >= review_threshold:
            needs_review[cname] = (best_match, score)
        else:
            unmatched.append(cname)

    return {
        "auto_linked": auto_linked,
        "needs_review": needs_review,
        "unmatched": unmatched,
    }


def build_player_stats_lookup(output_path: Path = None) -> dict:
    """
    Full Phase 3 pipeline.
    Creates player_stats_lookup.json with the final name mapping.
    """
    if output_path is None:
        output_path = PROCESSED_DIR / "player_stats_lookup.json"

    print("[FuzzyMatch] Loading player names ...")
    cricsheet_names = load_cricsheet_players()
    kaggle_names = load_kaggle_players()
    print(f"[FuzzyMatch] Cricsheet players: {len(cricsheet_names)}, Kaggle players: {len(kaggle_names)}")

    print("[FuzzyMatch] Running fuzzy matching ...")
    results = fuzzy_match_players(cricsheet_names, kaggle_names)

    auto = results["auto_linked"]
    review = results["needs_review"]
    unmatched = results["unmatched"]

    print(f"[FuzzyMatch] Auto-linked  (≥90%): {len(auto)}")
    print(f"[FuzzyMatch] Needs review (80-89%): {len(review)}")
    print(f"[FuzzyMatch] Unmatched    (<80%): {len(unmatched)}")

    # For now, include review matches in the lookup with a flag
    # The primary lookup just uses auto-linked
    lookup = dict(auto)

    # Save
    output = {
        "lookup": lookup,
        "needs_review": {k: {"match": v[0], "score": v[1]} for k, v in review.items()},
        "unmatched_count": len(unmatched),
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"[FuzzyMatch] Saved player_stats_lookup.json ({len(lookup)} linked players)")

    return lookup


if __name__ == "__main__":
    build_player_stats_lookup()
