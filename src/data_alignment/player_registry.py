"""
Player Registry Bridge — Phase 2 of Data Alignment
Maps Cricsheet short-form player names to full standardized names using
the people.csv registry and the in-JSON registry.people mapping.
"""

import json
import os
import pandas as pd
from pathlib import Path
from tqdm import tqdm


BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def build_id_to_name_map(people_csv: Path = None) -> dict:
    """
    Build a mapping from Cricsheet hex identifier → unique_name
    using people.csv.
    Returns: {identifier_str: unique_name_str}
    """
    if people_csv is None:
        people_csv = RAW_DIR / "people.csv"

    df = pd.read_csv(people_csv, low_memory=False)
    # Columns: identifier, name, unique_name, ...
    id_to_name = {}
    for _, row in df.iterrows():
        identifier = str(row.get("identifier", "")).strip()
        unique = str(row.get("unique_name", "")).strip()
        if identifier and unique and identifier != "nan" and unique != "nan":
            id_to_name[identifier] = unique
    print(f"[Registry] Loaded {len(id_to_name):,} player ID → name mappings from people.csv")
    return id_to_name


def build_shortname_to_fullname_map(json_dir: Path = None,
                                     id_to_name: dict = None) -> dict:
    """
    Scan every JSON file's info.registry.people to map short names
    (e.g., "V Kohli") → full names (e.g., "Virat Kohli") via the hex ID.

    Returns: {short_name: full_name}
    """
    if json_dir is None:
        json_dir = RAW_DIR / "ipl_json"
    if id_to_name is None:
        id_to_name = build_id_to_name_map()

    short_to_full: dict[str, str] = {}
    json_files = sorted(json_dir.glob("*.json"))
    json_files = [f for f in json_files if f.stem.isdigit()]

    for fpath in tqdm(json_files, desc="Building name map"):
        with open(fpath, "r", encoding="utf-8") as f:
            data = json.load(f)
        registry = data.get("info", {}).get("registry", {}).get("people", {})
        for short_name, hex_id in registry.items():
            if hex_id in id_to_name:
                full_name = id_to_name[hex_id]
                short_to_full[short_name] = full_name

    print(f"[Registry] Built {len(short_to_full):,} short→full name mappings")
    return short_to_full


def apply_name_mapping(deliveries_csv: Path = None,
                       matches_csv: Path = None,
                       short_to_full: dict = None) -> pd.DataFrame:
    """
    Replace short player names in deliveries.csv with full names.
    Saves updated deliveries.csv back and returns the DataFrame.
    """
    if deliveries_csv is None:
        deliveries_csv = PROCESSED_DIR / "deliveries.csv"
    if matches_csv is None:
        matches_csv = PROCESSED_DIR / "matches.csv"

    df = pd.read_csv(deliveries_csv)
    original_len = len(df)

    if short_to_full is None:
        short_to_full = build_shortname_to_fullname_map()

    name_cols = ["batter", "bowler", "non_striker", "player_dismissed"]
    for col in name_cols:
        before_unmapped = df[col].isna().sum()
        df[col] = df[col].map(lambda x: short_to_full.get(x, x) if pd.notna(x) else x)
        after_unmapped = df[col].isna().sum()

    # Coverage check
    all_names = set()
    for col in ["batter", "bowler", "non_striker"]:
        all_names.update(df[col].dropna().unique())

    mapped_count = sum(1 for n in all_names if n in short_to_full.values())
    total_count = len(all_names)
    coverage = mapped_count / total_count * 100 if total_count > 0 else 0
    print(f"[Registry] Player name coverage: {mapped_count}/{total_count} ({coverage:.1f}%)")

    # Save back
    df.to_csv(deliveries_csv, index=False)
    print(f"[Registry] Updated deliveries.csv saved ({len(df):,} rows)")

    return df


def run_player_registry_pipeline():
    """Full Phase 2 pipeline."""
    id_to_name = build_id_to_name_map()
    short_to_full = build_shortname_to_fullname_map(id_to_name=id_to_name)

    # Save the mapping for reference
    mapping_path = PROCESSED_DIR / "name_mapping.json"
    with open(mapping_path, "w", encoding="utf-8") as f:
        json.dump(short_to_full, f, indent=2, ensure_ascii=False)
    print(f"[Registry] Name mapping saved to {mapping_path}")

    apply_name_mapping(short_to_full=short_to_full)
    return short_to_full


if __name__ == "__main__":
    run_player_registry_pipeline()
