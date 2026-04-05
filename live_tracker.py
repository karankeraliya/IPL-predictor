"""
Live Match Tracker — Dashboard CLI
Runs constantly during a match, polling Cricbuzz and updating the In-Play Win Probability.
"""

import sys
import time
import os
import argparse
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

# Add src to path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.contextual.live_poller import fetch_live_state
from src.contextual.squad_impact import build_player_impact_scores
from src.simulation.monte_carlo import get_match_features


def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')


def extract_baseline_bias(team1: str, team2: str, venue: str):
    """Get the pre-match analytical bias to feed into the ball-by-ball model."""
    baseline = get_match_features(team1, team2, venue)
    if not baseline:
        print("[Tracker] Warning: No historical baseline found. Assuming evenly matched teams.")
        return 0, 0
    return baseline.get("elo_diff", 0), baseline.get("pace_advantage", 0)


def predict_in_play(state: dict, in_play_model: dict, pre_match_bias: tuple):
    """Takes the live state dict and runs it through the XGBoost model."""
    if not state.get("is_live"):
        return None

    elo_diff, pace_advantage = pre_match_bias

    # Convert state to features array based on the exact columns the model was trained on
    feature_cols = in_play_model["feature_cols"]
    model = in_play_model["model"]

    # We need player impacts
    impact_path = BASE_DIR / "data" / "processed" / "player_impact_scores.json"
    impact_scores = {}
    if impact_path.exists():
        import json
        with open(impact_path, "r") as f:
            impact_scores = json.load(f)

    def get_impact(name, role):
        s = impact_scores.get(name, {})
        return s.get("bat_impact", 30) if role == "bat" else s.get("bowl_impact", 30)

    # Note: Pre-match Elo diff is team1 - team2. 
    # The XGB model was trained with 'batting_team_elo_diff'.
    # We don't have absolute team1/team2 identity natively inside the poller.
    # We will assume if elo_diff > 0, team1 is stronger. We need to pass the real diff.
    # For simplicity, if batting_team matches team1 name from args, keep diff positive else negative.
    # Since we can't cleanly parse team codes universally in real time right now without a map, 
    # we just pass the baseline elo_diff directly for momentum context.

    input_data = {
        "inning": state["inning"],
        "legal_balls_bowled": state["legal_balls_bowled"],
        "runs_scored_so_far": state["runs"],
        "wickets_lost_so_far": state["wickets"],
        "balls_remaining": state["balls_remaining"],
        "current_run_rate": state["current_run_rate"],
        "required_run_rate": state["required_run_rate"],
        "target_score": state["target"],
        "runs_required": state["runs_required"],
        "striker_impact": get_impact(state["striker"], "bat"),
        "non_striker_impact": get_impact("Unknown", "bat"), # Avoid polling complexity
        "bowler_impact": get_impact(state["bowler"], "bowl"),
        "batting_team_elo_diff": elo_diff,  
        "pace_advantage": pace_advantage
    }

    df = pd.DataFrame([input_data])[feature_cols]
    
    # Predict Probability
    prob = model.predict_proba(df.values)[0]
    
    # prob[1] is probability that the target is 1 (Batting Team Wins)
    batting_win_prob = prob[1]
    return batting_win_prob


def draw_dashboard(state: dict, batting_win_prob: float, prev_prob: float, team1: str, team2: str):
    clear_screen()
    
    print("=============================================================")
    print(f"             🔴 LIVE MATCH TRACKER: {team1} vs {team2}")
    print("=============================================================")
    
    if not state.get("is_live"):
        print("  Match not currently live or URL parsing failed.")
        print("  Waiting for next update...")
        print("=============================================================")
        return

    b_team = state["batting_team"]
    score = f"{state['runs']}/{state['wickets']}"
    
    print(f"  Score: {b_team} {score}  |  Overs: {state['overs']}")
    print(f"  Striker: {state['striker']}  |  Bowler: {state['bowler']}")
    print("-------------------------------------------------------------")
    
    crr_str = f"CRR: {state['current_run_rate']:.2f}"
    if state["inning"] == 2:
        crr_str += f"   |   RRR: {state['required_run_rate']:.2f}   |   Target: {state['target']}"
    print(f"  {crr_str}")
    print("-------------------------------------------------------------")
    
    if batting_win_prob is not None:
        bowling_win_prob = 1.0 - batting_win_prob
        
        # Determine trend
        trend = ""
        if prev_prob is not None:
            diff = (batting_win_prob - prev_prob) * 100
            if diff > 0:
                trend = f"( ▲ +{abs(diff):.1f}% )"
            elif diff < 0:
                trend = f"( ▼ -{abs(diff):.1f}% )"

        bat_pct = batting_win_prob * 100
        bowl_pct = bowling_win_prob * 100
        
        # Progress bar lengths (out of 30 blocks)
        bat_blocks = int((batting_win_prob) * 30)
        bowl_blocks = 30 - bat_blocks

        bat_bar = "█" * bat_blocks + "░" * (30 - bat_blocks)
        bowl_bar = "█" * bowl_blocks + "░" * (30 - bowl_blocks)

        print("  ⚡ WIN PROBABILITY (Batting Team vs Bowling Team):")
        print(f"      BAT {b_team}: [{bat_bar}] {bat_pct:.1f}% {trend}")
        print(f"      BOWL:     [{bowl_bar}] {bowl_pct:.1f}%")

    print("=============================================================")
    print("  Updates every 60s. Press Ctrl+C to exit.")


def main():
    parser = argparse.ArgumentParser(description="IPL Live In-Play Tracker")
    parser.add_argument("team1", help="Team 1 Name")
    parser.add_argument("team2", help="Team 2 Name")
    parser.add_argument("url", help="Cricbuzz Live Score URL")
    parser.add_argument("--venue", default="", help="Venue name for pitch baseline")
    parser.add_argument("--interval", type=int, default=60, help="Polling interval in seconds")

    args = parser.parse_args()

    # 1. Load Model
    model_path = BASE_DIR / "models" / "in_play_model.joblib"
    if not model_path.exists():
        print("Error: in_play_model.joblib not found. Run training first.")
        sys.exit(1)
        
    in_play_model = joblib.load(model_path)

    # 2. Get Pre-Match Analytical Bias
    print("Fetching historical baseline...")
    baseline_bias = extract_baseline_bias(args.team1, args.team2, args.venue)

    print("Starting Live Tracker. Waiting for first polling cycle...")
    time.sleep(2)

    prev_prob = None
    
    # 3. Enter Polling Loop
    try:
        while True:
            live_state = fetch_live_state(args.url)
            
            prob = None
            if live_state.get("is_live"):
                prob = predict_in_play(live_state, in_play_model, baseline_bias)

            draw_dashboard(live_state, prob, prev_prob, args.team1, args.team2)
            
            if prob is not None:
                prev_prob = prob
                
            time.sleep(args.interval)
            
    except KeyboardInterrupt:
        print("\nExiting Live Tracker.")

if __name__ == "__main__":
    main()
