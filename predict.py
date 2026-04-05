"""
Predict CLI — Pre-match prediction tool.
Usage:
    python predict.py "Mumbai Indians" "Chennai Super Kings" --venue "Wankhede Stadium, Mumbai"
    python predict.py "MI" "CSK" --scrape           # auto-scrape playing XI from Cricbuzz
    python predict.py "RCB" "SRH" --weather         # include weather/dew data
"""

import sys
import argparse
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.simulation.monte_carlo import simulate_match, generate_pre_match_report
from src.contextual.match_scraper import scrape_match, TEAM_NAMES
from src.contextual.weather import get_weather, get_venue_city
from src.contextual.squad_impact import compute_team_strength, build_player_impact_scores


def resolve_team_name(name: str) -> str:
    """Resolve short codes (MI, CSK) to full team names."""
    upper = name.upper().strip()
    if upper in TEAM_NAMES:
        return TEAM_NAMES[upper]
    return name.strip()


def main():
    parser = argparse.ArgumentParser(
        description="IPL Match Prediction — Pre-match analysis with Monte Carlo simulation"
    )
    parser.add_argument("team1", help="Team 1 name or short code (e.g., MI, CSK)")
    parser.add_argument("team2", help="Team 2 name or short code")
    parser.add_argument("--venue", default="", help="Venue name")
    parser.add_argument("--scrape", action="store_true", help="Scrape Cricbuzz for playing XI and pitch report")
    parser.add_argument("--weather", action="store_true", help="Fetch live weather data")
    parser.add_argument("--sims", type=int, default=10000, help="Number of Monte Carlo simulations")
    parser.add_argument("--url", default="", help="Cricbuzz match URL (optional, for scraping)")

    args = parser.parse_args()

    team1 = resolve_team_name(args.team1)
    team2 = resolve_team_name(args.team2)
    venue = args.venue

    print(f"\n🏏 IPL Prediction: {team1} vs {team2}")
    if venue:
        print(f"📍 Venue: {venue}")
    print()

    # --- Scrape pre-match data ---
    scraped_data = {}
    if args.scrape:
        print("🔍 Scraping Cricbuzz for pre-match data...")
        scraped_data = scrape_match(team1, team2, args.url or None)
        if scraped_data.get("pitch_report", {}).get("pitch_type"):
            print(f"🏟️  Pitch: {scraped_data['pitch_report']['pitch_type']}")
        if scraped_data.get("playing_xi"):
            for team, xi in scraped_data["playing_xi"].items():
                print(f"👥 {team}: {len(xi)} players")
        print()

    # --- Weather ---
    weather_data = {}
    if args.weather and venue:
        city = get_venue_city(venue)
        print(f"🌤️  Fetching weather for {city}...")
        weather_data = get_weather(city)
        if weather_data.get("rain_risk"):
            print(f"   ⚠️  RAIN RISK: {weather_data['description']}")
            print(f"   🌧️  Rain probability: {weather_data['rain_probability']*100:.0f}%")
            print(f"   ⚡ Match could be affected!")
        if weather_data.get("dew_risk"):
            print(f"   💧 Dew expected (humidity: {weather_data['humidity']}%)")
            print(f"      Teams bowling second may struggle with grip")
        print()

    # --- Playing XI strength (if scraped) ---
    if scraped_data.get("playing_xi"):
        try:
            impact_path = BASE_DIR / "data" / "processed" / "player_impact_scores.json"
            if not impact_path.exists():
                print("📊 Building player impact scores...")
                build_player_impact_scores()

            for team, xi in scraped_data["playing_xi"].items():
                strength = compute_team_strength(xi)
                print(f"💪 {team} XI Strength: {strength['total_strength']:.1f}/100 "
                      f"({strength['star_count']} star players)")
            print()
        except Exception as e:
            print(f"   ⚠️  Could not compute XI strength: {e}\n")

    # --- Monte Carlo Simulation ---
    print(f"🎲 Running {args.sims:,} Monte Carlo simulations...")
    result = simulate_match(team1, team2, venue, n_simulations=args.sims)

    # Add weather context to report
    if weather_data:
        if weather_data.get("rain_risk"):
            result["key_factors"].insert(0,
                f"⚠️ Rain risk ({weather_data['humidity']}% humidity) — match may be shortened/abandoned"
            )
        if weather_data.get("dew_risk") and not weather_data.get("rain_risk"):
            result["key_factors"].append(
                f"💧 Dew expected — bowling second team disadvantaged"
            )

    # Print report
    report = generate_pre_match_report(result)
    print(report)

    # --- Rain warning ---
    if weather_data.get("rain_risk"):
        print("\n⚠️  WEATHER WARNING: High rain probability!")
        print("   If the match is rain-affected, predictions may not hold.")
        print(f"   Current conditions: {weather_data['temp_c']}°C, {weather_data['humidity']}% humidity")
        print(f"   {weather_data['description']}")

    print()


if __name__ == "__main__":
    main()
