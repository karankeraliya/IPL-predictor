"""
Live Match Poller
Scrapes a live Cricbuzz URL periodically to fetch the current mathematical state of the game.
"""

import re
import requests
from bs4 import BeautifulSoup
from src.contextual.match_scraper import HEADERS


def _parse_score_string(score_str: str) -> dict:
    """
    Parses a Cricbuzz score string like 'MI 164-5 (18.2 Ovs)'
    Returns dict: {'team_code': 'MI', 'runs': 164, 'wickets': 5, 'overs': 18.2}
    """
    try:
        # Regex to capture Team Name, Runs, Wickets, Overs
        match = re.search(r"([A-Za-z]+)\s*(\d+)-(\d+)\s*\(([\d\.]+)", score_str)
        if match:
            return {
                "team_code": match.group(1).strip(),
                "runs": int(match.group(2)),
                "wickets": int(match.group(3)),
                "overs": float(match.group(4))
            }
        
        # Edge case: All out without explicit wickets number or trailing overs
        match_allout = re.search(r"([A-Za-z]+)\s*(\d+)\s*", score_str)
        if match_allout:
            return {
                "team_code": match_allout.group(1).strip(),
                "runs": int(match_allout.group(2)),
                "wickets": 10,
                "overs": 20.0
            }
    except Exception as e:
        print(f"Error parsing score: {e}")
    
    return None

def fetch_live_state(live_url: str) -> dict:
    """
    Scrapes Cricbuzz for current match state.
    """
    try:
        resp = requests.get(live_url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
    except Exception as e:
        return {"error": f"Failed to fetch live URL: {e}"}

    soup = BeautifulSoup(resp.text, "html.parser")
    state = {
        "is_live": False,
        "inning": 1,
        "batting_team": None,
        "runs": 0,
        "wickets": 0,
        "overs": 0.0,
        "target": 0,
        "striker": "Unknown",
        "bowler": "Unknown"
    }

    # 1. Fetch main score block
    # `<div class="cb-min-bat-rw">` contains the batting team's score
    bat_div = soup.find("div", class_="cb-min-bat-rw")
    if bat_div:
        state["is_live"] = True
        bat_str = bat_div.find("span", class_="cb-font-20")
        if bat_str:
            parsed = _parse_score_string(bat_str.text)
            if parsed:
                state["batting_team"] = parsed["team_code"]
                state["runs"] = parsed["runs"]
                state["wickets"] = parsed["wickets"]
                state["overs"] = parsed["overs"]

    # 2. Check if it's the second inning by looking for the required target text
    req_div = soup.find("div", class_="cb-text-complete") or soup.find("div", class_="cb-text-inprogress")
    if req_div:
        req_text = req_div.get_text()
        req_match = re.search(r"need (\d+) runs", req_text, re.IGNORECASE)
        if req_match:
            state["inning"] = 2
            # Target = runs currently scored + runs needed
            state["target"] = state["runs"] + int(req_match.group(1))

    # 3. Striker & Bowler (optional, but good for dynamic impact)
    players_div = soup.find_all("div", class_="cb-col cb-col-100 cb-min-itm-rw")
    if players_div and len(players_div) >= 2:
        # Usually Batter is first div, Bowler is second div
        batter_row = players_div[0].find("div", class_="cb-col cb-col-50")
        if batter_row:
            b_name = batter_row.find("a", class_="cb-text-link")
            if b_name: state["striker"] = b_name.get_text()

        bowler_row = players_div[1].find("div", class_="cb-col cb-col-50")
        if bowler_row:
            bw_name = bowler_row.find("a", class_="cb-text-link")
            if bw_name: state["bowler"] = bw_name.get_text()

    # Pre-compute mathematical conveniences
    state["legal_balls_bowled"] = int(state["overs"]) * 6 + int(round((state["overs"] % 1) * 10))
    state["balls_remaining"] = 120 - state["legal_balls_bowled"]
    state["current_run_rate"] = (state["runs"] / state["legal_balls_bowled"]) * 6 if state["legal_balls_bowled"] > 0 else 0
    state["runs_required"] = max(0, state["target"] - state["runs"]) if state["inning"] == 2 else 0
    state["required_run_rate"] = (state["runs_required"] / state["balls_remaining"]) * 6 if (state["inning"] == 2 and state["balls_remaining"] > 0) else 0

    return state


if __name__ == "__main__":
    import sys
    # Example test usage
    url = sys.argv[1] if len(sys.argv) > 1 else "https://www.cricbuzz.com/cricket-scores/1/dummy"
    print(fetch_live_state(url))
