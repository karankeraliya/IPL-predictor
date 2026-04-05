"""
Match Scraper — Scrape Cricbuzz for pre-match data.
Gets: playing XI, pitch report, match schedule.
Free, no API key needed.
"""

import re
import json
import requests
from pathlib import Path
from datetime import datetime
from bs4 import BeautifulSoup


BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
SCRAPED_DIR = DATA_DIR / "scraped"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}

# IPL 2026 team short codes → full names
TEAM_NAMES = {
    "MI": "Mumbai Indians",
    "CSK": "Chennai Super Kings",
    "RCB": "Royal Challengers Bengaluru",
    "KKR": "Kolkata Knight Riders",
    "DC": "Delhi Capitals",
    "SRH": "Sunrisers Hyderabad",
    "PBKS": "Punjab Kings",
    "RR": "Rajasthan Royals",
    "GT": "Gujarat Titans",
    "LSG": "Lucknow Super Giants",
}

# Reverse mapping
TEAM_SHORT = {v: k for k, v in TEAM_NAMES.items()}


def scrape_ipl_schedule() -> list[dict]:
    """
    Scrape the current IPL schedule from Cricbuzz.
    Returns list of upcoming match dicts.
    """
    url = "https://www.cricbuzz.com/cricket-series/9237/indian-premier-league-2026/matches"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
    except Exception as e:
        print(f"[Scraper] Failed to fetch schedule: {e}")
        return []

    soup = BeautifulSoup(resp.text, "html.parser")
    matches = []

    # Look for match cards
    match_cards = soup.find_all("div", class_=re.compile("cb-col-100.*cb-col.*cb-mtch-lst"))
    for card in match_cards:
        try:
            title_el = card.find("a", class_=re.compile("text-hvr-underline"))
            if not title_el:
                continue
            title = title_el.get_text(strip=True)
            link = title_el.get("href", "")

            venue_el = card.find("div", class_=re.compile("text-gray"))
            venue = venue_el.get_text(strip=True) if venue_el else ""

            date_el = card.find("span", class_=re.compile("schedule-date"))
            date_str = date_el.get("timestamp", "") if date_el else ""

            matches.append({
                "title": title,
                "url": f"https://www.cricbuzz.com{link}" if link.startswith("/") else link,
                "venue": venue,
                "date": date_str,
            })
        except Exception:
            continue

    print(f"[Scraper] Found {len(matches)} matches in schedule")
    return matches


def scrape_playing_xi(match_url: str) -> dict:
    """
    Scrape playing XI from a Cricbuzz match page.
    Returns: {team1_name: [players], team2_name: [players]}
    """
    try:
        resp = requests.get(match_url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
    except Exception as e:
        print(f"[Scraper] Failed to fetch match page: {e}")
        return {}

    soup = BeautifulSoup(resp.text, "html.parser")
    playing_xi = {}

    # Look for player list sections
    team_sections = soup.find_all("div", class_=re.compile("cb-col.*cb-play11-lft-col"))
    if not team_sections:
        # Try alternate structure
        team_sections = soup.find_all("div", class_=re.compile("cb-minfo-tm"))

    for section in team_sections:
        team_name_el = section.find("span", class_=re.compile("cb-team"))
        if not team_name_el:
            team_name_el = section.find("a")
        if not team_name_el:
            continue

        team_name = team_name_el.get_text(strip=True)
        players = []

        player_els = section.find_all("a", class_=re.compile("cb-player"))
        if not player_els:
            player_els = section.find_all("div", class_=re.compile("cb-col-50"))

        for pel in player_els:
            name = pel.get_text(strip=True)
            if name and len(name) > 2:
                players.append(name)

        if players:
            playing_xi[team_name] = players[:11]  # Only XI

    print(f"[Scraper] Playing XI: {', '.join(f'{k} ({len(v)})' for k, v in playing_xi.items())}")
    return playing_xi


def scrape_pitch_report(match_url: str) -> dict:
    """
    Scrape pitch report from a Cricbuzz match preview.
    Returns: {description, pitch_type, toss_advice}
    """
    # Try match commentary/preview page
    preview_url = match_url.replace("/live-cricket-scores/", "/cricket-match-facts/")
    try:
        resp = requests.get(preview_url, headers=HEADERS, timeout=10)
        resp.raise_for_status()
    except Exception as e:
        try:
            resp = requests.get(match_url, headers=HEADERS, timeout=10)
            resp.raise_for_status()
        except Exception as e2:
            print(f"[Scraper] Failed to fetch pitch report: {e2}")
            return {"description": "Not available", "pitch_type": "unknown"}

    soup = BeautifulSoup(resp.text, "html.parser")
    text = soup.get_text().lower()

    # Extract pitch keywords
    pitch_info = {"description": "", "pitch_type": "balanced", "toss_advice": ""}

    if "batting paradise" in text or "flat track" in text or "batting-friendly" in text:
        pitch_info["pitch_type"] = "batting_friendly"
        pitch_info["toss_advice"] = "bat_first"
    elif "seam" in text or "pace" in text or "bounce" in text or "green" in text:
        pitch_info["pitch_type"] = "pace_friendly"
        pitch_info["toss_advice"] = "bowl_first"
    elif "spin" in text or "turning" in text or "slow" in text or "dusty" in text:
        pitch_info["pitch_type"] = "spin_friendly"
        pitch_info["toss_advice"] = "bat_first"
    elif "dew" in text:
        pitch_info["pitch_type"] = "dew_factor"
        pitch_info["toss_advice"] = "bowl_first"

    print(f"[Scraper] Pitch: {pitch_info['pitch_type']}")
    return pitch_info


def save_scraped_data(match_title: str, data: dict):
    """Save scraped data for a match to JSON."""
    SCRAPED_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r'[^\w\s-]', '', match_title).strip().replace(' ', '_')[:50]
    timestamp = datetime.now().strftime("%Y%m%d_%H%M")
    path = SCRAPED_DIR / f"{safe_name}_{timestamp}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)
    print(f"[Scraper] Saved → {path}")
    return path


def scrape_match(team1: str, team2: str, match_url: str = None) -> dict:
    """
    Full scrape pipeline for a single match.
    Returns dict with playing_xi, pitch_report.
    """
    result = {
        "team1": team1,
        "team2": team2,
        "scraped_at": datetime.now().isoformat(),
        "playing_xi": {},
        "pitch_report": {},
    }

    if match_url:
        result["playing_xi"] = scrape_playing_xi(match_url)
        result["pitch_report"] = scrape_pitch_report(match_url)
    else:
        print(f"[Scraper] No match URL provided. Searching schedule...")
        schedule = scrape_ipl_schedule()
        for match in schedule:
            title = match.get("title", "").lower()
            if (team1.lower() in title or TEAM_SHORT.get(team1, "").lower() in title) and \
               (team2.lower() in title or TEAM_SHORT.get(team2, "").lower() in title):
                print(f"[Scraper] Found match: {match['title']}")
                match_url = match["url"]
                result["playing_xi"] = scrape_playing_xi(match_url)
                result["pitch_report"] = scrape_pitch_report(match_url)
                break

    # Save
    save_scraped_data(f"{team1}_vs_{team2}", result)
    return result


if __name__ == "__main__":
    import sys
    if len(sys.argv) >= 3:
        scrape_match(sys.argv[1], sys.argv[2],
                     sys.argv[3] if len(sys.argv) > 3 else None)
    else:
        print("Usage: python match_scraper.py 'Mumbai Indians' 'Chennai Super Kings' [match_url]")
