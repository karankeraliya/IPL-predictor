"""
Weather Module — Fetch weather data from OpenWeatherMap (free tier).
Used for dew prediction and rain risk assessment.
"""

import os
import requests
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent
load_dotenv(BASE_DIR / ".env")

# IPL venue city coordinates (lat, lon)
VENUE_COORDS = {
    "Mumbai": (19.0760, 72.8777),
    "Bengaluru": (12.9716, 77.5946),
    "Chennai": (13.0827, 80.2707),
    "Kolkata": (22.5726, 88.3639),
    "Delhi": (28.6139, 77.2090),
    "Hyderabad": (17.3850, 78.4867),
    "Mohali": (30.7046, 76.7179),
    "Jaipur": (26.9124, 75.7873),
    "Ahmedabad": (23.0225, 72.5714),
    "Lucknow": (26.8467, 80.9462),
    "Dharamsala": (32.2190, 76.3234),
    "Visakhapatnam": (17.6868, 83.2185),
    "Guwahati": (26.1445, 91.7362),
    "Navi Mumbai": (19.0330, 73.0297),
    "Pune": (18.5204, 73.8567),
}


def get_weather(city: str) -> dict:
    """
    Fetch current weather for an IPL venue city.
    Returns: {temp, humidity, description, wind_speed, dew_risk, rain_risk}
    """
    api_key = os.getenv("OPENWEATHER_API_KEY", "").strip()
    if not api_key:
        print("[Weather] No API key found. Using fallback defaults.")
        return _get_fallback_weather(city)

    # Find coordinates
    coords = None
    for venue_city, coord in VENUE_COORDS.items():
        if venue_city.lower() in city.lower() or city.lower() in venue_city.lower():
            coords = coord
            break

    if not coords:
        print(f"[Weather] Unknown city '{city}', using lat/lon lookup")
        # Try geocoding
        geo_url = f"http://api.openweathermap.org/geo/1.0/direct?q={city},IN&limit=1&appid={api_key}"
        try:
            geo_resp = requests.get(geo_url, timeout=5)
            geo_data = geo_resp.json()
            if geo_data:
                coords = (geo_data[0]["lat"], geo_data[0]["lon"])
        except Exception:
            pass

    if not coords:
        return _get_fallback_weather(city)

    # Fetch weather
    url = (
        f"https://api.openweathermap.org/data/2.5/weather"
        f"?lat={coords[0]}&lon={coords[1]}&appid={api_key}&units=metric"
    )
    try:
        resp = requests.get(url, timeout=5)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        print(f"[Weather] API call failed: {e}")
        return _get_fallback_weather(city)

    temp = data.get("main", {}).get("temp", 25)
    humidity = data.get("main", {}).get("humidity", 60)
    description = data.get("weather", [{}])[0].get("description", "clear")
    wind_speed = data.get("wind", {}).get("speed", 0)

    # Dew risk: high humidity (>70%) + evening temp drop
    dew_risk = humidity > 70

    # Rain risk: look for rain keywords or high humidity
    rain_keywords = ["rain", "drizzle", "thunderstorm", "shower"]
    rain_risk = any(kw in description.lower() for kw in rain_keywords) or humidity > 85

    result = {
        "city": city,
        "temp_c": round(temp, 1),
        "humidity": humidity,
        "description": description,
        "wind_speed_ms": round(wind_speed, 1),
        "dew_risk": dew_risk,
        "rain_risk": rain_risk,
        "dew_score": min(humidity / 100, 1.0),  # 0-1 scale
        "rain_probability": 0.8 if rain_risk else 0.1,
    }

    print(f"[Weather] {city}: {temp}°C, {humidity}% humidity, "
          f"{'☔ Rain risk' if rain_risk else '☀ No rain'}, "
          f"{'💧 Dew likely' if dew_risk else '🌙 No dew'}")

    return result


def _get_fallback_weather(city: str) -> dict:
    """
    Fallback weather data based on typical Indian conditions.
    Used when API key is not set or API fails.
    """
    # Default IPL conditions (March-May, evening matches)
    return {
        "city": city,
        "temp_c": 30.0,
        "humidity": 65,
        "description": "partly cloudy (fallback)",
        "wind_speed_ms": 3.0,
        "dew_risk": True,  # IPL evening matches typically have dew
        "rain_risk": False,
        "dew_score": 0.65,
        "rain_probability": 0.1,
    }


def get_venue_city(venue: str) -> str:
    """Extract city name from venue string."""
    # Common pattern: "Stadium Name, City"
    if "," in venue:
        return venue.split(",")[-1].strip()
    # Try matching known cities
    for city in VENUE_COORDS:
        if city.lower() in venue.lower():
            return city
    return venue


if __name__ == "__main__":
    import sys
    city = sys.argv[1] if len(sys.argv) > 1 else "Mumbai"
    result = get_weather(city)
    print(f"\n{result}")
