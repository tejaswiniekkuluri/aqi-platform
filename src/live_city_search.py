"""
Live city search: find any Indian city's nearest real air quality station,
pull recent real data, and compute a quick trend-based forecast.
"""
import os
import math
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("OPENAQ_API_KEY")
HEADERS = {"X-API-Key": API_KEY}

STATE_TO_CITY_FALLBACK = {
    "goa": {"name": "Panaji", "lat": 15.4909, "lon": 73.8278, "admin1": "Goa"},
    "kerala": {"name": "Kochi", "lat": 9.9312, "lon": 76.2673, "admin1": "Kerala"},
    "punjab": {"name": "Chandigarh", "lat": 30.7333, "lon": 76.7794, "admin1": "Punjab"},
    "rajasthan": {"name": "Jaipur", "lat": 26.9124, "lon": 75.7873, "admin1": "Rajasthan"},
    "gujarat": {"name": "Ahmedabad", "lat": 23.0225, "lon": 72.5714, "admin1": "Gujarat"},
    "maharashtra": {"name": "Mumbai", "lat": 19.0760, "lon": 72.8777, "admin1": "Maharashtra"},
    "karnataka": {"name": "Bangalore", "lat": 12.9716, "lon": 77.5946, "admin1": "Karnataka"},
    "tamil nadu": {"name": "Chennai", "lat": 13.0827, "lon": 80.2707, "admin1": "Tamil Nadu"},
    "west bengal": {"name": "Kolkata", "lat": 22.5726, "lon": 88.3639, "admin1": "West Bengal"},
    "uttar pradesh": {"name": "Lucknow", "lat": 26.8467, "lon": 80.9462, "admin1": "Uttar Pradesh"},
    "bihar": {"name": "Patna", "lat": 25.5941, "lon": 85.1376, "admin1": "Bihar"},
    "odisha": {"name": "Bhubaneswar", "lat": 20.2961, "lon": 85.8245, "admin1": "Odisha"},
    "assam": {"name": "Guwahati", "lat": 26.1445, "lon": 91.7362, "admin1": "Assam"},
    "telangana": {"name": "Hyderabad", "lat": 17.3850, "lon": 78.4867, "admin1": "Telangana"},
    "andhra pradesh": {"name": "Vijayawada", "lat": 16.5062, "lon": 80.6480, "admin1": "Andhra Pradesh"},
    "madhya pradesh": {"name": "Bhopal", "lat": 23.2599, "lon": 77.4126, "admin1": "Madhya Pradesh"},
    "haryana": {"name": "Chandigarh", "lat": 30.7333, "lon": 76.7794, "admin1": "Haryana"},
    "jharkhand": {"name": "Ranchi", "lat": 23.3441, "lon": 85.3096, "admin1": "Jharkhand"},
    "chhattisgarh": {"name": "Raipur", "lat": 21.2514, "lon": 81.6296, "admin1": "Chhattisgarh"},
    "uttarakhand": {"name": "Dehradun", "lat": 30.3165, "lon": 78.0322, "admin1": "Uttarakhand"},
    "himachal pradesh": {"name": "Shimla", "lat": 31.1048, "lon": 77.1734, "admin1": "Himachal Pradesh"},
}

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    return R * 2 * math.asin(math.sqrt(a))

def geocode_city(city_name):
    search_key = city_name.strip().lower()
    if search_key in STATE_TO_CITY_FALLBACK:
        fb = STATE_TO_CITY_FALLBACK[search_key]
        return {
            "name": fb["name"], "lat": fb["lat"], "lon": fb["lon"], "admin1": fb["admin1"],
            "note": f"Showing {fb['name']} (major city for {city_name.title()})"
        }

    url = "https://geocoding-api.open-meteo.com/v1/search"
    params = {"name": city_name.strip(), "count": 10, "language": "en"}
    response = requests.get(url, params=params)
    if response.status_code != 200:
        return None
    results = response.json().get("results", [])
    if not results:
        return None
    india_results = [r for r in results if r.get("country_code") == "IN"]
    if not india_results:
        return None
    top = india_results[0]
    return {"name": top["name"], "lat": top["latitude"], "lon": top["longitude"], "admin1": top.get("admin1", "")}

def find_nearest_active_station(lat, lon):
    all_candidates = []

    url = "https://api.openaq.org/v3/locations"
    params = {"coordinates": f"{lat},{lon}", "radius": 25000, "limit": 50}
    response = requests.get(url, headers=HEADERS, params=params)
    if response.status_code == 200:
        for station in response.json().get("results", []):
            coords = station.get("coordinates", {})
            slat, slon = coords.get("latitude"), coords.get("longitude")
            if slat is None or slon is None:
                continue
            for sensor in station.get("sensors", []):
                if sensor.get("parameter", {}).get("name") == "pm25":
                    all_candidates.append({
                        "location_id": station["id"], "name": station.get("name", "Unknown"),
                        "sensor_id": sensor["id"], "lat": slat, "lon": slon,
                        "distance_km": haversine_km(lat, lon, slat, slon),
                    })
                    break

    if not all_candidates:
        params = {"countries_id": 9, "limit": 1000}
        response = requests.get(url, headers=HEADERS, params=params)
        if response.status_code == 200:
            for station in response.json().get("results", []):
                coords = station.get("coordinates", {})
                slat, slon = coords.get("latitude"), coords.get("longitude")
                if slat is None or slon is None:
                    continue
                for sensor in station.get("sensors", []):
                    if sensor.get("parameter", {}).get("name") == "pm25":
                        all_candidates.append({
                            "location_id": station["id"], "name": station.get("name", "Unknown"),
                            "sensor_id": sensor["id"], "lat": slat, "lon": slon,
                            "distance_km": haversine_km(lat, lon, slat, slon),
                        })
                        break

    if not all_candidates:
        return None

    all_candidates.sort(key=lambda c: c["distance_km"])
    top_candidates = all_candidates[:15]

    for c in top_candidates:
        detail_url = f"https://api.openaq.org/v3/locations/{c['location_id']}/sensors"
        try:
            detail_resp = requests.get(detail_url, headers=HEADERS, timeout=10)
        except requests.RequestException:
            continue
        if detail_resp.status_code != 200:
            continue
        for s in detail_resp.json().get("results", []):
            if s["id"] == c["sensor_id"]:
                last = (s.get("datetimeLast") or {}).get("utc")
                if last:
                    last_dt = pd.to_datetime(last)
                    days_old = (pd.Timestamp.now(tz="UTC") - last_dt).days
                    if days_old <= 30:  # only accept reasonably recent data
                        c["last_reading"] = last_dt
                        return c  # first close-enough AND recent-enough station wins

    return None  # nothing nearby had recent data

def fetch_recent_pm25(sensor_id, hours=72):
    url = f"https://api.openaq.org/v3/sensors/{sensor_id}/hours"
    date_to = datetime.now(timezone.utc)
    date_from = date_to - timedelta(hours=hours + 24)
    params = {
        "datetime_from": date_from.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "datetime_to": date_to.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "limit": 1000,
    }
    response = requests.get(url, headers=HEADERS, params=params)
    if response.status_code != 200:
        return None
    records = []
    for r in response.json().get("results", []):
        dt = r.get("period", {}).get("datetimeFrom", {}).get("utc")
        val = r.get("value")
        if dt and val is not None:
            records.append({"datetime": pd.to_datetime(dt), "pm25": val})
    if not records:
        return None
    return pd.DataFrame(records).sort_values("datetime").reset_index(drop=True)

def fetch_current_weather(lat, lon):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat, "longitude": lon,
        "current": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,surface_pressure",
        "timezone": "auto",
    }
    response = requests.get(url, params=params)
    if response.status_code != 200:
        return None
    return response.json().get("current", {})

def quick_trend_forecast(pm25_df, horizons=(24, 48, 72)):
    if len(pm25_df) < 6:
        current = pm25_df["pm25"].iloc[-1]
        return {h: current for h in horizons}, "persistence (insufficient data for trend)"

    recent = pm25_df.tail(48).copy()
    recent["hours_elapsed"] = (recent["datetime"] - recent["datetime"].iloc[0]).dt.total_seconds() / 3600
    coeffs = np.polyfit(recent["hours_elapsed"], recent["pm25"], deg=1)
    slope = coeffs[0]
    current_pm25 = recent["pm25"].iloc[-1]

    forecasts = {}
    for h in horizons:
        damping = 1.0 if h <= 24 else (0.6 if h <= 48 else 0.4)
        projected = current_pm25 + slope * h * damping
        forecasts[h] = max(0, projected)

    return forecasts, "linear trend (last 48h, dampened)"

def get_live_city_data(city_name):
    geo = geocode_city(city_name)
    if geo is None:
        return {"error": f"Could not find '{city_name}' in India. Try a different spelling, or search a nearby major city instead."}

    station = find_nearest_active_station(geo["lat"], geo["lon"])
    if station is None:
        return {"error": f"No active air quality monitoring station with recent data found near {geo['name']}. This location isn't currently well-covered by CPCB/OpenAQ monitoring."}

    pm25_df = fetch_recent_pm25(station["sensor_id"], hours=72)
    if pm25_df is None or len(pm25_df) == 0:
        return {"error": f"Found station '{station['name']}' near {geo['name']}, but couldn't retrieve its recent data."}

    weather = fetch_current_weather(geo["lat"], geo["lon"])
    forecasts, method = quick_trend_forecast(pm25_df)

    return {
        "city_searched": city_name,
        "resolved_location": geo["name"],
        "admin1": geo["admin1"],
        "note": geo.get("note"),
        "station_name": station["name"],
        "lat": station["lat"],
        "lon": station["lon"],
        "distance_km": station["distance_km"],
        "current_pm25": pm25_df["pm25"].iloc[-1],
        "current_time": pm25_df["datetime"].iloc[-1],
        "recent_data": pm25_df,
        "weather": weather,
        "forecasts": forecasts,
        "forecast_method": method,
    }