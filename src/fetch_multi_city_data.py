"""
Fetch historical PM2.5 and weather data for major Indian metro stations from OpenAQ & Open-Meteo.
Cities: Delhi, Mumbai, Hyderabad, Bengaluru, Kolkata
"""
import os
import time
import requests
import pandas as pd
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("OPENAQ_API_KEY")
HEADERS = {"X-API-Key": API_KEY} if API_KEY else {}

METRO_STATIONS = {
    "delhi": {"location_id": 17, "name": "Delhi R K Puram", "lat": 28.5645, "lon": 77.1740},
    "mumbai": {"location_id": 8118, "name": "Mumbai Bandra", "lat": 19.0596, "lon": 72.8295},
    "hyderabad": {"location_id": 8115, "name": "Hyderabad Sanathnagar", "lat": 17.4564, "lon": 78.4437},
    "bengaluru": {"location_id": 8107, "name": "Bengaluru BTM Layout", "lat": 12.9166, "lon": 77.6101},
    "kolkata": {"location_id": 8121, "name": "Kolkata Rabindra Bharati", "lat": 22.6278, "lon": 88.3804},
}

def get_pm25_sensor_id(location_id):
    if not API_KEY:
        return None
    url = f"https://api.openaq.org/v3/locations/{location_id}/sensors"
    try:
        response = requests.get(url, headers=HEADERS, timeout=10)
        if response.status_code == 200:
            for s in response.json().get("results", []):
                if s.get("parameter", {}).get("name") == "pm25":
                    return s["id"]
    except Exception as e:
        print(f"Error getting sensor info for {location_id}: {e}")
    return None

def fetch_station_pm25(sensor_id, days=180):
    if not sensor_id or not API_KEY:
        return None
    date_to = datetime.now(timezone.utc)
    date_from = date_to - pd.Timedelta(days=days)
    url = f"https://api.openaq.org/v3/sensors/{sensor_id}/hours"
    
    all_records = []
    page = 1
    limit = 1000
    while True:
        params = {
            "datetime_from": date_from.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "datetime_to": date_to.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "limit": limit,
            "page": page,
        }
        res = requests.get(url, headers=HEADERS, params=params)
        if res.status_code != 200:
            break
        results = res.json().get("results", [])
        if not results:
            break
        for r in results:
            dt = r.get("period", {}).get("datetimeFrom", {}).get("utc")
            v = r.get("value")
            if dt and v is not None:
                all_records.append({"datetime": dt, "pm25": v})
        if len(results) < limit or page >= 10:
            break
        page += 1
        time.sleep(0.2)

    if not all_records:
        return None
    df = pd.DataFrame(all_records)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
    return df.sort_values("datetime").drop_duplicates(subset=["datetime"]).reset_index(drop=True)

def fetch_weather_history(lat, lon, start_date, end_date):
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat, "longitude": lon,
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d"),
        "hourly": "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,surface_pressure,precipitation",
        "timezone": "auto",
    }
    res = requests.get(url, params=params)
    if res.status_code != 200:
        return None
    hourly = res.json().get("hourly", {})
    if not hourly:
        return None
    wdf = pd.DataFrame(hourly)
    wdf["datetime"] = pd.to_datetime(wdf["time"], utc=True)
    wdf = wdf.drop(columns=["time"])
    return wdf.sort_values("datetime").reset_index(drop=True)

def main():
    if not API_KEY:
        print("OPENAQ_API_KEY not found in .env. Multi-city fetch requires an OpenAQ API key.")
        return

    os.makedirs("data/raw", exist_ok=True)
    for city_key, info in METRO_STATIONS.items():
        print(f"\n--- Fetching data for {info['name']} ---")
        sensor_id = get_pm25_sensor_id(info["location_id"])
        if not sensor_id:
            print(f"Skipping {city_key}: sensor not found.")
            continue
        
        pm25_df = fetch_station_pm25(sensor_id)
        if pm25_df is None or len(pm25_df) < 100:
            print(f"Insufficient PM2.5 data for {city_key}.")
            continue
        
        pm25_path = f"data/raw/{city_key}_pm25.csv"
        pm25_df.to_csv(pm25_path, index=False)
        print(f"Saved PM2.5 data ({len(pm25_df)} rows) to {pm25_path}")
        
        start_d = pm25_df["datetime"].min()
        end_d = pm25_df["datetime"].max()
        wdf = fetch_weather_history(info["lat"], info["lon"], start_d, end_d)
        if wdf is not None:
            wpath = f"data/raw/{city_key}_weather.csv"
            wdf.to_csv(wpath, index=False)
            print(f"Saved Weather data ({len(wdf)} rows) to {wpath}")

if __name__ == "__main__":
    main()
