"""
Find real air quality monitoring stations in Delhi using OpenAQ v3 API.
Run this first to get real location IDs before pulling any measurement data.
"""
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OPENAQ_API_KEY")
if not API_KEY:
    raise ValueError("OPENAQ_API_KEY not found in .env file. Check Step 4.")

BASE_URL = "https://api.openaq.org/v3/locations"
HEADERS = {"X-API-Key": API_KEY}

# Delhi center coordinates, 25km radius (max allowed by OpenAQ v3)
DELHI_LAT = 28.6139
DELHI_LON = 77.2090
RADIUS_METERS = 25000

def find_delhi_stations():
    params = {
        "coordinates": f"{DELHI_LAT},{DELHI_LON}",
        "radius": RADIUS_METERS,
        "limit": 100,
    }
    response = requests.get(BASE_URL, headers=HEADERS, params=params)

    print(f"Status code: {response.status_code}")

    if response.status_code != 200:
        print("ERROR response body:")
        print(response.text)
        return

    data = response.json()
    results = data.get("results", [])
    print(f"\nFound {len(results)} stations near Delhi\n")
    print(f"{'ID':<10}{'Name':<40}{'Parameters'}")
    print("-" * 90)

    for station in results:
        station_id = station.get("id")
        name = station.get("name", "Unknown")
        sensors = station.get("sensors", [])
        params_list = [s.get("parameter", {}).get("name", "?") for s in sensors]
        print(f"{station_id:<10}{name:<40}{', '.join(params_list)}")

if __name__ == "__main__":
    find_delhi_stations()