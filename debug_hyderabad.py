import os
import requests
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("OPENAQ_API_KEY")
HEADERS = {"X-API-Key": API_KEY}

geo_url = "https://geocoding-api.open-meteo.com/v1/search"
geo_resp = requests.get(geo_url, params={"name": "Hyderabad", "count": 5, "country": "IN"})
print("Geocode status:", geo_resp.status_code)
print(geo_resp.json())

geo = geo_resp.json()["results"][0]
lat, lon = geo["latitude"], geo["longitude"]
print(f"\nUsing coordinates: {lat}, {lon}")

for radius in [25000, 50000, 100000]:
    url = "https://api.openaq.org/v3/locations"
    params = {"coordinates": f"{lat},{lon}", "radius": radius, "limit": 20}
    response = requests.get(url, headers=HEADERS, params=params)

    parsed = response.json()
    print(f"\nRadius {radius}m: status={response.status_code}, response type={type(parsed)}")

    if not isinstance(parsed, dict):
        print(f"  UNEXPECTED response (not a dict): {parsed}")
        continue

    results = parsed.get("results", [])
    print(f"  Found {len(results)} stations")
    for station in results[:10]:
        sensors = station.get("sensors", [])
        params_list = [s.get("parameter", {}).get("name") for s in sensors]
        print(f"  ID={station.get('id')} {station.get('name')} - {params_list}")