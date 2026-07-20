import os
import math
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("OPENAQ_API_KEY")
HEADERS = {"X-API-Key": API_KEY}

GOA_LAT, GOA_LON = 15.4909, 73.8278

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
    return R * 2 * math.asin(math.sqrt(a))

print("Step 1: Fast 25km search near Panaji...")
url = "https://api.openaq.org/v3/locations"
params = {"coordinates": f"{GOA_LAT},{GOA_LON}", "radius": 25000, "limit": 50}
response = requests.get(url, headers=HEADERS, params=params)
print(f"  Status: {response.status_code}, found: {len(response.json().get('results', []))}")

print("\nStep 2: Widened India-wide search + distance sort...")
params = {"countries_id": 9, "limit": 1000}
response = requests.get(url, headers=HEADERS, params=params)
all_candidates = []
for station in response.json().get("results", []):
    coords = station.get("coordinates", {})
    slat, slon = coords.get("latitude"), coords.get("longitude")
    if slat is None or slon is None:
        continue
    for sensor in station.get("sensors", []):
        if sensor.get("parameter", {}).get("name") == "pm25":
            dist = haversine_km(GOA_LAT, GOA_LON, slat, slon)
            all_candidates.append({
                "location_id": station["id"], "name": station.get("name"),
                "sensor_id": sensor["id"], "distance_km": dist,
            })
            break

all_candidates.sort(key=lambda c: c["distance_km"])
print(f"  Total pm25 candidates: {len(all_candidates)}")
print("  Top 10 closest:")
for c in all_candidates[:10]:
    print(f"    {c['name']} - {c['distance_km']:.1f}km (location_id={c['location_id']}, sensor_id={c['sensor_id']})")

print("\nStep 3: Checking recency of top 10...")
for c in all_candidates[:10]:
    detail_url = f"https://api.openaq.org/v3/locations/{c['location_id']}/sensors"
    detail_resp = requests.get(detail_url, headers=HEADERS)
    if detail_resp.status_code != 200:
        print(f"    {c['name']}: DETAIL FETCH FAILED status={detail_resp.status_code}")
        continue
    found_match = False
    for s in detail_resp.json().get("results", []):
        if s["id"] == c["sensor_id"]:
            found_match = True
            last = (s.get("datetimeLast") or {}).get("utc")
            print(f"    {c['name']}: last={last}")
    if not found_match:
        print(f"    {c['name']}: sensor_id {c['sensor_id']} NOT FOUND in detail response")