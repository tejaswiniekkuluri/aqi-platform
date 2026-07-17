"""
Check which Delhi-area stations have PM2.5 sensors that are ACTIVELY reporting
recent data (not stations that went offline years ago).
"""
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OPENAQ_API_KEY")
HEADERS = {"X-API-Key": API_KEY}

# Candidate station IDs from our earlier find_stations.py output
CANDIDATE_STATIONS = {
    17: "R K Puram, Delhi - DPCC",
    50: "Punjabi Bagh, Delhi - DPCC",
    103: "Income Tax Office, Delhi - CPCB",
    235: "Anand Vihar, New Delhi - DPCC",
    236: "Mandir Marg, Delhi - DPCC",
    431: "IHBAS, Delhi - CPCB",
    5404: "Pusa, Delhi - IMD",
    5509: "Anand Vihar, Delhi - DPCC",
    5540: "Punjabi Bagh, Delhi - DPCC",
    5541: "Burari Crossing, New Delhi - IMD",
    5570: "Aya Nagar, New Delhi - IMD",
    5581: "Pusa, New Delhi - IMD",
    5586: "Sirifort, Delhi - CPCB",
    5610: "North Campus, DU, Delhi - IMD",
    5613: "ITO, New Delhi",
    5622: "NSIT Dwarka, Delhi - CPCB",
    5626: "DTU, New Delhi - CPCB",
}

def check_station(location_id, name):
    url = f"https://api.openaq.org/v3/locations/{location_id}/sensors"
    response = requests.get(url, headers=HEADERS)

    if response.status_code != 200:
        print(f"{location_id:<8}{name:<35}ERROR {response.status_code}")
        return

    sensors = response.json().get("results", [])
    for sensor in sensors:
        if sensor.get("parameter", {}).get("name") == "pm25":
            last = sensor.get("datetimeLast", {})
            last_local = last.get("local", "N/A") if last else "N/A"
            first = sensor.get("datetimeFirst", {})
            first_local = first.get("local", "N/A") if first else "N/A"
            print(f"{location_id:<8}{name:<35}sensor={sensor['id']:<8}from={first_local:<25}to={last_local}")
            return

    print(f"{location_id:<8}{name:<35}NO PM25 SENSOR FOUND")

def main():
    print(f"{'ID':<8}{'Name':<35}{'PM2.5 sensor info'}")
    print("-" * 110)
    for loc_id, name in CANDIDATE_STATIONS.items():
        check_station(loc_id, name)

if __name__ == "__main__":
    main()