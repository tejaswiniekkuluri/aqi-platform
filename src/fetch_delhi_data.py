"""
Fetch real historical PM2.5 data for R K Puram, Delhi - DPCC (station 17) from OpenAQ v3.
Pulls the FULL available history (auto-detected from sensor metadata).
Saves hourly PM2.5 readings to data/raw/delhi_rkpuram_pm25.csv
"""
import os
import time
import requests
import pandas as pd
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("OPENAQ_API_KEY")
if not API_KEY:
    raise ValueError("OPENAQ_API_KEY not found in .env file.")

HEADERS = {"X-API-Key": API_KEY}
LOCATION_ID = 17  # R K Puram, Delhi - DPCC
TARGET_PARAM = "pm25"

def get_sensor_info(location_id, parameter_name):
    """Find the sensor ID and available date range for a given parameter at a station."""
    url = f"https://api.openaq.org/v3/locations/{location_id}/sensors"
    response = requests.get(url, headers=HEADERS)
    print(f"[get_sensor_info] Status: {response.status_code}")
    if response.status_code != 200:
        print(response.text)
        return None, None, None

    sensors = response.json().get("results", [])
    for sensor in sensors:
        if sensor.get("parameter", {}).get("name") == parameter_name:
            first = sensor.get("datetimeFirst", {}).get("utc")
            last = sensor.get("datetimeLast", {}).get("utc")
            print(f"Found sensor {sensor['id']} for {parameter_name}")
            print(f"Data available (UTC) from: {first} to: {last}")
            return sensor["id"], first, last

    print(f"No sensor found for parameter '{parameter_name}' at location {location_id}")
    return None, None, None

def fetch_hourly_data(sensor_id, date_from, date_to):
    """Fetch hourly measurements for a sensor across a date range, handling pagination."""
    url = f"https://api.openaq.org/v3/sensors/{sensor_id}/hours"
    all_records = []
    page = 1
    limit = 1000

    while True:
        params = {
            "datetime_from": date_from,
            "datetime_to": date_to,
            "limit": limit,
            "page": page,
        }
        response = requests.get(url, headers=HEADERS, params=params)

        if response.status_code != 200:
            print(f"ERROR on page {page}: {response.status_code}")
            print(response.text)
            break

        data = response.json()
        results = data.get("results", [])

        if not results:
            break

        for r in results:
            period = r.get("period", {})
            dt_from = period.get("datetimeFrom", {}).get("utc")
            value = r.get("value")
            all_records.append({"datetime": dt_from, "pm25": value})

        print(f"Page {page}: got {len(results)} records (total so far: {len(all_records)})")

        if len(results) < limit:
            break

        page += 1
        time.sleep(0.3)  # be polite to the API

    return all_records

def main():
    sensor_id, date_first, date_last = get_sensor_info(LOCATION_ID, TARGET_PARAM)
    if sensor_id is None:
        print("Cannot proceed without a valid sensor ID.")
        return

    print(f"\nFetching FULL history from {date_first} to {date_last}...\n")

    records = fetch_hourly_data(sensor_id, date_first, date_last)

    if not records:
        print("No records fetched. Check date range or sensor ID.")
        return

    df = pd.DataFrame(records)
    df = df.dropna(subset=["pm25"])
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.sort_values("datetime").drop_duplicates(subset=["datetime"])

    os.makedirs("data/raw", exist_ok=True)
    output_path = "data/raw/delhi_rkpuram_pm25.csv"
    df.to_csv(output_path, index=False)

    print(f"\nSaved {len(df)} rows to {output_path}")
    print(f"Date range: {df['datetime'].min()} to {df['datetime'].max()}")
    print(f"\nFirst 5 rows:\n{df.head()}")
    print(f"\nPM2.5 stats:\n{df['pm25'].describe()}")

if __name__ == "__main__":
    main()