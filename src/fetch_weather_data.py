"""
Fetch historical weather data for R K Puram, Delhi coordinates from Open-Meteo
(free, no API key needed). Matches the same date range as our PM2.5 data.
Saves to data/raw/delhi_weather.csv
"""
import pandas as pd
import openmeteo_requests
import requests_cache
from retry_requests import retry

# R K Puram, Delhi approximate coordinates
LATITUDE = 28.5645
LONGITUDE = 77.1740

# Set up the Open-Meteo client with caching and retry
cache_session = requests_cache.CachedSession('.cache', expire_after=3600)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

def fetch_weather():
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "start_date": "2025-02-18",
        "end_date": "2026-07-16",
        "hourly": [
            "temperature_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "wind_direction_10m",
            "surface_pressure",
            "precipitation",
        ],
        "timezone": "Asia/Kolkata",
    }

    responses = openmeteo.weather_api(url, params=params)
    response = responses[0]

    hourly = response.Hourly()
    hourly_data = {
        "datetime": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left",
        ),
        "temperature_2m": hourly.Variables(0).ValuesAsNumpy(),
        "relative_humidity_2m": hourly.Variables(1).ValuesAsNumpy(),
        "wind_speed_10m": hourly.Variables(2).ValuesAsNumpy(),
        "wind_direction_10m": hourly.Variables(3).ValuesAsNumpy(),
        "surface_pressure": hourly.Variables(4).ValuesAsNumpy(),
        "precipitation": hourly.Variables(5).ValuesAsNumpy(),
    }

    df = pd.DataFrame(hourly_data)
    df.to_csv("data/raw/delhi_weather.csv", index=False)
    print(f"Saved {len(df)} rows to data/raw/delhi_weather.csv")
    print(f"Date range: {df['datetime'].min()} to {df['datetime'].max()}")
    print(f"\nFirst 5 rows:\n{df.head()}")

if __name__ == "__main__":
    fetch_weather()