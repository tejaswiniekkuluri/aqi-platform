"""
LLM Attribution Agent: explains WHY PM2.5 is at its current/forecasted level
by feeding recent data + forecast into Gemini and asking for a plain-language,
evidence-based explanation citing likely contributing factors.
"""
import os
import pandas as pd
from google import genai
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY not found in .env file.")

client = genai.Client(api_key=GEMINI_API_KEY)

def build_context(df, current_idx):
    """Pull recent readings + weather to give the LLM real grounding data."""
    row = df.iloc[current_idx]
    recent = df.iloc[max(0, current_idx - 24):current_idx + 1]

    context = {
        "current_pm25": round(row["pm25"], 1),
        "current_time": row["datetime"].strftime("%A, %I:%M %p"),
        "temperature_c": round(row["temperature_2m"], 1),
        "humidity_pct": round(row["relative_humidity_2m"], 1),
        "wind_speed_kmh": round(row["wind_speed_10m"], 1),
        "wind_direction_deg": round(row["wind_direction_10m"], 1),
        "24h_avg_pm25": round(recent["pm25"].mean(), 1),
        "24h_min_pm25": round(recent["pm25"].min(), 1),
        "24h_max_pm25": round(recent["pm25"].max(), 1),
        "is_weekend": row["datetime"].dayofweek >= 5,
        "hour_of_day": row["datetime"].hour,
    }
    return context

def generate_attribution(context, forecast_24h=None):
    prompt = f"""You are an air quality analyst for Delhi, India. Based on the following REAL sensor and weather data, explain in plain, non-technical language why PM2.5 pollution is at its current level and what's likely driving it.

CURRENT CONDITIONS (R K Puram station, Delhi):
- PM2.5 right now: {context['current_pm25']} µg/m³
- Time: {context['current_time']}
- Temperature: {context['temperature_c']}°C
- Humidity: {context['humidity_pct']}%
- Wind speed: {context['wind_speed_kmh']} km/h
- Wind direction: {context['wind_direction_deg']}°
- Past 24h average: {context['24h_avg_pm25']} µg/m³ (range: {context['24h_min_pm25']}-{context['24h_max_pm25']})
- Is weekend: {context['is_weekend']}
- Hour of day: {context['hour_of_day']}:00

{"24-hour forecast: " + str(forecast_24h) + " µg/m³" if forecast_24h else ""}

Write a short explanation (3-4 sentences) covering:
1. Whether current pollution is low/moderate/high/severe (use Indian AQI/CPCB standard categories based on PM2.5 concentration)
2. The most likely contributing factors given the time of day, wind conditions, and weekday/weekend pattern (e.g. low wind speed traps pollutants, rush hour traffic, weekend vs weekday activity levels)
3. A simple, practical health recommendation for the general public

Be specific and reference the actual numbers given. Do not make up data not provided above."""

    response = client.models.generate_content(
        model="gemini-flash-latest",
        contents=prompt,
    )
    return response.text

def main():
    # Load the same merged dataset used for training
    pm25 = pd.read_csv("data/raw/delhi_rkpuram_pm25.csv")
    weather = pd.read_csv("data/raw/delhi_weather.csv")

    pm25["datetime"] = pd.to_datetime(pm25["datetime"], utc=True)
    weather["datetime"] = pd.to_datetime(weather["datetime"], utc=True)

    df = pm25.merge(weather, on="datetime", how="inner").sort_values("datetime").reset_index(drop=True)

    # Use the most recent row as "current conditions"
    latest_idx = len(df) - 1
    context = build_context(df, latest_idx)

    print("Context sent to LLM:")
    for k, v in context.items():
        print(f"  {k}: {v}")

    print("\nGenerating attribution explanation...\n")
    explanation = generate_attribution(context)

    print("="*60)
    print("ATTRIBUTION EXPLANATION")
    print("="*60)
    print(explanation)

if __name__ == "__main__":
    main()
    