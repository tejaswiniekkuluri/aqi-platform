"""
Urban Air Quality Intelligence Platform - Streamlit Citizen Interface
Stage 1: Core forecast display
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import datetime, timedelta

st.set_page_config(page_title="Delhi Air Quality Intelligence", page_icon="🌫️", layout="wide")

# ---------- Load data and models (cached so it only runs once) ----------
@st.cache_data
def load_data():
    pm25 = pd.read_csv("data/raw/delhi_rkpuram_pm25.csv")
    weather = pd.read_csv("data/raw/delhi_weather.csv")
    pm25["datetime"] = pd.to_datetime(pm25["datetime"], utc=True)
    weather["datetime"] = pd.to_datetime(weather["datetime"], utc=True)
    df = pm25.merge(weather, on="datetime", how="inner").sort_values("datetime").reset_index(drop=True)
    return df

@st.cache_resource
def load_models():
    models = {}
    for horizon in [24, 48, 72]:
        models[horizon] = joblib.load(f"models/xgb_pm25_{horizon}h.pkl")
    return models

def get_aqi_category(pm25_value):
    """Indian CPCB AQI categories based on PM2.5 (simplified breakpoints)."""
    if pm25_value <= 30:
        return "Good", "#00e400"
    elif pm25_value <= 60:
        return "Satisfactory", "#a3ff00"
    elif pm25_value <= 90:
        return "Moderate", "#ffff00"
    elif pm25_value <= 120:
        return "Poor", "#ff7e00"
    elif pm25_value <= 250:
        return "Very Poor", "#ff0000"
    else:
        return "Severe", "#7e0023"

def build_features_for_latest(df):
    """Build the same feature set used in training, for the most recent row."""
    df = df.copy()
    df["hour"] = df["datetime"].dt.hour
    df["day_of_week"] = df["datetime"].dt.dayofweek
    df["month"] = df["datetime"].dt.month
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    for lag in [1, 2, 3, 6, 12, 24, 48]:
        df[f"pm25_lag_{lag}"] = df["pm25"].shift(lag)

    df["pm25_roll_mean_24"] = df["pm25"].shift(1).rolling(24).mean()
    df["pm25_roll_std_24"] = df["pm25"].shift(1).rolling(24).std()
    df["pm25_roll_mean_72"] = df["pm25"].shift(1).rolling(72).mean()

    return df.iloc[[-1]]  # latest row only

FEATURE_COLS = [
    "hour", "day_of_week", "month", "is_weekend",
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
    "wind_direction_10m", "surface_pressure", "precipitation",
    "pm25_lag_1", "pm25_lag_2", "pm25_lag_3", "pm25_lag_6",
    "pm25_lag_12", "pm25_lag_24", "pm25_lag_48",
    "pm25_roll_mean_24", "pm25_roll_std_24", "pm25_roll_mean_72",
]

# ---------- App layout ----------
st.title("🌫️ Delhi Air Quality Intelligence")
st.caption("Real-time PM2.5 monitoring and 24-72 hour forecasts for R K Puram, Delhi — powered by real CPCB station data")

df = load_data()
models = load_models()

latest = df.iloc[-1]
current_pm25 = latest["pm25"]
current_time = latest["datetime"]
category, color = get_aqi_category(current_pm25)

# Current conditions
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Current PM2.5", f"{current_pm25:.1f} µg/m³")
with col2:
    st.markdown(f"**Category:** <span style='color:{color}; font-size:24px'>{category}</span>", unsafe_allow_html=True)
with col3:
    st.metric("Last updated", current_time.strftime("%d %b, %I:%M %p"))

st.divider()

# Forecast section
st.subheader("Forecast")
latest_features = build_features_for_latest(df)
X_latest = latest_features[FEATURE_COLS]

forecast_results = []
for horizon in [24, 48, 72]:
    delta_pred = models[horizon].predict(X_latest)[0]
    forecasted_pm25 = current_pm25 + delta_pred
    forecasted_pm25 = max(0, forecasted_pm25)  # PM2.5 can't be negative
    fcat, fcolor = get_aqi_category(forecasted_pm25)
    forecast_time = current_time + timedelta(hours=horizon)
    forecast_results.append({
        "horizon": horizon,
        "time": forecast_time,
        "pm25": forecasted_pm25,
        "category": fcat,
        "color": fcolor,
    })

fcols = st.columns(3)
for i, result in enumerate(forecast_results):
    with fcols[i]:
        st.markdown(f"**+{result['horizon']}h** ({result['time'].strftime('%d %b, %I %p')})")
        st.markdown(f"<span style='font-size:28px'>{result['pm25']:.1f} µg/m³</span>", unsafe_allow_html=True)
        st.markdown(f"<span style='color:{result['color']}'>{result['category']}</span>", unsafe_allow_html=True)

st.divider()

# Recent trend chart
st.subheader("Last 7 Days")
recent = df[df["datetime"] >= df["datetime"].max() - timedelta(days=7)]
st.line_chart(recent.set_index("datetime")["pm25"])

st.divider()

# ---------- Map ----------
import folium
from streamlit_folium import st_folium

st.subheader("Station Location")
RKPURAM_LAT, RKPURAM_LON = 28.5645, 77.1740

m = folium.Map(location=[RKPURAM_LAT, RKPURAM_LON], zoom_start=13)
folium.CircleMarker(
    location=[RKPURAM_LAT, RKPURAM_LON],
    radius=15,
    popup=f"R K Puram, Delhi\nPM2.5: {current_pm25:.1f} µg/m³\n{category}",
    color=color,
    fill=True,
    fill_color=color,
    fill_opacity=0.7,
).add_to(m)
st_folium(m, width=None, height=400)

st.divider()

# ---------- Health advisory ----------
st.subheader("Health Advisory")

advisory_map = {
    "Good": "Air quality is satisfactory. Enjoy outdoor activities as usual.",
    "Satisfactory": "Air quality is acceptable. Sensitive individuals may experience minor discomfort during prolonged outdoor exertion.",
    "Moderate": "Sensitive groups (children, elderly, people with asthma or respiratory conditions) should limit prolonged outdoor exertion.",
    "Poor": "Everyone may begin to experience health effects. Sensitive groups should avoid outdoor activity; general public should limit prolonged exertion.",
    "Very Poor": "Health warnings of emergency conditions. Avoid outdoor activity, especially for sensitive groups. Consider wearing a mask outdoors.",
    "Severe": "Health alert: everyone may experience serious health effects. Avoid all outdoor physical activity.",
}
st.warning(advisory_map.get(category, "Check current conditions before outdoor activity."))

st.divider()

# ---------- LLM Attribution ----------
st.subheader("Why is the air quality like this?")

if st.button("Explain current conditions"):
    with st.spinner("Analyzing conditions..."):
        import os
        from google import genai
        from dotenv import load_dotenv
        load_dotenv()

        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

        recent_24h = df.iloc[-24:]
        prompt = f"""You are an air quality analyst for Delhi, India. Based on the following REAL sensor and weather data, explain in plain, non-technical language why PM2.5 pollution is at its current level and what's likely driving it.

CURRENT CONDITIONS (R K Puram station, Delhi):
- PM2.5 right now: {current_pm25:.1f} µg/m³
- Time: {current_time.strftime('%A, %I:%M %p')}
- Temperature: {latest['temperature_2m']:.1f}°C
- Humidity: {latest['relative_humidity_2m']:.1f}%
- Wind speed: {latest['wind_speed_10m']:.1f} km/h
- Wind direction: {latest['wind_direction_10m']:.1f}°
- Past 24h average: {recent_24h['pm25'].mean():.1f} µg/m³ (range: {recent_24h['pm25'].min():.1f}-{recent_24h['pm25'].max():.1f})
- Is weekend: {current_time.dayofweek >= 5}
- Hour of day: {current_time.hour}:00

Write a short explanation (3-4 sentences) covering:
1. Whether current pollution is low/moderate/high/severe (use Indian AQI/CPCB standard categories)
2. The most likely contributing factors given time of day, wind conditions, and weekday/weekend pattern
3. A simple, practical health recommendation

Be specific and reference the actual numbers given. Do not make up data not provided above."""

        response = client.models.generate_content(
            model="gemini-flash-latest",
            contents=prompt,
        )
        st.info(response.text)

st.divider()
st.caption("Built for ET AI Hackathon 2026 | Data: OpenAQ (CPCB stations) + Open-Meteo | Model: XGBoost | Attribution: Gemini API")