"""
India Air Quality Intelligence Platform - Streamlit Citizen Interface
Flagship: full ML-validated forecast for Delhi (R K Puram)
Live search: any Indian city, real data, trend-based Quick Estimate
"""
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import folium
from streamlit_folium import st_folium
from datetime import datetime, timedelta

st.set_page_config(page_title="India Air Quality Intelligence", page_icon="🌫️", layout="wide")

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
    return df.iloc[[-1]]

FEATURE_COLS = [
    "hour", "day_of_week", "month", "is_weekend",
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
    "wind_direction_10m", "surface_pressure", "precipitation",
    "pm25_lag_1", "pm25_lag_2", "pm25_lag_3", "pm25_lag_6",
    "pm25_lag_12", "pm25_lag_24", "pm25_lag_48",
    "pm25_roll_mean_24", "pm25_roll_std_24", "pm25_roll_mean_72",
]

st.title("🌫️ India Air Quality Intelligence")
st.caption("Real-time PM2.5 monitoring — full ML forecasting for Delhi (R K Puram), live search for any other Indian city")

if "live_result" not in st.session_state:
    st.session_state.live_result = None
if "search_mode" not in st.session_state:
    st.session_state.search_mode = False

search_col1, search_col2 = st.columns([3, 1])
with search_col1:
    searched_city = st.text_input(
        "🔍 Search any Indian city (or leave blank for Delhi flagship view)",
        value="", placeholder="e.g. Hyderabad, Mumbai, Pune..."
    )
with search_col2:
    st.write("")
    st.write("")
    search_clicked = st.button("Search")

if search_clicked and searched_city.strip():
    from src.live_city_search import get_live_city_data
    with st.spinner(f"Finding real air quality data for {searched_city}..."):
        result = get_live_city_data(searched_city)

    if result.get("error"):
        st.error(result["error"])
        st.info("💡 Tip: search for a specific city name (e.g. 'Panaji', 'Mumbai') rather than a state name (e.g. 'Goa', 'Kerala') — geocoding works on cities, not states.")
        st.info("Showing Delhi (R K Puram) flagship data instead.")
        st.session_state.search_mode = False
        st.session_state.live_result = None
    else:
        st.session_state.live_result = result
        st.session_state.search_mode = True

if st.session_state.search_mode:
    if st.button("⬅ Back to Delhi flagship view"):
        st.session_state.search_mode = False
        st.session_state.live_result = None
        st.rerun()

use_live_search = st.session_state.search_mode
live_result = st.session_state.live_result

if use_live_search:
    note_text = f" ({live_result['note']})" if live_result.get("note") else ""
    distance = live_result.get("distance_km")
    distance_text = f" · nearest real station {distance:.0f} km away" if distance is not None and distance > 15 else ""
    st.success(f"📍 Showing live air quality for **{live_result['resolved_location']}, {live_result['admin1']}**{note_text} — station: {live_result['station_name']}{distance_text}")
    st.caption("⚡ Quick Estimate mode: real live sensor + weather data with trend-based projection. Not the full ML-validated model (that's only trained for Delhi/R K Puram currently).")

if use_live_search:
    current_pm25 = live_result["current_pm25"]
    current_time = live_result["current_time"]
    category, color = get_aqi_category(current_pm25)
    live_weather = live_result["weather"]
    live_forecasts = live_result["forecasts"]
else:
    df = load_data()
    models = load_models()
    latest = df.iloc[-1]
    current_pm25 = latest["pm25"]
    current_time = latest["datetime"]
    category, color = get_aqi_category(current_pm25)

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Current PM2.5", f"{current_pm25:.1f} µg/m³")
with col2:
    st.markdown(f"**Category:** <span style='color:{color}; font-size:24px'>{category}</span>", unsafe_allow_html=True)
with col3:
    st.metric("Last updated", current_time.strftime("%d %b, %I:%M %p"))

category_explainer = {
    "Good": "The air is clean and safe for everyone, including outdoor exercise.",
    "Satisfactory": "Air quality is acceptable for most people.",
    "Moderate": "Breathing may be uncomfortable for sensitive people (kids, elderly, asthma). Fine for most healthy adults.",
    "Poor": "Most people may notice mild effects like throat irritation. Sensitive groups should limit outdoor time.",
    "Very Poor": "Health risk for everyone. Avoid outdoor activity, especially exercise.",
    "Severe": "Serious health risk for everyone. Stay indoors if possible.",
}
st.markdown(f"##### 🫁 In plain terms: {category_explainer.get(category, '')}")

st.markdown("###### Where this sits on the scale")
scale_cols = st.columns(6)
scale_labels = ["Good\n0-30", "Satisfactory\n30-60", "Moderate\n60-90", "Poor\n90-120", "Very Poor\n120-250", "Severe\n250+"]
scale_colors = ["#00e400", "#a3ff00", "#ffff00", "#ff7e00", "#ff0000", "#7e0023"]
for i, (label, scol) in enumerate(zip(scale_labels, scale_colors)):
    with scale_cols[i]:
        is_current = (category == label.split("\n")[0])
        border = "3px solid black" if is_current else "1px solid #ddd"
        st.markdown(
            f"<div style='background-color:{scol}; padding:8px; text-align:center; border:{border}; border-radius:4px; font-size:11px'>{label}{'<br>👈 NOW' if is_current else ''}</div>",
            unsafe_allow_html=True
        )

st.divider()

st.subheader("Forecast")

forecast_results = []
if use_live_search:
    for horizon in [24, 48, 72]:
        forecasted_pm25 = live_forecasts[horizon]
        fcat, fcolor = get_aqi_category(forecasted_pm25)
        forecast_time = current_time + timedelta(hours=horizon)
        forecast_results.append({
            "horizon": horizon, "time": forecast_time, "pm25": forecasted_pm25,
            "category": fcat, "color": fcolor,
        })
else:
    latest_features = build_features_for_latest(df)
    X_latest = latest_features[FEATURE_COLS]
    for horizon in [24, 48, 72]:
        delta_pred = models[horizon].predict(X_latest)[0]
        forecasted_pm25 = max(0, current_pm25 + delta_pred)
        fcat, fcolor = get_aqi_category(forecasted_pm25)
        forecast_time = current_time + timedelta(hours=horizon)
        forecast_results.append({
            "horizon": horizon, "time": forecast_time, "pm25": forecasted_pm25,
            "category": fcat, "color": fcolor,
        })

fcols = st.columns(3)
for i, result in enumerate(forecast_results):
    with fcols[i]:
        st.markdown(f"**+{result['horizon']}h** ({result['time'].strftime('%d %b, %I %p')})")
        st.markdown(f"<span style='font-size:28px'>{result['pm25']:.1f} µg/m³</span>", unsafe_allow_html=True)
        st.markdown(f"<span style='color:{result['color']}'>{result['category']}</span>", unsafe_allow_html=True)

st.divider()

if use_live_search:
    st.subheader("Recent Readings")
    recent_live = live_result["recent_data"]
    st.line_chart(recent_live.set_index("datetime")["pm25"])
    st.caption(f"Last {len(recent_live)} hours of real data from {live_result['station_name']}")
else:
    st.subheader("Last 7 Days")
    recent = df[df["datetime"] >= df["datetime"].max() - timedelta(days=7)]
    st.line_chart(recent.set_index("datetime")["pm25"])

st.divider()

st.subheader("Station Location")
if use_live_search:
    map_lat = live_result.get("lat", 20.5937)
    map_lon = live_result.get("lon", 78.9629)
    map_label = live_result["station_name"]
else:
    map_lat, map_lon = 28.5645, 77.1740
    map_label = "R K Puram, Delhi"

m = folium.Map(location=[map_lat, map_lon], zoom_start=12)
folium.CircleMarker(
    location=[map_lat, map_lon],
    radius=15,
    popup=f"{map_label}\nPM2.5: {current_pm25:.1f} µg/m³\n{category}",
    color=color,
    fill=True,
    fill_color=color,
    fill_opacity=0.7,
).add_to(m)
st_folium(m, width=None, height=400)

st.divider()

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

st.subheader("Why is the air quality like this?")

if st.button("Explain current conditions"):
    with st.spinner("Analyzing conditions..."):
        import os
        from google import genai
        from dotenv import load_dotenv
        load_dotenv()

        client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

        if use_live_search:
            location_name = f"{live_result['resolved_location']}, {live_result['admin1']}"
            w = live_weather or {}
            temp = w.get("temperature_2m", "unknown")
            humidity = w.get("relative_humidity_2m", "unknown")
            wind_speed = w.get("wind_speed_10m", "unknown")
            wind_dir = w.get("wind_direction_10m", "unknown")
            recent_series = live_result["recent_data"]["pm25"]
            day_of_week_str = current_time.strftime("%A") if hasattr(current_time, "strftime") else "unknown"
            hour_val = current_time.hour if hasattr(current_time, "hour") else 0
            is_weekend_val = current_time.dayofweek >= 5 if hasattr(current_time, "dayofweek") else False
        else:
            location_name = "R K Puram, Delhi"
            temp = latest["temperature_2m"]
            humidity = latest["relative_humidity_2m"]
            wind_speed = latest["wind_speed_10m"]
            wind_dir = latest["wind_direction_10m"]
            recent_series = df.iloc[-24:]["pm25"]
            day_of_week_str = current_time.strftime("%A")
            hour_val = current_time.hour
            is_weekend_val = current_time.dayofweek >= 5

        prompt = f"""You are an air quality analyst for India. Based on the following REAL sensor and weather data, explain in plain, non-technical language why PM2.5 pollution is at its current level and what's likely driving it.

CURRENT CONDITIONS ({location_name}):
- PM2.5 right now: {current_pm25:.1f} µg/m³
- Time: {day_of_week_str}, {current_time.strftime('%I:%M %p') if hasattr(current_time, 'strftime') else ''}
- Temperature: {temp}°C
- Humidity: {humidity}%
- Wind speed: {wind_speed} km/h
- Wind direction: {wind_dir}°
- Recent average: {recent_series.mean():.1f} µg/m³ (range: {recent_series.min():.1f}-{recent_series.max():.1f})
- Is weekend: {is_weekend_val}
- Hour of day: {hour_val}:00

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
st.caption("Built for ET AI Hackathon 2026 | Data: OpenAQ (CPCB stations) + Open-Meteo | Model: XGBoost (Delhi flagship) + Live trend estimate (other cities) | Attribution: Gemini API")