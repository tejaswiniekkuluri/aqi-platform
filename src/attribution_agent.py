"""
Attribution and source-apportionment helper.

The current apportionment model is intentionally labelled as a heuristic
screening estimate. It is not a validated receptor model and should not be
presented as ground-truth source attribution.
"""
import os

import pandas as pd
from dotenv import load_dotenv
from google import genai

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
client = genai.Client(api_key=GEMINI_API_KEY) if GEMINI_API_KEY else None


def calculate_source_apportionment(pm25, wind_speed, wind_dir, hour, month):
    """
    Estimate sector contribution using meteorology, season, and time-of-day rules.

    This is a transparent heuristic for demo triage, not a validated emissions
    inventory or chemical receptor model.
    """
    vehicular = 35.0
    industrial = 25.0
    stubble = 5.0
    dust = 35.0

    if hour in [7, 8, 9, 10, 17, 18, 19, 20]:
        vehicular += 15.0
        dust += 5.0

    if wind_speed > 15:
        dust += 15.0
        vehicular -= 5.0
    elif wind_speed < 5:
        vehicular += 10.0
        industrial += 10.0

    # Stubble burning season with north-westerly transport into Delhi.
    if month in [10, 11]:
        if 270 <= wind_dir <= 340:
            stubble += 30.0
            vehicular -= 10.0
            industrial -= 10.0
        else:
            stubble += 15.0

    total = max(vehicular + industrial + stubble + dust, 1.0)
    return {
        "Vehicular Exhaust": round((vehicular / total) * 100, 1),
        "Industrial Emissions": round((industrial / total) * 100, 1),
        "Stubble / Biomass Burning": round((stubble / total) * 100, 1),
        "Construction & Road Dust": round((dust / total) * 100, 1),
    }


def build_context(df, current_idx):
    """Pull recent readings and weather to ground the attribution narrative."""
    row = df.iloc[current_idx]
    recent = df.iloc[max(0, current_idx - 24):current_idx + 1]

    context = {
        "current_pm25": round(row["pm25"], 1),
        "current_time": row["datetime"].strftime("%A, %I:%M %p") if hasattr(row["datetime"], "strftime") else str(row["datetime"]),
        "temperature_c": round(row["temperature_2m"], 1),
        "humidity_pct": round(row["relative_humidity_2m"], 1),
        "wind_speed_kmh": round(row["wind_speed_10m"], 1),
        "wind_direction_deg": round(row["wind_direction_10m"], 1),
        "24h_avg_pm25": round(recent["pm25"].mean(), 1),
        "24h_min_pm25": round(recent["pm25"].min(), 1),
        "24h_max_pm25": round(recent["pm25"].max(), 1),
        "is_weekend": row["datetime"].dayofweek >= 5 if hasattr(row["datetime"], "dayofweek") else False,
        "hour_of_day": row["datetime"].hour if hasattr(row["datetime"], "hour") else 0,
        "month": row["datetime"].month if hasattr(row["datetime"], "month") else 1,
    }
    context["apportionment"] = calculate_source_apportionment(
        context["current_pm25"],
        context["wind_speed_kmh"],
        context["wind_direction_deg"],
        context["hour_of_day"],
        context["month"],
    )
    return context


def _fallback_explanation(context, language):
    app = context.get("apportionment", {})
    veh = app.get("Vehicular Exhaust", 35.0)
    dust = app.get("Construction & Road Dust", 30.0)
    w_speed = context.get("wind_speed_kmh", 10)
    pm25_val = context.get("current_pm25", 0.0)
    language_key = (language or "English").split(" ", 1)[0]

    fallbacks = {
        "English": f"Current PM2.5 is {pm25_val:.1f} µg/m³. The demo heuristic points mainly to vehicular exhaust ({veh}%) and construction or road dust ({dust}%), with wind speed at {w_speed} km/h. Sensitive groups should reduce outdoor exertion and use a well-fitting mask if they must go outside.",
        "Hindi (हिन्दी)": f"वर्तमान PM2.5 स्तर {pm25_val:.1f} µg/m³ है। डेमो अनुमान के अनुसार वाहन उत्सर्जन ({veh}%) और सड़क/निर्माण धूल ({dust}%) प्रमुख कारण हैं; हवा की गति {w_speed} km/h है। संवेदनशील लोग बाहरी शारीरिक श्रम कम करें।",
        "Marathi (मराठी)": f"सध्याची PM2.5 पातळी {pm25_val:.1f} µg/m³ आहे. डेमो अंदाजानुसार वाहन प्रदूषण ({veh}%) आणि रस्ता/बांधकाम धूळ ({dust}%) हे प्रमुख घटक आहेत; वाऱ्याचा वेग {w_speed} km/h आहे. संवेदनशील व्यक्तींनी बाहेरील श्रम कमी करावेत.",
        "Telugu (తెలుగు)": f"ప్రస్తుత PM2.5 స్థాయి {pm25_val:.1f} µg/m³. డెమో అంచనా ప్రకారం వాహన ఉద్గారాలు ({veh}%) మరియు రోడ్డు/నిర్మాణ దుమ్ము ({dust}%) ప్రధాన కారణాలు; గాలి వేగం {w_speed} km/h. సున్నితమైన వర్గాలు బయటి శ్రమను తగ్గించుకోవాలి.",
        "Tamil (தமிழ்)": f"தற்போதைய PM2.5 அளவு {pm25_val:.1f} µg/m³. டெமோ மதிப்பீட்டின்படி வாகன உமிழ்வு ({veh}%) மற்றும் சாலை/கட்டுமான தூசி ({dust}%) முக்கிய காரணங்கள்; காற்றின் வேகம் {w_speed} km/h. உணர்திறன் உள்ளவர்கள் வெளிப்புற உழைப்பை குறைக்க வேண்டும்.",
        "Bengali (বাংলা)": f"বর্তমান PM2.5 স্তর {pm25_val:.1f} µg/m³। ডেমো অনুমান অনুযায়ী যানবাহন নির্গমন ({veh}%) এবং রাস্তা/নির্মাণ ধুলো ({dust}%) প্রধান কারণ; বাতাসের গতি {w_speed} km/h। সংবেদনশীল ব্যক্তিরা বাইরে পরিশ্রম কমান।",
    }
    for label, text in fallbacks.items():
        if label.startswith(language_key):
            return text
    return fallbacks["English"]


def generate_attribution(context, forecast_24h=None, language="English"):
    """Generate a localized attribution explanation with an explicit caveat."""
    if language != "English":
        return _fallback_explanation(context, language)

    if not client:
        return _fallback_explanation(context, language)

    app = context.get("apportionment", {})
    app_str = ", ".join([f"{k}: {v}%" for k, v in app.items()])

    prompt = f"""You are an air quality analyst in India. Explain current PM2.5 conditions using only the telemetry below.

Important caveat: the sector percentages are a transparent heuristic estimate for triage, not ground-truth source apportionment.

Location: R K Puram, Delhi
PM2.5: {context['current_pm25']} µg/m³
Time: {context['current_time']}
Temperature: {context['temperature_c']} °C
Humidity: {context['humidity_pct']}%
Wind: {context['wind_speed_kmh']} km/h, direction {context['wind_direction_deg']}°
24h range: {context['24h_min_pm25']}–{context['24h_max_pm25']} µg/m³
Heuristic source estimate: {app_str}

Respond strictly in {language}. Use 3 concise sentences:
1. Current CPCB PM2.5 severity.
2. Most likely drivers according to the heuristic and weather.
3. Practical health or municipal action advice.
Do not invent unprovided facts."""

    for model_name in ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-flash-latest"]:
        try:
            response = client.models.generate_content(model=model_name, contents=prompt)
            if response and response.text:
                return response.text
        except Exception:
            continue

    return _fallback_explanation(context, language)


def main():
    pm25 = pd.read_csv("data/raw/delhi_rkpuram_pm25.csv")
    weather = pd.read_csv("data/raw/delhi_weather.csv")
    pm25["datetime"] = pd.to_datetime(pm25["datetime"], utc=True)
    weather["datetime"] = pd.to_datetime(weather["datetime"], utc=True)
    df = pm25.merge(weather, on="datetime", how="inner").sort_values("datetime").reset_index(drop=True)

    context = build_context(df, len(df) - 1)
    print(generate_attribution(context, language="English"))


if __name__ == "__main__":
    main()
