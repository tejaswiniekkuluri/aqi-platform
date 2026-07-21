# AQI Intelligence Platform - System Architecture

```mermaid
flowchart TD
    subgraph Data Sources & Telemetry
        OpenAQ[OpenAQ API v3 - CPCB Real-time Sensors]
        OpenMeteo[Open-Meteo API - Real-time Weather & Geocoding]
    end

    subgraph Data Ingestion & Preprocessing
        Fetcher[fetch_multi_city_data.py / fetch_delhi_data.py]
        FeatureEng[Feature Engineering Engine: Lags, Rolling Averages, Temporal Features]
    end

    subgraph ML & Intelligence Engines
        XGBoost[Delhi XGBoost Regressors: 24h, 48h, 72h Horizons]
        Trend[Live City Trend Estimator: 24h, 48h, 72h Quick Estimates]
        Gemini[Google Gemini Flash API - LLM Attribution & Multi-language Agent]
        Speciation[Sector Source Apportionment Inverter: Vehicular, Industrial, Stubble, Dust]
        AlertEng[Alert Engine: Spike Anomaly Detection & Latency Tracker]
    end

    subgraph Presentation & UI Layer
        Citizen[👤 Citizen Portal: Health Advisories, Multi-Language, Maps, Apportionment]
        Enforcement[🏛️ Municipal Officer Portal: GRAP Stage Recommendations & Intervention Simulator]
    end

    OpenAQ --> Fetcher
    OpenMeteo --> Fetcher
    Fetcher --> FeatureEng
    FeatureEng --> XGBoost
    Fetcher --> Trend
    OpenAQ --> AlertEng
    OpenMeteo --> Speciation
    XGBoost --> Citizen
    Trend --> Citizen
    Gemini --> Citizen
    Speciation --> Citizen
    AlertEng --> Enforcement
    Citizen --> Enforcement
```

## Technical Architecture Overview

1. **Ingestion & Data Pipeline:**
   - Real-time telemetry fetched via OpenAQ v3 (sensor parameters: `pm25`) and Open-Meteo API (temperature, relative humidity, wind speed, wind direction, surface pressure).
   - Historical time-series merged on hourly frequency with missing value forward fills (`ffill(limit=3)`).

2. **Predictive Modeling:**
   - Gradient boosted decision trees (XGBoost) trained for Delhi R K Puram on lag features ($1, 2, 3, 6, 12, 24, 48$ hours), rolling statistics ($24\text{h}$, $72\text{h}$ means & std), and meteorological variables.
   - Evaluated against a strict persistence baseline ($y_{t+h} = y_t$).
   - Live searched cities currently use a damped recent-trend estimator until city-specific historical datasets and trained models are available.

3. **Attribution & Language Translation:**
   - Gemini API generates context-grounded explanations using local meteorological parameters and sector speciation percentages.
   - Native multi-language support (English, Hindi, Marathi, Telugu, Tamil, Bengali).

4. **Municipal Intervention & Response:**
   - Automated GRAP Stage triggers (Stages I–IV) mapped to CPCB regulatory thresholds.
   - Policy intervention simulator estimating immediate PM2.5 reduction percentages.
