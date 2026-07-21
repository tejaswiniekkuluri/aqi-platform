"""
Train XGBoost models for PM2.5 forecasting (24h, 48h, 72h) across multiple cities.
Benchmarks each model against a persistence baseline.
"""
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor
import joblib
import os

CITIES = ["delhi", "mumbai", "hyderabad", "bengaluru", "kolkata"]

def load_and_merge_city_data(city_prefix):
    pm25_file = f"data/raw/{city_prefix}_pm25.csv"
    if not os.path.exists(pm25_file):
        if city_prefix == "delhi" and os.path.exists("data/raw/delhi_rkpuram_pm25.csv"):
            pm25_file = "data/raw/delhi_rkpuram_pm25.csv"
        else:
            return None

    weather_file = f"data/raw/{city_prefix}_weather.csv"
    if not os.path.exists(weather_file) and city_prefix == "delhi":
        weather_file = "data/raw/delhi_weather.csv"

    if not os.path.exists(weather_file):
        return None

    pm25 = pd.read_csv(pm25_file)
    weather = pd.read_csv(weather_file)

    pm25["datetime"] = pd.to_datetime(pm25["datetime"], utc=True)
    weather["datetime"] = pd.to_datetime(weather["datetime"], utc=True)

    full_range = pd.date_range(
        start=max(pm25["datetime"].min(), weather["datetime"].min()),
        end=min(pm25["datetime"].max(), weather["datetime"].max()),
        freq="h",
    )
    timeline = pd.DataFrame({"datetime": full_range})

    df = timeline.merge(pm25, on="datetime", how="left")
    df = df.merge(weather, on="datetime", how="left")

    df["pm25"] = df["pm25"].ffill(limit=3)
    weather_cols = ["temperature_2m", "relative_humidity_2m", "wind_speed_10m",
                    "wind_direction_10m", "surface_pressure", "precipitation"]
    for col in weather_cols:
        if col in df.columns:
            df[col] = df[col].ffill(limit=3)

    valid_cols = ["pm25"] + [c for c in weather_cols if c in df.columns]
    df = df.dropna(subset=valid_cols).reset_index(drop=True)
    return df

def engineer_features(df):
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

    return df

def build_targets(df):
    df = df.copy()
    df["target_24h"] = df["pm25"].shift(-24) - df["pm25"]
    df["target_48h"] = df["pm25"].shift(-48) - df["pm25"]
    df["target_72h"] = df["pm25"].shift(-72) - df["pm25"]
    return df

def train_and_evaluate(df, city, horizon_hours, feature_cols):
    target_col = f"target_{horizon_hours}h"
    data = df.dropna(subset=feature_cols + [target_col]).reset_index(drop=True)

    split_idx = int(len(data) * 0.85)
    train = data.iloc[:split_idx]
    test = data.iloc[split_idx:]

    X_train, y_train = train[feature_cols], train[target_col]
    X_test, y_test = test[feature_cols], test[target_col]

    model = XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
    )
    model.fit(X_train, y_train)
    delta_preds = model.predict(X_test)

    actual_preds = test["pm25"].values + delta_preds
    actual_targets = test["pm25"].values + y_test.values

    model_rmse = np.sqrt(mean_squared_error(actual_targets, actual_preds))
    baseline_preds = test["pm25"].values
    baseline_rmse = np.sqrt(mean_squared_error(actual_targets, baseline_preds))

    improvement = (1 - model_rmse / baseline_rmse) * 100

    return model, {
        "city": city,
        "horizon": horizon_hours,
        "model_rmse": round(model_rmse, 2),
        "baseline_rmse": round(baseline_rmse, 2),
        "improvement_pct": round(improvement, 1),
        "test_size": len(test),
    }

def main():
    os.makedirs("models", exist_ok=True)
    all_results = []

    feature_cols = [
        "hour", "day_of_week", "month", "is_weekend",
        "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
        "wind_direction_10m", "surface_pressure", "precipitation",
        "pm25_lag_1", "pm25_lag_2", "pm25_lag_3", "pm25_lag_6",
        "pm25_lag_12", "pm25_lag_24", "pm25_lag_48",
        "pm25_roll_mean_24", "pm25_roll_std_24", "pm25_roll_mean_72",
    ]

    for city in CITIES:
        df = load_and_merge_city_data(city)
        if df is None or len(df) < 500:
            print(f"Skipping city '{city}': missing or small dataset.")
            continue

        print(f"\n================ Training for {city.upper()} ================")
        df = engineer_features(df)
        df = build_targets(df)

        for horizon in [24, 48, 72]:
            model, results = train_and_evaluate(df, city, horizon, feature_cols)
            all_results.append(results)

            model_path = f"models/xgb_pm25_{city}_{horizon}h.pkl"
            joblib.dump(model, model_path)
            if city == "delhi":
                # Save backward compatible legacy name
                joblib.dump(model, f"models/xgb_pm25_{horizon}h.pkl")
            print(f"Saved model -> {model_path} (RMSE: {results['model_rmse']}, Imp: {results['improvement_pct']}%)")

    if all_results:
        results_df = pd.DataFrame(all_results)
        results_df.to_csv("models/multi_city_evaluation.csv", index=False)
        print("\n" + "="*60)
        print("SUMMARY EVALUATION RESULTS")
        print("="*60)
        print(results_df.to_string(index=False))

if __name__ == "__main__":
    main()