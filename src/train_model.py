"""
Train an XGBoost model to forecast PM2.5 at 24, 48, and 72 hours ahead
for R K Puram, Delhi, and compare against a persistence baseline.

Persistence baseline = "tomorrow's PM2.5 will be the same as right now"
This is the standard, honest baseline every forecasting model must beat.
"""
import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor
import joblib
import os

def load_and_merge_data():
    pm25 = pd.read_csv("data/raw/delhi_rkpuram_pm25.csv")
    weather = pd.read_csv("data/raw/delhi_weather.csv")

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
        df[col] = df[col].ffill(limit=3)

    df = df.dropna(subset=["pm25"] + weather_cols).reset_index(drop=True)
    print(f"Merged dataset: {len(df)} rows, {df['datetime'].min()} to {df['datetime'].max()}")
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

def train_and_evaluate(df, horizon_hours, feature_cols):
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

    print(f"\n{'='*60}")
    print(f"HORIZON: {horizon_hours} hours ahead")
    print(f"{'='*60}")
    print(f"Test set size: {len(test)} samples")
    print(f"Model RMSE:       {model_rmse:.2f}")
    print(f"Baseline RMSE:    {baseline_rmse:.2f} (persistence)")
    print(f"Improvement:      {improvement:.1f}%")

    return model, {
        "horizon": horizon_hours,
        "model_rmse": round(model_rmse, 2),
        "baseline_rmse": round(baseline_rmse, 2),
        "improvement_pct": round(improvement, 1),
        "test_size": len(test),
    }

def main():
    df = load_and_merge_data()
    df = engineer_features(df)
    df = build_targets(df)

    feature_cols = [
        "hour", "day_of_week", "month", "is_weekend",
        "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
        "wind_direction_10m", "surface_pressure", "precipitation",
        "pm25_lag_1", "pm25_lag_2", "pm25_lag_3", "pm25_lag_6",
        "pm25_lag_12", "pm25_lag_24", "pm25_lag_48",
        "pm25_roll_mean_24", "pm25_roll_std_24", "pm25_roll_mean_72",
    ]

    os.makedirs("models", exist_ok=True)
    all_results = []

    for horizon in [24, 48, 72]:
        model, results = train_and_evaluate(df, horizon, feature_cols)
        all_results.append(results)
        joblib.dump(model, f"models/xgb_pm25_{horizon}h.pkl")
        print(f"Saved model to models/xgb_pm25_{horizon}h.pkl")

    results_df = pd.DataFrame(all_results)
    results_df.to_csv("models/evaluation_results.csv", index=False)

    print(f"\n{'='*60}")
    print("FINAL SUMMARY (this is your headline result)")
    print(f"{'='*60}")
    print(results_df.to_string(index=False))

if __name__ == "__main__":
    main()