import io
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile

app = FastAPI(title="Smart Meter 1-Hour Load Forecaster")

# Load the saved preprocessing + Ridge pipeline once at startup
pipeline = joblib.load("models/AAI4001_FinalProject_GroupX_pipeline.joblib")
EXPECTED_FEATURES = list(pipeline.feature_names_in_)


def engineer_features_from_24h(df: pd.DataFrame) -> tuple[pd.Timestamp, pd.DataFrame]:
    # Takes a 24-row DataFrame and builds the 36-feature DataFrame expected by the pipeline.
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    if len(df) < 24:
        raise ValueError(f"Expected at least 24 hourly rows, got {len(df)}.")

    # Keep only the most recent 24 hours in chronological order
    recent_24 = df.tail(24).reset_index(drop=True)
    power = recent_24["Global_active_power"].astype(float)

    # The hour we are predicting is 1 hour after the latest meter reading
    target_ts = recent_24["timestamp"].iloc[-1] + pd.Timedelta(hours=1)

    feat_dict = {}

    # 1. Calendar features for the upcoming target hour
    feat_dict["Hour"] = target_ts.hour
    feat_dict["DayOfWeek"] = target_ts.dayofweek
    feat_dict["Month"] = target_ts.month
    feat_dict["IsWeekend"] = int(target_ts.dayofweek >= 5)

    # 2. Lag features: Lag_1 is the last row (-1), Lag_24 is the first row (-24)
    for lag in range(1, 25):
        feat_dict[f"Lag_{lag}"] = float(power.iloc[-lag])

    # 3. Rolling statistics over the trailing windows
    for window in [3, 6, 12, 24]:
        tail_vals = power.tail(window)
        feat_dict[f"Rolling_Mean_{window}"] = float(tail_vals.mean())
        feat_dict[f"Rolling_Std_{window}"] = float(tail_vals.std(ddof=1))

    # Verify all 36 features expected by the model were built
    missing = [col for col in EXPECTED_FEATURES if col not in feat_dict]
    if missing:
        raise ValueError(f"Feature mismatch with trained pipeline. Missing: {missing}")

    # Arrange into DataFrame in the exact column order of X_train
    X_row = pd.DataFrame([[feat_dict[col] for col in EXPECTED_FEATURES]], columns=EXPECTED_FEATURES)
    return target_ts, X_row


@app.get("/")
def health_check():
    return {
        "status": "online",
        "expected_features": EXPECTED_FEATURES,
    }


@app.post("/predict-csv")
async def predict_from_smart_meter_csv(file: UploadFile = File(...)):
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    try:
        contents = await file.read()
        raw_df = pd.read_csv(io.BytesIO(contents))

        required_cols = {"timestamp", "Global_active_power"}
        if not required_cols.issubset(raw_df.columns):
            raise HTTPException(
                status_code=422,
                detail=f"CSV must contain columns: {sorted(required_cols)}",
            )

        target_ts, X_row = engineer_features_from_24h(raw_df)
        pred_kw = float(pipeline.predict(X_row)[0])

        return {
            "latest_meter_reading_timestamp": str(target_ts - pd.Timedelta(hours=1)),
            "forecast_target_timestamp": str(target_ts),
            "predicted_global_active_power_kw": round(pred_kw, 4),
            "latest_known_load_kw": round(float(X_row["Lag_1"].iloc[0]), 4),
        }

    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
