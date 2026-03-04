"""
RideIQ — Preprocessor
"""

import pandas as pd
import numpy as np
import os
import joblib
import json
from sklearn.preprocessing import LabelEncoder, StandardScaler

INPUT_PATH   = "data/raw/ride_demand_data.csv"
PROCESSED_DIR = "data/processed"
ARTIFACTS_DIR = "src/models/artifacts"

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

CATEGORICAL_COLS = ["zone_type", "weather"]
FEATURE_COLS = [
    "hour", "day_of_week", "month", "is_weekend", "is_holiday",
    "has_event", "event_multiplier", "drivers_available",
    "supply_demand_ratio",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos", "month_sin", "month_cos",
    "demand_lag_1h", "demand_lag_2h", "demand_lag_3h",
    "demand_lag_24h", "demand_lag_48h", "demand_lag_168h",
    "demand_rolling_mean_3h", "demand_rolling_mean_6h",
    "demand_rolling_mean_12h", "demand_rolling_mean_24h",
    "demand_rolling_std_3h", "demand_rolling_std_6h",
    "demand_rolling_std_12h", "demand_rolling_std_24h",
    "zone_type", "weather"
]

def encode_surge_label(s):
    if s <= 1.0:  return 0
    elif s <= 1.5: return 1
    elif s <= 2.0: return 2
    else:          return 3

def run_pipeline():
    print("📥 Loading raw data...")
    df = pd.read_csv(INPUT_PATH)
    print(f"   Loaded {len(df):,} rows")

    print("🧹 Cleaning...")
    df = df.dropna(subset=["demand", "surge_multiplier"])
    lag_cols = [c for c in df.columns if "lag" in c or "rolling" in c]
    df[lag_cols] = df[lag_cols].fillna(0)

    print("🔤 Encoding categoricals...")
    for col in CATEGORICAL_COLS:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        joblib.dump(le, os.path.join(ARTIFACTS_DIR, f"encoder_{col}.pkl"))
        print(f"   ✓ Encoded {col} — classes: {list(le.classes_)}")

    feat_cols = [c for c in FEATURE_COLS if c in df.columns]
    json.dump(feat_cols, open(os.path.join(ARTIFACTS_DIR, "feature_cols.json"), "w"))

    X = df[feat_cols]
    y_demand = df["demand"]
    y_surge  = df["surge_multiplier"].apply(encode_surge_label)

    print("✂️  Splitting train/test (80/20 time-based)...")
    df["date_parsed"] = pd.to_datetime(df["date"])
    cutoff    = df["date_parsed"].quantile(0.80)
    train_mask = df["date_parsed"] <= cutoff
    test_mask  = df["date_parsed"] >  cutoff

    X_train, X_test       = X[train_mask], X[test_mask]
    yd_train, yd_test     = y_demand[train_mask], y_demand[test_mask]
    ys_train, ys_test     = y_surge[train_mask],  y_surge[test_mask]
    print(f"   Train: {len(X_train):,} | Test: {len(X_test):,}")

    print("📏 Scaling features...")
    scaler     = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)
    joblib.dump(scaler, os.path.join(ARTIFACTS_DIR, "scaler.pkl"))

    print("💾 Saving processed data...")
    joblib.dump({"X": X_train_sc, "y_demand": yd_train.values, "y_surge": ys_train.values},
                os.path.join(PROCESSED_DIR, "train_data.pkl"))
    joblib.dump({"X": X_test_sc,  "y_demand": yd_test.values,  "y_surge": ys_test.values},
                os.path.join(PROCESSED_DIR, "test_data.pkl"))

    print(f"\n✅ Preprocessing complete!")
    print(f"   Features: {len(feat_cols)}")
    print(f"   Surge label distribution:\n{y_surge.value_counts().sort_index().to_string()}")

if __name__ == "__main__":
    run_pipeline()

