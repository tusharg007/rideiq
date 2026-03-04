"""
RideIQ — Synthetic Ride Demand Data Generator
Generates realistic ride-hailing data for model training.
Author: RideIQ Project
"""

import numpy as np
import pandas as pd
import os
from datetime import datetime, timedelta
import random

# ─── Configuration ────────────────────────────────────────────────────────────
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
random.seed(RANDOM_SEED)

N_ZONES = 50
START_DATE = datetime(2023, 1, 1)
END_DATE = datetime(2023, 12, 31)

OUTPUT_DIR = "data/raw"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── Zone Definitions ─────────────────────────────────────────────────────────
ZONE_TYPES = {
    "airport": [1, 2],
    "cbd": [3, 4, 5, 6, 7],
    "residential": list(range(8, 30)),
    "industrial": list(range(30, 40)),
    "suburban": list(range(40, 51)),
}

ZONE_BASE_DEMAND = {
    "airport": 120,
    "cbd": 200,
    "residential": 60,
    "industrial": 40,
    "suburban": 30,
}

def get_zone_type(zone_id: int) -> str:
    for ztype, zones in ZONE_TYPES.items():
        if zone_id in zones:
            return ztype
    return "suburban"


# ─── Temporal Patterns ────────────────────────────────────────────────────────
def hour_multiplier(hour: int, zone_type: str) -> float:
    """Model realistic hour-of-day demand multipliers."""
    if zone_type == "airport":
        # Peaks: early morning and evening flights
        peaks = {5: 1.8, 6: 2.2, 7: 1.9, 8: 1.5, 17: 1.6, 18: 2.0, 19: 2.3, 20: 1.8}
        return peaks.get(hour, 0.6 + 0.3 * np.sin(hour * np.pi / 12))
    elif zone_type == "cbd":
        # Office hours peaks
        peaks = {8: 2.0, 9: 2.4, 17: 2.2, 18: 2.5, 19: 1.9}
        return peaks.get(hour, 0.4 + 0.4 * np.sin(hour * np.pi / 12))
    elif zone_type == "residential":
        # Morning and evening commute
        peaks = {7: 1.8, 8: 2.1, 18: 1.7, 19: 2.0, 22: 1.3, 23: 1.1}
        return peaks.get(hour, 0.5 + 0.3 * np.random.normal(1.0, 0.1))
    else:
        return 0.3 + 0.5 * np.sin((hour - 6) * np.pi / 12)


def day_of_week_multiplier(dow: int, zone_type: str) -> float:
    """0=Mon, 6=Sun"""
    weekend = dow in [5, 6]
    if zone_type == "cbd":
        return 0.5 if weekend else 1.0
    elif zone_type == "residential":
        return 1.3 if weekend else 1.0
    elif zone_type == "airport":
        return 1.2 if dow in [0, 4, 6] else 0.9  # Mon, Fri, Sun travel peaks
    else:
        return 1.0


def weather_impact(weather: str) -> float:
    impacts = {
        "sunny": 1.0,
        "cloudy": 1.05,
        "rain": 1.35,
        "heavy_rain": 1.55,
        "storm": 1.2,  # demand rises but some cancellation
        "fog": 1.1,
    }
    return impacts.get(weather, 1.0)


def weather_for_month(month: int) -> str:
    """Simulate Indian subcontinent weather patterns."""
    if month in [6, 7, 8, 9]:  # Monsoon
        return random.choices(
            ["rain", "heavy_rain", "cloudy", "storm"],
            weights=[0.35, 0.25, 0.25, 0.15]
        )[0]
    elif month in [12, 1, 2]:  # Winter
        return random.choices(
            ["fog", "cloudy", "sunny"],
            weights=[0.30, 0.35, 0.35]
        )[0]
    else:
        return random.choices(
            ["sunny", "cloudy", "rain"],
            weights=[0.60, 0.25, 0.15]
        )[0]


# ─── Event Generation ─────────────────────────────────────────────────────────
def generate_events(start: datetime, end: datetime) -> list:
    """Create major events (concerts, matches, festivals) that spike demand."""
    events = []
    current = start
    while current <= end:
        if random.random() < 0.08:  # ~8% of days have a major event
            zone = random.choice(list(range(3, 10)))  # events in CBD zones
            hour = random.choice([14, 15, 16, 20, 21])
            events.append({
                "date": current.date(),
                "zone": zone,
                "start_hour": hour,
                "multiplier": random.uniform(1.5, 2.8)
            })
        current += timedelta(days=1)
    return events


# ─── Driver Supply Simulation ─────────────────────────────────────────────────
def simulate_driver_supply(hour: int, zone_type: str, base_demand: float) -> int:
    """Drivers lag demand; supply reacts with delay."""
    supply_ratio = 0.7 + 0.3 * np.random.normal(1.0, 0.15)
    if hour in [0, 1, 2, 3, 4]:
        supply_ratio *= 0.4
    return max(1, int(base_demand * supply_ratio * 0.8))


# ─── Main Generation Loop ─────────────────────────────────────────────────────
def generate_dataset() -> pd.DataFrame:
    print("🚗 RideIQ Data Generator Starting...")
    events = generate_events(START_DATE, END_DATE)
    event_lookup = {(e["date"], e["zone"]): e for e in events}

    records = []
    current_date = START_DATE

    while current_date <= END_DATE:
        month = current_date.month
        dow = current_date.weekday()
        weather = weather_for_month(month)

        for zone_id in range(1, N_ZONES + 1):
            zone_type = get_zone_type(zone_id)
            base = ZONE_BASE_DEMAND[zone_type]

            for hour in range(24):
                h_mult = hour_multiplier(hour, zone_type)
                d_mult = day_of_week_multiplier(dow, zone_type)
                w_mult = weather_impact(weather)

                # Seasonal: more rides in cooler months in India
                seasonal = 1.0 + 0.15 * np.cos((month - 1) * 2 * np.pi / 12)

                # Event spike
                event_key = (current_date.date(), zone_id)
                event_mult = 1.0
                if event_key in event_lookup:
                    ev = event_lookup[event_key]
                    if abs(hour - ev["start_hour"]) <= 2:
                        event_mult = ev["multiplier"]

                # Compute demand with noise
                demand_mean = base * h_mult * d_mult * w_mult * seasonal * event_mult
                demand = max(0, int(np.random.poisson(max(1, demand_mean))))

                # Driver supply
                drivers_available = simulate_driver_supply(hour, zone_type, demand_mean)

                # Surge calculation
                supply_demand_ratio = drivers_available / max(1, demand)
                if supply_demand_ratio < 0.5:
                    surge_multiplier = round(random.uniform(2.0, 3.5), 1)
                elif supply_demand_ratio < 0.75:
                    surge_multiplier = round(random.uniform(1.5, 2.0), 1)
                elif supply_demand_ratio < 1.0:
                    surge_multiplier = round(random.uniform(1.1, 1.5), 1)
                else:
                    surge_multiplier = 1.0

                # Avg trip duration (minutes) — varies by zone
                base_duration = {"airport": 35, "cbd": 15, "residential": 22, "industrial": 18, "suburban": 28}
                avg_duration = base_duration[zone_type] + random.gauss(0, 3)

                # Average fare
                base_fare = {"airport": 250, "cbd": 120, "residential": 90, "industrial": 80, "suburban": 110}
                avg_fare = round(base_fare[zone_type] * surge_multiplier + random.gauss(0, 10), 2)

                # Cancellation rate
                if surge_multiplier > 2.0:
                    cancel_rate = round(random.uniform(0.20, 0.40), 3)
                elif surge_multiplier > 1.5:
                    cancel_rate = round(random.uniform(0.10, 0.20), 3)
                else:
                    cancel_rate = round(random.uniform(0.03, 0.10), 3)

                records.append({
                    "date": current_date.strftime("%Y-%m-%d"),
                    "hour": hour,
                    "zone_id": zone_id,
                    "zone_type": zone_type,
                    "day_of_week": dow,
                    "month": month,
                    "is_weekend": int(dow >= 5),
                    "is_holiday": int(current_date.strftime("%m-%d") in ["01-26", "08-15", "10-02", "12-25"]),
                    "weather": weather,
                    "has_event": int(event_mult > 1.0),
                    "event_multiplier": round(event_mult, 2),
                    "demand": demand,
                    "drivers_available": drivers_available,
                    "supply_demand_ratio": round(supply_demand_ratio, 4),
                    "surge_multiplier": surge_multiplier,
                    "avg_fare": avg_fare,
                    "avg_trip_duration_min": round(avg_duration, 1),
                    "cancellation_rate": cancel_rate,
                })

        current_date += timedelta(days=1)
        if current_date.day == 1:
            print(f"  ✓ Generated data through {current_date.strftime('%Y-%m')}")

    df = pd.DataFrame(records)
    print(f"\n✅ Generated {len(df):,} records across {N_ZONES} zones and 365 days")
    return df


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add time-series lag and rolling features per zone."""
    print("⚙️  Computing lag features...")
    df = df.sort_values(["zone_id", "date", "hour"]).reset_index(drop=True)
    
    # Create datetime index for proper lag computation
    df["datetime"] = pd.to_datetime(df["date"]) + pd.to_timedelta(df["hour"], unit="h")
    df = df.sort_values(["zone_id", "datetime"]).reset_index(drop=True)
    
    for lag in [1, 2, 3, 24, 48, 168]:  # 1h, 2h, 3h, 1day, 2day, 1week
        df[f"demand_lag_{lag}h"] = df.groupby("zone_id")["demand"].shift(lag)

    for window in [3, 6, 12, 24]:
        df[f"demand_rolling_mean_{window}h"] = (
            df.groupby("zone_id")["demand"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        )
        df[f"demand_rolling_std_{window}h"] = (
            df.groupby("zone_id")["demand"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).std().fillna(0))
        )

    # Fourier features for hour of day (captures cyclical pattern)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["dow_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["month_sin"] = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    df = df.drop(columns=["datetime"])
    return df


if __name__ == "__main__":
    df = generate_dataset()
    df = add_lag_features(df)

    # Drop rows with NaN from lag features (first few hours per zone)
    df = df.dropna(subset=[c for c in df.columns if "lag" in c or "rolling" in c])
    df = df.reset_index(drop=True)

    output_path = os.path.join(OUTPUT_DIR, "ride_demand_data.csv")
    df.to_csv(output_path, index=False)
    print(f"\n📁 Dataset saved to: {output_path}")
    print(f"   Shape: {df.shape}")
    print(f"\nSample:\n{df.head(3).to_string()}")
    print(f"\nDemand stats:\n{df['demand'].describe()}")
