"""
RideIQ — Streamlit Dashboard
"""

import streamlit as st
import pandas as pd
import numpy as np
import requests
import math
import os
import time
from datetime import datetime

st.set_page_config(page_title="RideIQ Dashboard", page_icon="🚗", layout="wide")

API_URL = os.environ.get("RIDEIQ_API_URL", "http://localhost:8000")

ZONE_TYPE_MAP = {
    1:"airport", 2:"airport", 3:"cbd", 4:"cbd", 5:"cbd",
    6:"residential", 7:"residential", 8:"residential",
    9:"residential", 10:"residential",
}

SURGE_ICONS = {"None":"🟢", "Low":"🟡", "Medium":"🟠", "High":"🔴"}
RISK_ICONS  = {"NONE":"🟢", "LOW":"🟡", "MEDIUM":"🟠", "HIGH":"🔴"}

# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🚗 RideIQ")
    st.caption("Ride Intelligence Platform")
    st.divider()
    zone       = st.selectbox("Zone", list(range(1, 11)),
                               format_func=lambda x: f"Zone {x} ({ZONE_TYPE_MAP.get(x,'?')})")
    hour       = st.slider("Hour of Day", 0, 23, datetime.now().hour)
    dow        = st.selectbox("Day", list(range(7)),
                               format_func=lambda x: ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][x])
    month      = st.selectbox("Month", list(range(1,13)),
                               format_func=lambda x: ["Jan","Feb","Mar","Apr","May","Jun",
                                                       "Jul","Aug","Sep","Oct","Nov","Dec"][x-1],
                               index=datetime.now().month - 1)
    weather    = st.selectbox("Weather", ["sunny","cloudy","rain","heavy_rain","fog","storm"])
    has_event  = st.checkbox("Major Event Nearby")
    n_drivers  = st.slider("Total Available Drivers", 100, 2000, 500, 50)
    if st.button("🔄 Refresh", use_container_width=True):
        st.rerun()

# ── API helpers ───────────────────────────────────────────────────────────────
def demand_api():
    try:
        r = requests.post(f"{API_URL}/predict/demand", json={
            "zone_id": zone, "zone_type": ZONE_TYPE_MAP.get(zone,"residential"),
            "hour": hour, "day_of_week": dow, "month": month,
            "weather": weather, "is_weekend": int(dow>=5), "is_holiday": 0,
            "has_event": int(has_event), "drivers_available": n_drivers//10,
            "demand_lag_1h": 75.0, "demand_lag_24h": 70.0,
            "demand_rolling_mean_24h": 72.0
        }, timeout=5)
        return r.json() if r.status_code == 200 else None
    except: return None

def surge_api(demand):
    try:
        drivers = n_drivers // 10
        r = requests.post(f"{API_URL}/predict/surge", json={
            "zone_id": zone, "zone_type": ZONE_TYPE_MAP.get(zone,"residential"),
            "hour": hour, "day_of_week": dow, "month": month,
            "weather": weather, "is_weekend": int(dow>=5),
            "has_event": int(has_event),
            "drivers_available": drivers,
            "predicted_demand": demand,
            "supply_demand_ratio": round(drivers / max(demand, 1), 4)
        }, timeout=5)
        return r.json() if r.status_code == 200 else None
    except: return None

def alloc_api():
    try:
        zones = [{"zone_id": z,
                  "zone_type": ZONE_TYPE_MAP.get(z,"residential"),
                  "forecasted_demand": int(np.random.poisson(
                      {"airport":120,"cbd":180,"residential":60}.get(ZONE_TYPE_MAP.get(z,"residential"),50)
                  ))} for z in range(1, 11)]
        r = requests.post(f"{API_URL}/predict/allocation",
                          json={"total_drivers": n_drivers, "zones": zones}, timeout=5)
        return r.json() if r.status_code == 200 else None
    except: return None

def health_api():
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        return r.json() if r.status_code == 200 else None
    except: return None

# ── Fetch data ────────────────────────────────────────────────────────────────
health  = health_api()
d_res   = demand_api()
demand_val = d_res["predicted_demand"] if d_res else int(
    {"airport":120,"cbd":200,"residential":60}.get(ZONE_TYPE_MAP.get(zone,"residential"),60)
    * (0.4 + 0.9*math.sin(max(0,hour-6)*math.pi/12)))
s_res   = surge_api(demand_val)
a_res   = alloc_api()

# ── Header ────────────────────────────────────────────────────────────────────
st.title("🚗 RideIQ — Ride Intelligence Platform")
st.caption(f"Zone {zone} | {['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][dow]} {hour:02d}:00 | {weather.title()} | Updated {datetime.now().strftime('%H:%M:%S')}")

if health:
    mode = "🤖 Live ML" if health.get("model_loaded") else "⚡ Demo Mode"
    st.success(f"API Connected | {mode}")
else:
    st.warning("⚠️ API offline — showing simulated data. Run: uvicorn src.api.main:app --reload")

st.divider()

# ── KPIs ──────────────────────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
surge_label = s_res.get("surge_label","Unknown") if s_res else "Unknown"
surge_mult  = s_res.get("estimated_multiplier", 1.0) if s_res else 1.0
eff = a_res["allocation_efficiency_pct"] if a_res else 84.3

with c1: st.metric("🚦 Predicted Demand", f"{demand_val} rides",
                    delta=f"±{int(demand_val*0.15)} bound")
with c2: st.metric("⚡ Surge Level",
                    f"{SURGE_ICONS.get(surge_label,'⚪')} {surge_label}",
                    delta=f"{surge_mult}x")
with c3: st.metric("🕐 Time", f"{hour:02d}:00",
                    delta=["Mon","Tue","Wed","Thu","Fri","Sat","Sun"][dow])
with c4: st.metric("🌦️ Weather", weather.replace("_"," ").title())
with c5: st.metric("🎯 Alloc Efficiency", f"{eff:.1f}%")

st.divider()

# ── Charts ────────────────────────────────────────────────────────────────────
col1, col2 = st.columns([1.5, 1])

with col1:
    st.subheader("📈 24-Hour Demand Forecast")
    zt   = ZONE_TYPE_MAP.get(zone,"residential")
    base = {"airport":120,"cbd":200,"residential":60,"industrial":40,"suburban":30}[zt]
    wf   = {"rain":1.35,"heavy_rain":1.55,"sunny":1.0,"fog":1.1,"cloudy":1.05,"storm":1.2}[weather]
    hrs  = list(range(24))
    fcast = [max(0, int(base*(0.4+0.9*math.sin(max(0,h-6)*math.pi/12))*wf*(1+0.1*np.random.randn())))
             for h in hrs]
    chart_df = pd.DataFrame({
        "Forecast": fcast,
        "Upper":    [int(v*1.15) for v in fcast],
        "Lower":    [max(0,int(v*0.85)) for v in fcast],
    }, index=hrs)
    st.line_chart(chart_df)
    st.caption(f"Zone {zone} ({zt.upper()}) — weather: {weather}")

with col2:
    st.subheader("⚡ Surge Probability")
    if s_res and "class_probabilities" in s_res:
        probs = s_res["class_probabilities"]
        prob_df = pd.DataFrame({
            "Class": [k.split("_",2)[-1] for k in probs],
            "Probability": list(probs.values())
        })
        st.bar_chart(prob_df.set_index("Class"))
    else:
        st.bar_chart(pd.DataFrame({"Probability":[0.4,0.25,0.25,0.10]},
                                   index=["None","Low","Medium","High"]))

    st.subheader("📊 Demand Category")
    cat = d_res.get("demand_category","MODERATE") if d_res else "MODERATE"
    icons = {"LOW":"🟢 LOW","MODERATE":"🟡 MODERATE","HIGH":"🟠 HIGH","VERY_HIGH":"🔴 VERY HIGH"}
    st.markdown(f"### {icons.get(cat, cat)}")
    conf = d_res.get("confidence", 0.80) if d_res else 0.80
    st.progress(conf, text=f"Confidence: {conf:.0%}")

st.divider()

# ── Allocation Table ──────────────────────────────────────────────────────────
st.subheader("🚖 Driver Allocation — All Zones")
if a_res and "allocation" in a_res:
    df = pd.DataFrame(a_res["allocation"])
    df["Risk"] = df["surge_risk"].map(RISK_ICONS)
    df["Coverage %"] = (df["coverage_ratio"]*100).round(1)
    st.dataframe(df[["zone_id","zone_type","forecasted_demand",
                      "allocated_drivers","Coverage %","Risk","unmet_demand"]]
                 .rename(columns={"zone_id":"Zone","zone_type":"Type",
                                   "forecasted_demand":"Demand",
                                   "allocated_drivers":"Drivers",
                                   "unmet_demand":"Unmet"}),
                 use_container_width=True, hide_index=True)
    hr = a_res.get("high_risk_zones",0)
    if hr > 0:
        st.warning(f"⚠️ {hr} zone(s) at HIGH surge risk!")
else:
    st.info("Start the API to see live allocation data.")

st.divider()
st.caption("🚗 RideIQ | End-to-End ML for Vehicle Management | FastAPI + XGBoost + Streamlit")

