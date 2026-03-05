[![Live API](https://img.shields.io/badge/🚀_LIVE_API-Try_Now-00ff88?style=for-the-badge&logo=fastapi)](https://rideiq-api.onrender.com/docs)
[![Dashboard](https://img.shields.io/badge/📊_DASHBOARD-Live-4b8bbe?style=for-the-badge&logo=streamlit)](https://rideiq-dashboard.onrender.com)

# 🚗 RideIQ

### Intelligent Ride Demand Forecasting & Driver Allocation System

[![Status](https://img.shields.io/badge/STATUS-OPERATIONAL-00ff88?style=for-the-badge&labelColor=020507)](https://rideiq-api.onrender.com/docs)
[![Python](https://img.shields.io/badge/Python-3.13-00b4ff?style=for-the-badge&logo=python&logoColor=white&labelColor=020507)](https://python.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0-ff6b00?style=for-the-badge&labelColor=020507)](https://xgboost.ai)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.128-00ff88?style=for-the-badge&logo=fastapi&logoColor=white&labelColor=020507)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.55-ff4b4b?style=for-the-badge&logo=streamlit&logoColor=white&labelColor=020507)](https://streamlit.io)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.8-f7931e?style=for-the-badge&labelColor=020507)](https://scikit-learn.org)

**Zone-wise demand forecasting · surge pricing prediction · LP-based driver allocation**

[🚀 Quick Start](#quick-start) · [📡 API Docs](#api-reference) · [🧠 How It Works](#how-it-works) · [📊 Results](#results)

---

## 🎯 What It Does

RideIQ is an end-to-end ML system built for ride-hailing platforms like **Uber and Rapido** that solves three core operational problems:

1. **Forecasts** ride demand per zone and hour using XGBoost with lag features, Fourier encodings, and weather/event signals — achieving **5.04% MAPE**
2. **Predicts** surge pricing multiplier (4 levels: None/Low/Medium/High) using XGBoost classifier — **96.7% accuracy, F1=0.967**
3. **Allocates** drivers optimally across zones using **Linear Programming** (SciPy HiGHS solver) — **84.3% supply-demand match efficiency**

---

## 📊 Results

| Model | Task | Algorithm | Score |
|-------|------|-----------|-------|
| Demand Forecaster | Predict rides/zone/hour | XGBoost Regressor | **MAPE: 5.04%** |
| Surge Predictor | Classify surge level | XGBoost Classifier | **F1: 0.967 \| Acc: 96.7%** |
| Driver Allocator | Optimize positioning | Linear Programming | **Efficiency: 84.3%** |

### Surge Classification Report
```
              precision    recall  f1-score   support
    No Surge       1.00      1.00      1.00     15,588
         Low       1.00      0.93      0.97     35,892
      Medium       0.90      0.98      0.94     21,535
        High       0.97      1.00      0.98     12,185
    accuracy                           0.97     85,200
```

---

## 🧠 How It Works

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Data Generation | **Custom Simulator** | 429,600 records across 50 zones, 365 days |
| Feature Engineering | **Fourier + Lag + Rolling** | 31 features capturing temporal & spatial patterns |
| Demand Forecasting | **XGBoost Regressor** | Zone-wise hourly ride demand prediction |
| Surge Prediction | **XGBoost Classifier** | 4-class surge pricing level classification |
| Driver Allocation | **SciPy HiGHS LP Solver** | Priority-weighted zone allocation optimization |
| REST API | **FastAPI + Pydantic v2** | 5 production endpoints with Swagger docs |
| Dashboard | **Streamlit** | Real-time heatmaps, charts, allocation table |

### Feature Engineering Pipeline
```
Raw Data → Fourier Time Encodings (hour/dow/month sin+cos)
         → Lag Features (demand at t-1h, t-24h, t-168h)
         → Rolling Statistics (mean/std over 3h, 6h, 12h, 24h windows)
         → Weather Multipliers (rain=1.35x, heavy_rain=1.55x, fog=1.1x)
         → Event Signals (concert/match/festival demand spike)
         → Zone Type Encoding (airport, CBD, residential, industrial, suburban)
```

### Driver Allocation — LP Formulation
```
Objective : maximize Σ priority_weight_i × min(drivers_i, demand_i)
Subject to: Σ drivers_i ≤ total_drivers
            drivers_i ≥ 0
            drivers_i ≤ demand_i × 1.5  (no massive oversupply)

Priority weights: airport=2.0, CBD=1.8, residential=1.0,
                  industrial=0.8, suburban=0.7
```

---

## 🏗️ Architecture
```
┌─────────────────────────────────────────────────────────┐
│              DASHBOARD  (Streamlit)                      │
│  Zone selector · Hour slider · Weather · Driver count    │
│  Demand forecast chart · Surge probability · Alloc table │
└────────────────────────┬────────────────────────────────┘
                         │ REST API calls
┌────────────────────────▼────────────────────────────────┐
│                  API  (FastAPI)                          │
│                                                          │
│  ┌──────────────┐  ┌──────────────┐  ┌───────────────┐  │
│  │   /predict/  │  │   /predict/  │  │   /predict/   │  │
│  │    demand    │  │    surge     │  │  allocation   │  │
│  │  XGBoost Reg │  │  XGBoost Clf │  │  LP Optimizer │  │
│  └──────────────┘  └──────────────┘  └───────────────┘  │
│                                                          │
│       ┌─────────────────────────────────────┐           │
│       │         Inference Engine             │           │
│       │  Scaler → Encode → Predict → Return  │           │
│       └─────────────────────────────────────┘           │
└─────────────────────────────────────────────────────────┘
                         │ trained on
┌────────────────────────▼────────────────────────────────┐
│              ML PIPELINE                                 │
│  data_generator.py → preprocessor.py → trainer.py       │
│  429,600 records · 31 features · 80/20 time-based split  │
└─────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

### Prerequisites
- Python 3.10+

### Run Locally

**Step 1 — Install dependencies:**
```bash
pip install -r requirements.txt
```

**Step 2 — Generate data & train models:**
```bash
python src/pipeline/data_generator.py   # ~3 min — generates 429,600 records
python src/pipeline/preprocessor.py    # encodes features, saves scaler
python src/pipeline/trainer.py         # trains XGBoost models
```

**Step 3 — Launch API:**
```bash
python -m uvicorn src.api.main:app --reload --port 8000
# Visit: http://localhost:8000/docs
```

**Step 4 — Launch Dashboard (new terminal):**
```bash
python -m streamlit run dashboard/app.py
# Visit: http://localhost:8501
```

---

## 📡 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Service health + model status |
| `GET` | `/metrics` | Model performance metrics |
| `POST` | `/predict/demand` | Forecast ride demand for zone & time |
| `POST` | `/predict/surge` | Predict surge pricing multiplier |
| `POST` | `/predict/allocation` | Optimize driver allocation across zones |

### Example — Predict Demand
```bash
curl -X POST http://localhost:8000/predict/demand \
  -H "Content-Type: application/json" \
  -d '{
    "zone_id": 3,
    "zone_type": "cbd",
    "hour": 9,
    "day_of_week": 1,
    "month": 7,
    "weather": "rain",
    "is_weekend": 0,
    "has_event": 0,
    "drivers_available": 80,
    "demand_lag_1h": 145.0,
    "demand_lag_24h": 132.0,
    "demand_rolling_mean_24h": 138.0
  }'
```

### Example Response
```json
{
  "zone_id": 3,
  "hour": 9,
  "predicted_demand": 187,
  "demand_lower_bound": 159,
  "demand_upper_bound": 215,
  "demand_category": "HIGH",
  "confidence": 0.87
}
```

### Example — Predict Surge
```bash
curl -X POST http://localhost:8000/predict/surge \
  -H "Content-Type: application/json" \
  -d '{
    "zone_id": 3,
    "zone_type": "cbd",
    "hour": 18,
    "day_of_week": 4,
    "month": 7,
    "weather": "rain",
    "has_event": 1,
    "drivers_available": 30,
    "predicted_demand": 180,
    "supply_demand_ratio": 0.17
  }'
```

### Example Response
```json
{
  "zone_id": 3,
  "surge_class": 3,
  "surge_label": "High",
  "estimated_multiplier": 2.5,
  "recommended_price_factor": 2.5,
  "class_probabilities": {
    "class_0_None": 0.01,
    "class_1_Low": 0.02,
    "class_2_Medium": 0.08,
    "class_3_High": 0.89
  }
}
```

---

## 📁 Project Structure
```
rideiq/
├── src/
│   ├── pipeline/
│   │   ├── data_generator.py   # Synthetic dataset engine (429,600 records)
│   │   ├── preprocessor.py     # Feature engineering + encoding + scaling
│   │   └── trainer.py          # XGBoost training + evaluation + artifacts
│   ├── api/
│   │   ├── main.py             # FastAPI app + all routes
│   │   ├── schemas.py          # Pydantic v2 request/response models
│   │   └── predictor.py        # Inference engine (loads models + predicts)
│   └── models/
│       └── artifacts/          # Saved models + encoders + scaler (gitignored)
├── dashboard/
│   └── app.py                  # Streamlit dashboard
├── tests/
│   └── test_api.py             # 20+ pytest tests
├── requirements.txt
└── .gitignore
```

---

## 🧪 Tests
```bash
# Start the API first, then:
pytest tests/test_api.py -v --tb=short
```

20+ tests covering all endpoints — demand prediction, surge classification, driver allocation, health check, validation errors.

---

## 🔧 Roadmap

- [ ] Integrate real Uber/Ola open datasets for model fine-tuning
- [ ] Add LSTM layer for improved long-horizon demand forecasting
- [ ] Real-time WebSocket updates for live zone demand monitoring
- [ ] Add ETA prediction model as 4th endpoint
- [ ] Kubernetes deployment config for horizontal scaling

---

**Built with XGBoost · FastAPI · Streamlit · Scikit-learn · SciPy · Pandas · Python**
```

