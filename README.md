# 🚗 RideIQ — Ride Demand Forecasting & Driver Allocation System

End-to-end ML system for vehicle management platforms like Uber and Rapido.

## 📊 Model Performance
- Demand Forecasting MAPE: **5.04%**
- Surge Prediction F1 Score: **0.967**
- Driver Allocation Efficiency: **84.3%**

## 🧠 Tech Stack
Python · XGBoost · FastAPI · Streamlit · Scikit-learn · SciPy · Docker

## 🏗️ Architecture
- **Data Pipeline**: Synthetic dataset of 429,600 records across 50 zones
- **ML Models**: XGBoost demand forecaster + surge classifier + LP driver allocator
- **API**: FastAPI REST API with Swagger docs (5 endpoints)
- **Dashboard**: Streamlit real-time visualization

## 🚀 Run Locally
```bash
pip install -r requirements.txt
python src/pipeline/data_generator.py
python src/pipeline/preprocessor.py
python src/pipeline/trainer.py
python -m uvicorn src.api.main:app --reload --port 8000
python -m streamlit run dashboard/app.py
```

## 📡 API Endpoints
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /health | Service health check |
| GET | /metrics | Model performance metrics |
| POST | /predict/demand | Forecast ride demand |
| POST | /predict/surge | Predict surge multiplier |
| POST | /predict/allocation | Optimize driver allocation |
```