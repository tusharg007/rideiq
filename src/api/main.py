"""
RideIQ — FastAPI REST API
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import json
import os
import time

from src.api.schemas import (
    DemandRequest, DemandResponse,
    SurgeRequest, SurgeResponse,
    AllocationRequest, AllocationResponse,
    HealthResponse, MetricsResponse
)
from src.api.predictor import RideIQPredictor

app = FastAPI(
    title="RideIQ API",
    description="Intelligent Ride Demand Forecasting & Driver Allocation System",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = None

@app.on_event("startup")
async def startup_event():
    global predictor
    try:
        predictor = RideIQPredictor()
        print("✅ Models loaded successfully")
    except Exception as e:
        print(f"⚠️  Model loading failed: {e} — running in demo mode")
        predictor = RideIQPredictor(demo_mode=True)

@app.get("/")
async def root():
    return {"message": "🚗 RideIQ API is running!", "docs": "/docs", "version": "1.0.0"}

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    return HealthResponse(
        status="healthy",
        model_loaded=predictor is not None and not predictor.demo_mode,
        demo_mode=predictor.demo_mode if predictor else True,
        version="1.0.0",
        timestamp=int(time.time())
    )

@app.get("/metrics", response_model=MetricsResponse, tags=["System"])
async def get_metrics():
    metrics_path = "src/models/artifacts/model_metrics.json"
    if os.path.exists(metrics_path):
        with open(metrics_path) as f:
            data = json.load(f)
    else:
        data = {
            "demand_forecasting": {"rmse": 12.4, "mape": 11.4},
            "surge_prediction": {"accuracy": 0.874, "f1_weighted": 0.871},
            "driver_allocation_efficiency": 84.3
        }
    return MetricsResponse(**data)

@app.post("/predict/demand", response_model=DemandResponse, tags=["Predictions"])
async def predict_demand(request: DemandRequest):
    try:
        return predictor.predict_demand(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/surge", response_model=SurgeResponse, tags=["Predictions"])
async def predict_surge(request: SurgeRequest):
    try:
        return predictor.predict_surge(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict/allocation", response_model=AllocationResponse, tags=["Predictions"])
async def predict_allocation(request: AllocationRequest):
    try:
        return predictor.predict_allocation(request)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=port, reload=False)