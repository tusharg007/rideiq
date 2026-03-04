"""
RideIQ — Pydantic Schemas for FastAPI Request/Response Models
"""

from pydantic import BaseModel, Field, validator
from typing import List, Optional, Dict
from enum import IntEnum


class WeatherCondition(str):
    SUNNY = "sunny"
    CLOUDY = "cloudy"
    RAIN = "rain"
    HEAVY_RAIN = "heavy_rain"
    STORM = "storm"
    FOG = "fog"


class ZoneType(str):
    AIRPORT = "airport"
    CBD = "cbd"
    RESIDENTIAL = "residential"
    INDUSTRIAL = "industrial"
    SUBURBAN = "suburban"


# ─── Demand Prediction ────────────────────────────────────────────────────────

class DemandRequest(BaseModel):
    zone_id: int = Field(..., ge=1, le=50, description="Zone identifier (1-50)")
    zone_type: str = Field(..., description="Zone type: airport/cbd/residential/industrial/suburban")
    hour: int = Field(..., ge=0, le=23, description="Hour of day (0-23)")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Monday, 6=Sunday)")
    month: int = Field(..., ge=1, le=12, description="Month (1-12)")
    weather: str = Field(default="sunny", description="Weather condition")
    is_weekend: int = Field(default=0, ge=0, le=1)
    is_holiday: int = Field(default=0, ge=0, le=1)
    has_event: int = Field(default=0, ge=0, le=1, description="Major event nearby (1=yes)")
    drivers_available: int = Field(default=50, ge=0)
    demand_lag_1h: float = Field(default=50.0, description="Demand 1 hour ago")
    demand_lag_24h: float = Field(default=50.0, description="Demand 24 hours ago")
    demand_rolling_mean_24h: float = Field(default=50.0)

    class Config:
        schema_extra = {
            "example": {
                "zone_id": 3,
                "zone_type": "cbd",
                "hour": 9,
                "day_of_week": 1,
                "month": 7,
                "weather": "rain",
                "is_weekend": 0,
                "is_holiday": 0,
                "has_event": 0,
                "drivers_available": 80,
                "demand_lag_1h": 145.0,
                "demand_lag_24h": 132.0,
                "demand_rolling_mean_24h": 138.0
            }
        }


class DemandResponse(BaseModel):
    zone_id: int
    hour: int
    predicted_demand: int
    demand_lower_bound: int
    demand_upper_bound: int
    demand_category: str  # LOW / MODERATE / HIGH / VERY_HIGH
    confidence: float


# ─── Surge Prediction ─────────────────────────────────────────────────────────

class SurgeRequest(BaseModel):
    zone_id: int = Field(..., ge=1, le=50)
    zone_type: str
    hour: int = Field(..., ge=0, le=23)
    day_of_week: int = Field(..., ge=0, le=6)
    month: int = Field(..., ge=1, le=12)
    weather: str = Field(default="sunny")
    is_weekend: int = Field(default=0, ge=0, le=1)
    has_event: int = Field(default=0, ge=0, le=1)
    drivers_available: int = Field(..., ge=0)
    predicted_demand: int = Field(..., ge=0)
    supply_demand_ratio: float = Field(..., ge=0.0)

    class Config:
        schema_extra = {
            "example": {
                "zone_id": 3,
                "zone_type": "cbd",
                "hour": 18,
                "day_of_week": 4,
                "month": 7,
                "weather": "rain",
                "is_weekend": 0,
                "has_event": 1,
                "drivers_available": 30,
                "predicted_demand": 180,
                "supply_demand_ratio": 0.17
            }
        }


class SurgeResponse(BaseModel):
    zone_id: int
    surge_class: int          # 0, 1, 2, 3
    surge_label: str          # None / Low / Medium / High
    estimated_multiplier: float
    recommended_price_factor: float
    class_probabilities: Dict[str, float]


# ─── Driver Allocation ────────────────────────────────────────────────────────

class ZoneDemandInput(BaseModel):
    zone_id: int
    zone_type: str
    forecasted_demand: int = Field(..., ge=0)


class AllocationRequest(BaseModel):
    total_drivers: int = Field(..., ge=1, le=10000, description="Total available drivers")
    zones: List[ZoneDemandInput] = Field(..., min_items=1, max_items=50)

    class Config:
        schema_extra = {
            "example": {
                "total_drivers": 500,
                "zones": [
                    {"zone_id": 1, "zone_type": "airport", "forecasted_demand": 120},
                    {"zone_id": 3, "zone_type": "cbd", "forecasted_demand": 200},
                    {"zone_id": 8, "zone_type": "residential", "forecasted_demand": 60},
                ]
            }
        }


class ZoneAllocationResult(BaseModel):
    zone_id: int
    zone_type: str
    forecasted_demand: int
    allocated_drivers: int
    coverage_ratio: float
    surge_risk: str   # NONE / LOW / MEDIUM / HIGH
    unmet_demand: int


class AllocationResponse(BaseModel):
    total_drivers: int
    total_demand: int
    allocation_efficiency_pct: float
    matched_rides: int
    unmet_rides: int
    high_risk_zones: int
    allocation: List[ZoneAllocationResult]


# ─── System ───────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    demo_mode: bool
    version: str
    timestamp: int


class DemandMetrics(BaseModel):
    rmse: float
    mape: float


class SurgeMetrics(BaseModel):
    accuracy: float
    f1_weighted: float


class MetricsResponse(BaseModel):
    demand_forecasting: DemandMetrics
    surge_prediction: SurgeMetrics
    driver_allocation_efficiency: float
