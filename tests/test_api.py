"""
RideIQ — API Tests
Run with: pytest tests/test_api.py -v
"""

import pytest
import sys
import os
sys.path.insert(0, "src/api")

from fastapi.testclient import TestClient

# Import app — will run in demo mode without trained models
from main import app

client = TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200(self):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_has_required_fields(self):
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert "version" in data
        assert "model_loaded" in data

    def test_health_status_is_healthy(self):
        response = client.get("/health")
        assert response.json()["status"] == "healthy"


class TestMetricsEndpoint:
    def test_metrics_returns_200(self):
        response = client.get("/metrics")
        assert response.status_code == 200

    def test_metrics_has_demand_metrics(self):
        data = client.get("/metrics").json()
        assert "demand_forecasting" in data
        assert "mape" in data["demand_forecasting"]

    def test_metrics_has_surge_metrics(self):
        data = client.get("/metrics").json()
        assert "surge_prediction" in data
        assert "f1_weighted" in data["surge_prediction"]


class TestDemandPrediction:
    BASE_PAYLOAD = {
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

    def test_demand_returns_200(self):
        response = client.post("/predict/demand", json=self.BASE_PAYLOAD)
        assert response.status_code == 200

    def test_demand_predicted_demand_is_non_negative(self):
        response = client.post("/predict/demand", json=self.BASE_PAYLOAD)
        data = response.json()
        assert data["predicted_demand"] >= 0

    def test_demand_bounds_are_valid(self):
        response = client.post("/predict/demand", json=self.BASE_PAYLOAD)
        data = response.json()
        assert data["demand_lower_bound"] <= data["predicted_demand"]
        assert data["demand_upper_bound"] >= data["predicted_demand"]

    def test_demand_category_is_valid(self):
        response = client.post("/predict/demand", json=self.BASE_PAYLOAD)
        data = response.json()
        assert data["demand_category"] in ["LOW", "MODERATE", "HIGH", "VERY_HIGH"]

    def test_demand_with_rain_weather(self):
        payload = {**self.BASE_PAYLOAD, "weather": "heavy_rain"}
        response = client.post("/predict/demand", json=payload)
        assert response.status_code == 200

    def test_demand_airport_zone(self):
        payload = {**self.BASE_PAYLOAD, "zone_id": 1, "zone_type": "airport", "hour": 6}
        response = client.post("/predict/demand", json=payload)
        assert response.status_code == 200

    def test_demand_invalid_hour_fails(self):
        payload = {**self.BASE_PAYLOAD, "hour": 25}
        response = client.post("/predict/demand", json=payload)
        assert response.status_code == 422  # Validation error

    def test_demand_invalid_zone_fails(self):
        payload = {**self.BASE_PAYLOAD, "zone_id": 99}
        response = client.post("/predict/demand", json=payload)
        assert response.status_code == 422


class TestSurgePrediction:
    BASE_PAYLOAD = {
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

    def test_surge_returns_200(self):
        response = client.post("/predict/surge", json=self.BASE_PAYLOAD)
        assert response.status_code == 200

    def test_surge_class_is_valid(self):
        response = client.post("/predict/surge", json=self.BASE_PAYLOAD)
        data = response.json()
        assert data["surge_class"] in [0, 1, 2, 3]

    def test_surge_label_matches_class(self):
        response = client.post("/predict/surge", json=self.BASE_PAYLOAD)
        data = response.json()
        label_map = {0: "None", 1: "Low", 2: "Medium", 3: "High"}
        assert data["surge_label"] == label_map[data["surge_class"]]

    def test_surge_multiplier_positive(self):
        response = client.post("/predict/surge", json=self.BASE_PAYLOAD)
        data = response.json()
        assert data["estimated_multiplier"] >= 1.0

    def test_no_surge_when_oversupply(self):
        payload = {**self.BASE_PAYLOAD, "supply_demand_ratio": 2.0, "drivers_available": 360}
        response = client.post("/predict/surge", json=payload)
        data = response.json()
        assert data["surge_class"] == 0


class TestAllocationPrediction:
    BASE_PAYLOAD = {
        "total_drivers": 500,
        "zones": [
            {"zone_id": 1, "zone_type": "airport", "forecasted_demand": 120},
            {"zone_id": 3, "zone_type": "cbd", "forecasted_demand": 200},
            {"zone_id": 8, "zone_type": "residential", "forecasted_demand": 60},
        ]
    }

    def test_allocation_returns_200(self):
        response = client.post("/predict/allocation", json=self.BASE_PAYLOAD)
        assert response.status_code == 200

    def test_allocation_total_drivers_not_exceeded(self):
        response = client.post("/predict/allocation", json=self.BASE_PAYLOAD)
        data = response.json()
        total_allocated = sum(a["allocated_drivers"] for a in data["allocation"])
        assert total_allocated <= self.BASE_PAYLOAD["total_drivers"]

    def test_allocation_efficiency_between_0_and_100(self):
        response = client.post("/predict/allocation", json=self.BASE_PAYLOAD)
        data = response.json()
        assert 0 <= data["allocation_efficiency_pct"] <= 100

    def test_allocation_returns_all_zones(self):
        response = client.post("/predict/allocation", json=self.BASE_PAYLOAD)
        data = response.json()
        assert len(data["allocation"]) == len(self.BASE_PAYLOAD["zones"])

    def test_allocation_surge_risk_valid(self):
        response = client.post("/predict/allocation", json=self.BASE_PAYLOAD)
        data = response.json()
        for zone in data["allocation"]:
            assert zone["surge_risk"] in ["NONE", "LOW", "MEDIUM", "HIGH"]
