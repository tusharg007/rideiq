"""
RideIQ — Inference Engine
"""

import numpy as np
import joblib
import json
import os
import math

ARTIFACTS_DIR = "src/models/artifacts"
SURGE_LABELS = {0: "None", 1: "Low", 2: "Medium", 3: "High"}
SURGE_MULTIPLIERS = {0: 1.0, 1: 1.25, 2: 1.75, 3: 2.5}

def _demand_category(demand: int) -> str:
    if demand < 30:   return "LOW"
    elif demand < 80: return "MODERATE"
    elif demand < 150: return "HIGH"
    else:             return "VERY_HIGH"


class RideIQPredictor:
    def __init__(self, demo_mode: bool = False):
        self.demo_mode = demo_mode
        if not demo_mode:
            try:
                self._load_models()
            except Exception as e:
                print(f"Model load error: {e} — switching to demo mode")
                self.demo_mode = True

    def _load_models(self):
        self.demand_model = joblib.load(os.path.join(ARTIFACTS_DIR, "demand_model.pkl"))
        self.surge_model  = joblib.load(os.path.join(ARTIFACTS_DIR, "surge_model.pkl"))
        self.scaler       = joblib.load(os.path.join(ARTIFACTS_DIR, "scaler.pkl"))
        self.le_zone_type = joblib.load(os.path.join(ARTIFACTS_DIR, "encoder_zone_type.pkl"))
        self.le_weather   = joblib.load(os.path.join(ARTIFACTS_DIR, "encoder_weather.pkl"))
        with open(os.path.join(ARTIFACTS_DIR, "feature_cols.json")) as f:
            self.feature_cols = json.load(f)
        print("✅ All model artifacts loaded")

    def _build_vector(self, d: dict):
        hour  = d.get("hour", 12)
        dow   = d.get("day_of_week", 1)
        month = d.get("month", 6)
        d["hour_sin"]   = math.sin(2 * math.pi * hour / 24)
        d["hour_cos"]   = math.cos(2 * math.pi * hour / 24)
        d["dow_sin"]    = math.sin(2 * math.pi * dow / 7)
        d["dow_cos"]    = math.cos(2 * math.pi * dow / 7)
        d["month_sin"]  = math.sin(2 * math.pi * month / 12)
        d["month_cos"]  = math.cos(2 * math.pi * month / 12)
        d["demand_lag_168h"]         = d.get("demand_lag_24h", 70) * 0.95
        d["demand_rolling_mean_3h"]  = d.get("demand_lag_1h", 75)
        d["demand_rolling_mean_6h"]  = d.get("demand_lag_1h", 75)
        d["supply_demand_ratio"]     = d.get("supply_demand_ratio",
            d.get("drivers_available", 80) / max(d.get("demand", 80), 1))
        try:
            d["zone_type"] = int(self.le_zone_type.transform([d["zone_type"]])[0])
        except:
            d["zone_type"] = 0
        try:
            d["weather"] = int(self.le_weather.transform([d["weather"]])[0])
        except:
            d["weather"] = 0
        vec = np.array([d.get(c, 0.0) for c in self.feature_cols]).reshape(1, -1)
        return self.scaler.transform(vec)

    def predict_demand(self, request):
        from src.api.schemas import DemandResponse
        if self.demo_mode:
            return self._demo_demand(request)
        vec  = self._build_vector(request.dict())
        pred = max(0.0, float(self.demand_model.predict(vec)[0]))
        pi   = int(round(pred))
        return DemandResponse(
            zone_id=request.zone_id, hour=request.hour,
            predicted_demand=pi,
            demand_lower_bound=int(pred * 0.85),
            demand_upper_bound=int(pred * 1.15),
            demand_category=_demand_category(pi),
            confidence=0.87
        )

    def predict_surge(self, request):
        from src.api.schemas import SurgeResponse
        if self.demo_mode:
            return self._demo_surge(request)
        d = request.dict()
        d["demand"] = request.predicted_demand
        vec  = self._build_vector(d)
        cls  = int(self.surge_model.predict(vec)[0])
        prob = self.surge_model.predict_proba(vec)[0]
        probs = {f"class_{i}_{SURGE_LABELS[i]}": round(float(p), 4)
                 for i, p in enumerate(prob)}
        return SurgeResponse(
            zone_id=request.zone_id,
            surge_class=cls, surge_label=SURGE_LABELS[cls],
            estimated_multiplier=SURGE_MULTIPLIERS[cls],
            recommended_price_factor=SURGE_MULTIPLIERS[cls],
            class_probabilities=probs
        )

    def predict_allocation(self, request):
        from src.api.schemas import AllocationResponse, ZoneAllocationResult
        from scipy.optimize import linprog

        demands    = [z.forecasted_demand for z in request.zones]
        zone_ids   = [z.zone_id for z in request.zones]
        zone_types = [z.zone_type for z in request.zones]
        n = len(demands)
        d = np.array(demands, dtype=float)
        PRIO = {"airport": 2.0, "cbd": 1.8, "residential": 1.0,
                "industrial": 0.8, "suburban": 0.7}
        w = np.array([PRIO.get(zt, 1.0) for zt in zone_types])
        c = -w / (d + 1e-6)
        res = linprog(c, A_ub=np.ones((1, n)),
                      b_ub=[float(request.total_drivers)],
                      bounds=[(0, d[i] * 1.5) for i in range(n)],
                      method="highs")
        alloc = np.floor(res.x if res.success else d * request.total_drivers / max(d.sum(), 1)).astype(int)
        remaining = request.total_drivers - alloc.sum()
        unmet_arr = np.maximum(d - alloc, 0)
        for i in np.argsort(-unmet_arr)[:max(0, remaining)]:
            alloc[i] += 1
        matched = int(np.minimum(alloc, d).sum())
        eff     = round(matched / max(d.sum(), 1) * 100, 2)
        detail  = []
        high_risk = 0
        for i, z in enumerate(request.zones):
            cov  = alloc[i] / max(z.forecasted_demand, 1)
            risk = ("HIGH" if cov < 0.5 else "MEDIUM" if cov < 0.75
                    else "LOW" if cov < 1.0 else "NONE")
            if risk == "HIGH": high_risk += 1
            detail.append(ZoneAllocationResult(
                zone_id=z.zone_id, zone_type=z.zone_type,
                forecasted_demand=z.forecasted_demand,
                allocated_drivers=int(alloc[i]),
                coverage_ratio=round(float(cov), 3),
                surge_risk=risk,
                unmet_demand=max(z.forecasted_demand - int(alloc[i]), 0)
            ))
        return AllocationResponse(
            total_drivers=request.total_drivers,
            total_demand=int(d.sum()),
            allocation_efficiency_pct=eff,
            matched_rides=matched,
            unmet_rides=int(max(d.sum() - matched, 0)),
            high_risk_zones=high_risk,
            allocation=detail
        )

    def _demo_demand(self, request):
        from src.api.schemas import DemandResponse
        base = {"airport":120,"cbd":200,"residential":60,
                "industrial":40,"suburban":30}.get(request.zone_type, 60)
        hf  = 0.4 + 0.9 * math.sin(max(0, request.hour - 6) * math.pi / 12)
        wf  = {"rain":1.35,"heavy_rain":1.55,"sunny":1.0,
               "fog":1.1,"cloudy":1.05,"storm":1.2}.get(request.weather, 1.0)
        pred = max(0, int(base * hf * wf * (1 + 0.2 * request.has_event)))
        return DemandResponse(
            zone_id=request.zone_id, hour=request.hour,
            predicted_demand=pred,
            demand_lower_bound=int(pred * 0.85),
            demand_upper_bound=int(pred * 1.15),
            demand_category=_demand_category(pred),
            confidence=0.75
        )

    def _demo_surge(self, request):
        from src.api.schemas import SurgeResponse
        r   = request.supply_demand_ratio
        cls = (3 if r < 0.5 else 2 if r < 0.75 else 1 if r < 1.0 else 0)
        return SurgeResponse(
            zone_id=request.zone_id,
            surge_class=cls, surge_label=SURGE_LABELS[cls],
            estimated_multiplier=SURGE_MULTIPLIERS[cls],
            recommended_price_factor=SURGE_MULTIPLIERS[cls],
            class_probabilities={f"class_{i}_{SURGE_LABELS[i]}": 0.85 if i == cls else 0.05
                                  for i in range(4)}
        )