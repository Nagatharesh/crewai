"""Risk model abstraction.

Two implementations:
  * HeuristicRiskModel  - deterministic, dependency-free, always available.
  * XGBoostRiskModel    - trains/loads an XGBoost regressor on the same features.

`build_risk_model` selects the active model based on settings (risk_model=auto
falls back to heuristic when xgboost is unavailable).
"""

from __future__ import annotations

import abc
import os
from dataclasses import dataclass

import numpy as np

from app.config import settings
from app.models.domain import RiskLevel
from app.models.schemas import BehaviorSummary, RiskFeatures


@dataclass
class RiskResult:
    score: float
    level: RiskLevel
    features: RiskFeatures
    explanation: list[str]
    model_name: str


def _features_from_behavior(behavior: BehaviorSummary) -> RiskFeatures:
    weekend_gap = 0.0
    if behavior.weekend_adherence_rate is not None and behavior.weekday_adherence_rate is not None:
        weekend_gap = round(behavior.weekday_adherence_rate - behavior.weekend_adherence_rate, 1)
    return RiskFeatures(
        adherence_rate=behavior.adherence_rate,
        missed_doses=behavior.missed_doses,
        average_delay_minutes=behavior.average_delay_minutes,
        max_consecutive_misses=behavior.max_consecutive_misses,
        weekend_gap=weekend_gap,
        evening_miss_rate=behavior.evening_miss_rate or 0.0,
    )


def _level_for(score: float) -> RiskLevel:
    if score >= 66:
        return RiskLevel.HIGH
    if score >= 33:
        return RiskLevel.MODERATE
    return RiskLevel.LOW


class RiskModel(abc.ABC):
    name = "base"

    @abc.abstractmethod
    def predict(self, behavior: BehaviorSummary) -> RiskResult:
        raise NotImplementedError


class HeuristicRiskModel(RiskModel):
    name = "heuristic"

    def predict(self, behavior: BehaviorSummary) -> RiskResult:
        f = _features_from_behavior(behavior)
        score = (100 - f.adherence_rate) * 0.6
        score += min(f.missed_doses, 14) * 1.5
        score += min(f.average_delay_minutes / 5.0, 20.0)
        score += min(f.max_consecutive_misses, 7) * 2.0
        score += max(0.0, f.weekend_gap) * 0.3
        score += max(0.0, f.evening_miss_rate - 30) * 0.2
        score = float(np.clip(round(score, 1), 0, 100))

        explanation = _explain(f, score)
        return RiskResult(score, _level_for(score), f, explanation, self.name)


def _explain(f: RiskFeatures, score: float) -> list[str]:
    reasons: list[str] = []
    if f.missed_doses >= 1:
        reasons.append(f"Missed {f.missed_doses} dose(s) in the window.")
    if f.adherence_rate < 80:
        reasons.append(f"Adherence is low at {f.adherence_rate}%.")
    if f.max_consecutive_misses >= 3:
        reasons.append(f"Up to {f.max_consecutive_misses} consecutive missed doses.")
    if f.average_delay_minutes >= 20:
        reasons.append(f"Average delay increased to {f.average_delay_minutes:.0f} minutes.")
    if f.evening_miss_rate >= 40:
        reasons.append(f"High evening miss rate ({f.evening_miss_rate:.0f}%).")
    if f.weekend_gap >= 10:
        reasons.append(f"Weekend adherence is {f.weekend_gap:.0f} pts below weekdays.")
    if not reasons:
        reasons.append("Adherence is strong; no major risk drivers found.")
    return reasons


class XGBoostRiskModel(RiskModel):
    name = "xgboost"

    FEATURE_ORDER = [
        "adherence_rate",
        "missed_doses",
        "average_delay_minutes",
        "max_consecutive_misses",
        "weekend_gap",
        "evening_miss_rate",
    ]

    def __init__(self, model_path: str, booster=None):
        self.model_path = model_path
        self._booster = booster or self._load_or_train()

    def _load_or_train(self):
        import xgboost as xgb

        if os.path.exists(self.model_path):
            return xgb.Booster(model_file=self.model_path)

        X, y = _synthetic_dataset(4000)
        dtrain = xgb.DMatrix(X, label=y)
        params = {"objective": "reg:squarederror", "max_depth": 4, "eta": 0.1, "seed": 42}
        booster = xgb.train(params, dtrain, num_boost_round=80)
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        booster.save_model(self.model_path)
        return booster

    def _vector(self, f: RiskFeatures) -> np.ndarray:
        return np.array([[getattr(f, k) for k in self.FEATURE_ORDER]], dtype=float)

    def predict(self, behavior: BehaviorSummary) -> RiskResult:
        import xgboost as xgb

        f = _features_from_behavior(behavior)
        score = float(np.clip(round(self._booster.predict(xgb.DMatrix(self._vector(f)))[0], 1), 0, 100))
        explanation = _explain(f, score)
        return RiskResult(score, _level_for(score), f, explanation, self.name)


def _synthetic_dataset(n: int):
    rng = np.random.default_rng(42)
    adherence = rng.uniform(30, 100, n)
    missed = np.clip((100 - adherence) / 100 * 30 + rng.normal(0, 2, n), 0, 30)
    delay = np.clip((100 - adherence) * 0.8 + rng.normal(0, 8, n), 0, 120)
    consec = np.clip((100 - adherence) / 25 + rng.normal(0, 1, n), 0, 10)
    weekend_gap = rng.uniform(-20, 30, n)
    evening_miss = rng.uniform(0, 100, n)

    X = np.column_stack([adherence, missed, delay, consec, weekend_gap, evening_miss])
    y = (
        (100 - adherence) * 0.7
        + np.clip(missed, 0, 14) * 1.0
        + np.clip(delay / 5, 0, 15)
        + np.clip(consec, 0, 10) * 1.5
        + np.clip(weekend_gap, 0, None) * 0.2
        + np.clip(evening_miss - 30, 0, None) * 0.15
    )
    y = np.clip(y, 0, 100)
    return X, y


_RISK_MODEL: RiskModel | None = None


def build_risk_model() -> RiskModel:
    global _RISK_MODEL
    if _RISK_MODEL is not None:
        return _RISK_MODEL

    choice = settings.risk_model.lower()
    if choice in ("xgboost", "auto"):
        try:
            _RISK_MODEL = XGBoostRiskModel(settings.risk_model_path)
            return _RISK_MODEL
        except Exception:
            if choice == "xgboost":
                raise
    _RISK_MODEL = HeuristicRiskModel()
    return _RISK_MODEL


def predict_risk(behavior: BehaviorSummary) -> RiskResult:
    return build_risk_model().predict(behavior)
