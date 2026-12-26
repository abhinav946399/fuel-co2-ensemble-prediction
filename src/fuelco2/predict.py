"""Inference: turn raw telemetry into forecasts using a saved model bundle."""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import config as C, data, features


class Predictor:
    def __init__(self, bundle: dict):
        self.bundle = bundle
        self.model = bundle["model"]
        self.feature_cols = bundle["feature_cols"]
        self.target = bundle["target"]
        self.horizon = bundle["horizon"]

    @classmethod
    def load(cls, path: str | Path) -> "Predictor":
        return cls(joblib.load(path))

    @property
    def needs_fuel_history(self) -> bool:
        return bool(self.bundle.get("target_history", self.target == "fuel"))

    def missing_columns(self, raw: pd.DataFrame) -> list[str]:
        return data.missing_input_signals(raw, need_fuel_history=self.needs_fuel_history)

    def build_features(self, raw: pd.DataFrame, vehicle_class: str,
                       vehicle_id: str = "uploaded_vehicle") -> pd.DataFrame:
        missing = self.missing_columns(raw)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        if vehicle_class not in C.VEHICLE_CLASSES:
            raise ValueError(f"vehicle_class must be one of {C.VEHICLE_CLASSES}")
        trips = data.prepare_upload_frame(raw, vehicle_class, vehicle_id)
        if trips.empty:
            raise ValueError("No usable trips: need at least 30 s of continuous data.")
        feats = features.add_features(trips, with_fuel_history=self.needs_fuel_history,
                                      extended=bool(self.bundle.get("extended", False)))
        return feats.dropna(subset=self.feature_cols).copy()

    def predict(self, raw: pd.DataFrame, vehicle_class: str,
                vehicle_id: str = "uploaded_vehicle") -> pd.DataFrame:
        """Forecast the target `horizon` seconds ahead for every second with enough history."""
        feats = self.build_features(raw, vehicle_class, vehicle_id)
        if feats.empty:
            raise ValueError("No rows have enough history (need ~5 s of lead-in per trip).")
        pred = np.clip(self.model.predict(feats[self.feature_cols].values), 0, None)
        return pd.DataFrame({
            "trip_id": feats["trip_id"].values,
            "timestamp": feats["timestamp"].values,
            "forecast_time": feats["timestamp"].values + np.timedelta64(self.horizon, "s"),
            "predicted": pred,
            "target": C.TARGETS[self.target],
            "horizon_s": self.horizon,
        })
