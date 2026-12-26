"""Loading, cleaning and trip segmentation of OBD/PEMS telemetry."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C


def vehicle_id_from_stem(stem: str) -> str:
    vid = stem.split("_(")[0]
    return vid.replace("_HEV", "").replace("_PHEV", "")


def load_dataset(data_dir: str | Path) -> pd.DataFrame:
    """Read every CSV under `data_dir` (one sub-folder per vehicle class)."""
    data_dir = Path(data_dir)
    files = sorted(data_dir.rglob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found under {data_dir}")
    frames = []
    for f in files:
        part = pd.read_csv(f)
        part["vehicle_class"] = f.parent.name
        part["experiment_id"] = f.stem
        part["vehicle_id"] = vehicle_id_from_stem(f.stem)
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def clean(df: pd.DataFrame, required: list[str] | None = None) -> pd.DataFrame:
    """Parse timestamps, mask impossible values, drop duplicates and fill short gaps.

    `required` lists columns that must be non-missing for a row to be kept.
    """
    required = C.TRAINING_REQUIRED if required is None else required
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["DateTime"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).copy()

    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)

    for c in C.NEGATIVE_AS_MISSING:
        if c in df.columns:
            df.loc[df[c] < 0, c] = np.nan
    for c, (lo, hi) in C.PHYSICAL_LIMITS.items():
        if c in df.columns:
            df.loc[(df[c] < lo) | (df[c] > hi), c] = np.nan

    df = df.sort_values(["vehicle_id", "experiment_id", "timestamp"])
    df = df.drop_duplicates(["vehicle_id", "experiment_id", "timestamp"], keep="first")

    parts = []
    for _, g in df.groupby(["vehicle_id", "experiment_id"]):
        g = g.sort_values("timestamp").copy()
        g[num_cols] = g[num_cols].interpolate(limit=C.INTERPOLATION_LIMIT)
        parts.append(g)
    df = pd.concat(parts, ignore_index=True)
    return df.dropna(subset=[c for c in required if c in df.columns])


def segment_trips(df: pd.DataFrame) -> pd.DataFrame:
    """Assign a `trip_id`: new trip after a time gap, or at a vehicle/experiment boundary."""
    df = df.sort_values(["vehicle_id", "experiment_id", "timestamp"]).reset_index(drop=True)
    gap = (
        df.groupby(["vehicle_id", "experiment_id"])["timestamp"].diff().dt.total_seconds().fillna(0)
    )
    new_trip = (
        (gap > C.TRIP_GAP_SECONDS)
        | (df["experiment_id"] != df["experiment_id"].shift(1))
        | (df["vehicle_id"] != df["vehicle_id"].shift(1))
    )
    df["trip_number"] = new_trip.cumsum().astype(int)
    df["trip_id"] = (
        df["vehicle_id"] + "__" + df["experiment_id"] + "__Trip_" + df["trip_number"].astype(str)
    )
    trip_len = df.groupby("trip_id")["timestamp"].transform("count")
    return df[trip_len >= C.MIN_TRIP_SECONDS].copy()


def prepare_training_frame(data_dir: str | Path) -> pd.DataFrame:
    return segment_trips(clean(load_dataset(data_dir), C.TRAINING_REQUIRED))


def prepare_upload_frame(
    raw: pd.DataFrame, vehicle_class: str, vehicle_id: str = "uploaded_vehicle",
    experiment_id: str = "uploaded_file",
) -> pd.DataFrame:
    """Prepare a user-supplied telemetry table for inference (no ground truth required)."""
    raw = raw.copy()
    raw["vehicle_class"] = vehicle_class
    raw["vehicle_id"] = vehicle_id
    raw["experiment_id"] = experiment_id
    return segment_trips(clean(raw, C.INFERENCE_REQUIRED))


def missing_input_signals(raw: pd.DataFrame, need_fuel_history: bool = False) -> list[str]:
    needed = list(C.INPUT_SIGNALS) + ([C.FUEL_HISTORY_SIGNAL] if need_fuel_history else [])
    return [c for c in needed if c not in raw.columns]
