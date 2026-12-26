"""Feature engineering. Every statistic is causal (uses the current and past seconds only),
and is computed inside a single trip so that nothing leaks across trips."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def _safe_name(col: str) -> str:
    return col.replace("[", "").replace("]", "").replace(".", "_").replace(" ", "_")


def add_features(df: pd.DataFrame, with_fuel_history: bool = False, extended: bool = False) -> pd.DataFrame:
    """Add engineered columns. `df` must already carry `trip_id` (see data.segment_trips)."""
    df = df.sort_values(["trip_id", "timestamp"]).reset_index(drop=True)
    g = df.groupby("trip_id")

    # driving dynamics
    df["engine_load"] = 100 * df["Intake Manifold Absolute Pressure [kpa]"] / df["Barometric Pressure [kpa]"]
    df["jerk"] = g["Acceleration [m.s-2]"].diff().fillna(0)
    df["rpm_change"] = g["Engine Speed [rpm]"].diff().fillna(0)
    df["speed_change"] = g["Vehicle Speed [km.h-1]"].diff().fillna(0)
    df["v_a"] = df["Vehicle Speed [km.h-1]"] * df["Acceleration [m.s-2]"]
    df["power_proxy"] = df["engine_load"] * df["Engine Speed [rpm]"] / 1000
    df["rpm_per_speed"] = df["Engine Speed [rpm]"] / (df["Vehicle Speed [km.h-1]"] + 1)

    # behavioural flags
    df["is_idle"] = ((df["Vehicle Speed [km.h-1]"] < C.IDLE_SPEED) & (df["Engine Speed [rpm]"] < C.IDLE_RPM)).astype(int)
    df["hard_accel"] = (df["Acceleration [m.s-2]"] > C.HARD_ACCEL).astype(int)
    df["hard_brake"] = (df["Acceleration [m.s-2]"] < C.HARD_BRAKE).astype(int)
    df["high_speed"] = (df["Vehicle Speed [km.h-1]"] > C.HIGH_SPEED).astype(int)
    df["stop_go"] = ((df["Vehicle Speed [km.h-1]"] < 5) & (df["speed_change"].abs() > 0.4)).astype(int)

    # trip-level running statistics
    g = df.groupby("trip_id")
    dt = g["timestamp"].diff().dt.total_seconds().fillna(1).clip(0, 60)
    df["dist_inc"] = df["Vehicle Speed [km.h-1]"] * dt / 3600
    g = df.groupby("trip_id")
    df["trip_distance"] = g["dist_inc"].cumsum()
    df["trip_max_speed"] = g["Vehicle Speed [km.h-1]"].cummax()
    df["trip_mean_speed"] = g["Vehicle Speed [km.h-1]"].transform(lambda s: s.expanding().mean())
    df["trip_mean_rpm"] = g["Engine Speed [rpm]"].transform(lambda s: s.expanding().mean())
    df["idle_frac"] = g["is_idle"].transform(lambda s: s.expanding().mean())

    # temporal
    g = df.groupby("trip_id")
    df["trip_start"] = g["timestamp"].transform("min")
    df["elapsed"] = (df["timestamp"] - df["trip_start"]).dt.total_seconds()
    df["cold_start"] = (df["elapsed"] <= C.COLD_START_SECONDS).astype(int)
    df["hour"] = df["timestamp"].dt.hour
    for cls in C.VEHICLE_CLASSES:  # fixed set of columns so training and inference agree
        df[f"class_{cls}"] = (df["vehicle_class"] == cls).astype(int)

    # lags and rolling statistics
    new_cols = {}
    for col in C.LAG_SOURCE_COLUMNS:
        name = _safe_name(col)
        gg = df.groupby("trip_id")[col]
        for lag in C.LAGS:
            new_cols[f"{name}_lag_{lag}"] = gg.shift(lag)
        for w in C.ROLLING_WINDOWS:
            new_cols[f"{name}_rmean_{w}"] = gg.transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())
            new_cols[f"{name}_rstd_{w}"] = gg.transform(lambda s, w=w: s.rolling(w, min_periods=2).std()).fillna(0)
    df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

    if extended:
        df = _add_extended(df)

    if with_fuel_history:
        gg = df.groupby("trip_id")[C.FUEL_HISTORY_SIGNAL]
        for lag in C.FUEL_LAGS:
            df[f"fuel_lag{lag}"] = gg.shift(lag)
    return df


def _add_extended(df: pd.DataFrame) -> pd.DataFrame:
    """Extra causal features: air-flow physics, longer history, recent-stop context.

    Everything uses the current and past seconds of the same trip only.
    """
    spd, acc, rpm = "Vehicle Speed [km.h-1]", "Acceleration [m.s-2]", "Engine Speed [rpm]"
    maf, phi = "Mass Air Flow Rate [g.s-1]", "Phi"
    new = {}
    # physics: fuel burned is roughly (air flow x equivalence ratio) / stoichiometric ratio
    new["air_fuel_est"] = df[maf] * df[phi] / C.AIR_FUEL_RATIO
    new["maf_per_rpm"] = df[maf] / (df[rpm] + 1)
    new["speed_sq"] = df[spd] ** 2
    new["accel_pos"] = df[acc].clip(lower=0)
    new["accel_neg"] = df[acc].clip(upper=0)
    tmp = pd.concat([df[["trip_id"]], pd.DataFrame(new, index=df.index)], axis=1)
    tmp[spd], tmp[acc], tmp[rpm], tmp["engine_load"] = df[spd], df[acc], df[rpm], df["engine_load"]

    g = tmp.groupby("trip_id")
    sources = {"spd": spd, "acc": acc, "rpm": rpm, "load": "engine_load", "afe": "air_fuel_est"}
    for key, col in sources.items():
        for w in C.EXT_WINDOWS:
            new[f"x_{key}_rmean_{w}"] = g[col].transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())
        for w in C.EXT_STD_WINDOWS:
            new[f"x_{key}_rstd_{w}"] = g[col].transform(lambda s, w=w: s.rolling(w, min_periods=2).std()).fillna(0)
    for key, col in (("spd", spd), ("afe", "air_fuel_est")):
        for span in (5, 15):
            new[f"x_{key}_ewm_{span}"] = g[col].transform(lambda s, sp=span: s.ewm(span=sp, adjust=False).mean())
    for key, col in (("spd", spd), ("acc", acc), ("afe", "air_fuel_est")):
        for lag in C.EXT_LAGS:
            new[f"x_{key}_lag_{lag}"] = g[col].shift(lag)
    new["x_acc_max_10"] = g[acc].transform(lambda s: s.rolling(10, min_periods=1).max())
    new["x_spd_max_30"] = g[spd].transform(lambda s: s.rolling(30, min_periods=1).max())
    # time and distance since the vehicle was last (almost) stopped
    stopped = (df[spd] < C.STOP_SPEED).astype(int)
    stop_count = stopped.groupby(df["trip_id"]).cumsum()
    run = pd.DataFrame({"trip_id": df["trip_id"], "stop_count": stop_count, "d": df["dist_inc"]})
    new["x_secs_since_stop"] = run.groupby(["trip_id", "stop_count"]).cumcount()
    new["x_dist_since_stop"] = run.groupby(["trip_id", "stop_count"])["d"].cumsum()
    return pd.concat([df, pd.DataFrame(new, index=df.index).drop(columns=[c for c in new if c in df.columns])], axis=1)


def add_target(df: pd.DataFrame, target: str, horizon: int) -> pd.DataFrame:
    """`y` = the target signal `horizon` seconds into the future, within the same trip."""
    df = df.copy()
    df["y"] = df.groupby("trip_id")[C.TARGETS[target]].shift(-horizon)
    return df


def feature_columns(df: pd.DataFrame, target: str) -> list[str]:
    drop = set(C.NON_FEATURES)
    if target == "co2":
        drop |= set(C.CO2_EXTRA_NON_FEATURES)
    cols = []
    for c in df.columns:
        if c in drop or not (pd.api.types.is_float_dtype(df[c]) or pd.api.types.is_integer_dtype(df[c])):
            continue
        if target == "co2" and str(c).startswith("fuel_"):
            continue
        cols.append(c)
    return cols


def resolve_history(target: str, horizon: int, target_history: bool | None) -> bool:
    """Should the fuel model see the recent fuel-rate history?

    Default (as in the notebooks): yes for the fuel model, never for the CO2 model.
    A horizon-0 fuel model must not see its own target, so history is rejected there.
    """
    use = (target == "fuel") if target_history is None else bool(target_history)
    if use and target != "fuel":
        raise ValueError("target history is only implemented for the fuel model")
    if use and horizon == 0:
        raise ValueError("horizon 0 with fuel history would leak the target into the inputs")
    return use


def build_training_frame(trips: pd.DataFrame, target: str, horizon: int,
                         target_history: bool | None = None, extended: bool = False):
    """Return (model_df, feature_cols): rows with a complete feature vector and a known target."""
    use_history = resolve_history(target, horizon, target_history)
    feats = add_features(trips, with_fuel_history=use_history, extended=extended)
    feats = add_target(feats, target, horizon)
    cols = feature_columns(feats, target)
    if target == "fuel" and not use_history:
        cols = [c for c in cols if c != C.FUEL_HISTORY_SIGNAL and not c.startswith("fuel_lag")]
    model_df = feats.dropna(subset=cols + ["y", "trip_id"]).copy()
    return model_df, cols
