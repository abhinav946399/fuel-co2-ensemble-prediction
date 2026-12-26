"""Tiny synthetic telemetry generator used only by the unit tests (not a research dataset)."""
import numpy as np
import pandas as pd
import pytest

from fuelco2 import config as C


def make_experiment(vehicle: str, vehicle_class: str, seconds: int = 400, gap_at: int | None = None,
                    seed: int = 0) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    t = pd.date_range("2022-01-01 08:00:00", periods=seconds, freq="s")
    speed = np.clip(40 + 30 * np.sin(np.arange(seconds) / 40) + rng.randn(seconds), 0, 120)
    accel = np.gradient(speed) / 3.6
    rpm = 800 + speed * 25 + rng.randn(seconds) * 20
    maf = 2 + speed * 0.15 + np.abs(accel) * 3
    fuel = np.clip(0.1 + 0.02 * maf + 0.01 * np.abs(accel), 0, None)
    df = pd.DataFrame({
        "DateTime": t.strftime("%Y-%m-%d %H:%M:%S"),
        "Latitude [deg]": 45.5, "Longitude [deg]": -73.6, "Altitude [m]": 40.0,
        "GPS Speed [km.h-1]": speed, "Vehicle Speed [km.h-1]": speed,
        "Engine Speed [rpm]": rpm, "Acceleration [m.s-2]": accel,
        "Fuel Rate [l.h-1]": fuel * 4.5, "Intake Air Temperature [c]": 25.0,
        "Mass Air Flow Rate [g.s-1]": maf, "Intake Manifold Absolute Pressure [kpa]": 40 + speed / 3,
        "Barometric Pressure [kpa]": 100.0, "Phi": 1.0, "Ambient Air Temperature [c]": 20.0,
        "CO2 Conc. [%]": 10.0, "Temperature [c]": 30.0, "Slope [%]": 0.0,
        "Fuel Rate1 [g.s-1]": fuel, "Fuel Rate2 [g.s-1]": fuel,
        "CO2 Conc. [ppm]": 1e5, "CO2 Conc. [mg.m-3]": 1.8e5,
        "CO2 Rate [kg.s-1]": fuel * 3.1 / 1000, "CO2 Rate [g.s-1]": fuel * 3.1,
    })
    if gap_at is not None:  # remove 120 s to force a trip break
        df = pd.concat([df.iloc[:gap_at], df.iloc[gap_at + 120:]], ignore_index=True)
    df["vehicle_class"] = vehicle_class
    df["vehicle_id"] = vehicle
    df["experiment_id"] = f"{vehicle}_(Jan_2022)"
    return df


@pytest.fixture(scope="session")
def raw_frame():
    parts = []
    for i, (veh, cls) in enumerate([("A", C.VEHICLE_CLASSES[0]), ("B", C.VEHICLE_CLASSES[0]),
                                    ("C", C.VEHICLE_CLASSES[1]), ("D", C.VEHICLE_CLASSES[1]),
                                    ("E", C.VEHICLE_CLASSES[2]), ("F", C.VEHICLE_CLASSES[2])]):
        parts.append(make_experiment(veh, cls, gap_at=200 if i % 2 == 0 else None, seed=i))
    return pd.concat(parts, ignore_index=True)
