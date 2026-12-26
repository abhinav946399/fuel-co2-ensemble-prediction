"""Constants shared by training and inference. Values mirror the Stage 1 notebooks."""

SEED = 42

# Targets: model name -> column in the raw telemetry that is forecast `horizon` seconds ahead.
TARGETS = {
    "co2": "CO2 Rate [g.s-1]",
    "fuel": "Fuel Rate1 [g.s-1]",
}
# 0 = estimate the current second from current signals ('nowcast'); >0 = forecast.
SUPPORTED_HORIZONS = (0, 5, 10, 15)

# --- cleaning -------------------------------------------------------------------------
NEGATIVE_AS_MISSING = [
    "Vehicle Speed [km.h-1]", "Engine Speed [rpm]", "Fuel Rate [l.h-1]",
    "Mass Air Flow Rate [g.s-1]", "CO2 Conc. [%]", "Fuel Rate1 [g.s-1]", "CO2 Rate [g.s-1]",
]
PHYSICAL_LIMITS = {
    "Vehicle Speed [km.h-1]": (0, 160),
    "Engine Speed [rpm]": (0, 6500),
    "Acceleration [m.s-2]": (-6, 6),
    "Fuel Rate [l.h-1]": (0, 40),
    "Mass Air Flow Rate [g.s-1]": (0, 120),
    "CO2 Conc. [%]": (0, 25),
    "Fuel Rate1 [g.s-1]": (0, 10),
    "CO2 Rate [g.s-1]": (0, 20),
    "Phi": (0.4, 1.6),
}
INTERPOLATION_LIMIT = 3          # max consecutive missing seconds that are interpolated
TRIP_GAP_SECONDS = 60            # a gap longer than this starts a new trip
MIN_TRIP_SECONDS = 30            # shorter trips are dropped

# Rows are kept in training only if these columns are present (as in the notebooks).
TRAINING_REQUIRED = [
    "Vehicle Speed [km.h-1]", "Engine Speed [rpm]", "Fuel Rate [l.h-1]", "CO2 Conc. [%]",
]
# Rows are kept at inference time if these columns are present (no ground-truth needed).
INFERENCE_REQUIRED = ["Vehicle Speed [km.h-1]", "Engine Speed [rpm]"]

# Raw signals the feature pipeline needs. Uploaded files must contain all of them.
INPUT_SIGNALS = [
    "DateTime", "Latitude [deg]", "Longitude [deg]", "Altitude [m]", "GPS Speed [km.h-1]",
    "Vehicle Speed [km.h-1]", "Engine Speed [rpm]", "Acceleration [m.s-2]",
    "Intake Air Temperature [c]", "Mass Air Flow Rate [g.s-1]",
    "Intake Manifold Absolute Pressure [kpa]", "Barometric Pressure [kpa]", "Phi",
    "Ambient Air Temperature [c]", "Temperature [c]", "Slope [%]",
]
# The fuel model also uses the recent fuel-rate history as an input.
FUEL_HISTORY_SIGNAL = "Fuel Rate1 [g.s-1]"

# --- features -------------------------------------------------------------------------
IDLE_SPEED, IDLE_RPM = 3, 1100
HARD_ACCEL, HARD_BRAKE = 1.5, -1.5
HIGH_SPEED = 90
COLD_START_SECONDS = 180
LAG_SOURCE_COLUMNS = [
    "Vehicle Speed [km.h-1]", "Acceleration [m.s-2]", "Engine Speed [rpm]",
    "Mass Air Flow Rate [g.s-1]", "Intake Manifold Absolute Pressure [kpa]",
    "engine_load", "Phi", "Slope [%]",
]
LAGS = (1, 2, 3, 5)
ROLLING_WINDOWS = (5, 10)
FUEL_LAGS = (1, 2, 5)

# Columns that are never model inputs.
NON_FEATURES = [
    "DateTime", "timestamp", "trip_start", "vehicle_class", "experiment_id", "vehicle_id",
    "trip_id", "trip_number", "y", "dist_inc",
    "Fuel Rate [l.h-1]", "Fuel Rate2 [g.s-1]",
    "CO2 Conc. [%]", "CO2 Conc. [ppm]", "CO2 Conc. [mg.m-3]",
    "CO2 Rate [kg.s-1]", "CO2 Rate [g.s-1]",
]
# The CO2 model additionally never sees any fuel signal.
CO2_EXTRA_NON_FEATURES = ["Fuel Rate1 [g.s-1]"]

# Vehicle classes in the public dataset (one-hot encoded as model inputs).
VEHICLE_CLASSES = ["Class I - HEV", "Class I - ICEV", "Class II"]

# --- splitting ------------------------------------------------------------------------
TEST_FRACTION = 0.2

# --- extended features (new in the public-data rebuild) ---------------------------------
EXT_WINDOWS = (20, 30, 60)       # longer rolling windows (seconds)
EXT_STD_WINDOWS = (20, 30)
EXT_LAGS = (8, 10)
AIR_FUEL_RATIO = 14.7            # stoichiometric petrol; fuel ~ MAF * Phi / 14.7
STOP_SPEED = 3                   # km/h below which the vehicle counts as stopped
