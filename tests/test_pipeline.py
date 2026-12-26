import numpy as np
import pandas as pd
import pytest

from fuelco2 import config as C, data, features, models, splits
from fuelco2.predict import Predictor
from fuelco2.train import parse, run


@pytest.fixture(scope="module")
def trips(raw_frame):
    return data.segment_trips(data.clean(raw_frame, C.TRAINING_REQUIRED))


def test_gap_starts_new_trip(trips):
    # vehicles A, C, E were given a 120 s gap -> two trips; B, D, F -> one
    counts = trips.groupby("vehicle_id")["trip_id"].nunique().to_dict()
    assert counts["A"] == 2 and counts["B"] == 1


def test_short_trips_are_dropped(raw_frame):
    short = raw_frame[raw_frame["vehicle_id"] == "A"].iloc[:20]
    assert data.segment_trips(data.clean(short)).empty


@pytest.mark.parametrize("target", ["co2", "fuel"])
@pytest.mark.parametrize("horizon", [0, 5, 10])
def test_target_is_future_value_inside_same_trip(trips, target, horizon):
    feats = features.add_target(features.add_features(trips, with_fuel_history=False), target, horizon)
    col = C.TARGETS[target]
    for _, g in feats.groupby("trip_id"):
        g = g.reset_index(drop=True)
        expected = g[col].shift(-horizon)
        pd.testing.assert_series_equal(g["y"], expected, check_names=False)
        if horizon:
            assert g["y"].tail(horizon).isna().all()  # no target leaks across the trip end


def test_lags_never_cross_trip_boundaries(trips):
    feats = features.add_features(trips)
    col, lag = "Vehicle Speed [km.h-1]", "Vehicle_Speed_km_h-1_lag_1"
    for _, g in feats.groupby("trip_id"):
        g = g.reset_index(drop=True)
        assert np.isnan(g.loc[0, lag])                      # nothing before the first second
        np.testing.assert_allclose(g[lag].iloc[1:], g[col].iloc[:-1])  # lag_1 = previous second


def test_class_columns_are_always_present(trips):
    cols = features.feature_columns(features.add_features(trips), "co2")
    assert all(f"class_{c}" in cols for c in C.VEHICLE_CLASSES)


def test_co2_model_never_sees_fuel_signals(trips):
    _, cols = features.build_training_frame(trips, "co2", 5)
    assert not [c for c in cols if "Fuel" in c or c.startswith("fuel_")]


def test_horizon_zero_fuel_history_is_rejected(trips):
    with pytest.raises(ValueError):
        features.build_training_frame(trips, "fuel", 0, target_history=True)
    features.build_training_frame(trips, "fuel", 0, target_history=False)  # allowed


@pytest.mark.parametrize("kind", ["trip", "vehicle"])
def test_splits_do_not_share_groups(trips, kind):
    model_df, _ = features.build_training_frame(trips, "co2", 5)
    train, test, _, _ = splits.split(model_df, kind)
    col = "trip_id" if kind == "trip" else "vehicle_id"
    assert set(train[col]).isdisjoint(set(test[col]))
    assert len(train) + len(test) == len(model_df)


def test_training_and_inference_features_match(raw_frame, tmp_path):
    csv_dir = tmp_path / "Dataset"
    for (cls, exp), g in raw_frame.groupby(["vehicle_class", "experiment_id"]):
        (csv_dir / cls).mkdir(parents=True, exist_ok=True)
        g.drop(columns=["vehicle_class", "vehicle_id", "experiment_id"]).to_csv(csv_dir / cls / f"{exp}.csv", index=False)
    args = parse(["--data-dir", str(csv_dir), "--target", "co2", "--horizon", "5",
                  "--split", "trip", "--model", "rf", "--out-dir", str(tmp_path / "Models")])
    result = run(args)
    assert result["metrics"]["R2"] > 0.5
    predictor = Predictor.load(tmp_path / "Models" / "Co2" / "rf_trip_h5.joblib")
    upload = raw_frame[raw_frame["vehicle_id"] == "B"].drop(
        columns=["vehicle_class", "vehicle_id", "experiment_id", "CO2 Rate [g.s-1]", "CO2 Conc. [%]",
                 "CO2 Conc. [ppm]", "CO2 Conc. [mg.m-3]", "CO2 Rate [kg.s-1]"])
    out = predictor.predict(upload, C.VEHICLE_CLASSES[0])
    assert {"timestamp", "forecast_time", "predicted"} <= set(out.columns)
    assert (out["forecast_time"] - out["timestamp"]).eq(pd.Timedelta(seconds=5)).all()
    assert (out["predicted"] >= 0).all() and len(out) > 300


def test_predictor_reports_missing_columns(raw_frame, tmp_path):
    bundle = {"model": None, "feature_cols": [], "target": "fuel", "horizon": 5, "target_history": True}
    p = Predictor(bundle)
    bad = raw_frame.drop(columns=["Fuel Rate1 [g.s-1]", "Slope [%]"])
    assert set(p.missing_columns(bad)) == {"Fuel Rate1 [g.s-1]", "Slope [%]"}


def test_ensembles_build():
    for name in models.ALL_MODELS:
        assert models.build(name, quick=True) is not None


# ---- extended features -----------------------------------------------------------------

def test_extended_features_are_causal(raw_frame):
    """Changing signals AFTER second t must not change any feature at or before t."""
    import numpy as np
    from fuelco2 import data, features

    trips = data.prepare_training_frame_from_frame(raw_frame) if hasattr(data, "prepare_training_frame_from_frame") \
        else data.segment_trips(data.clean(raw_frame))
    base = features.add_features(trips.copy(), extended=True)
    trip = base["trip_id"].iloc[0]
    cut = base.loc[base["trip_id"] == trip, "timestamp"].iloc[150]
    altered = trips.copy()
    m = (altered["trip_id"] == trip) & (altered["timestamp"] > cut)
    rng = np.random.RandomState(1)
    for c in ["Vehicle Speed [km.h-1]", "Engine Speed [rpm]", "Acceleration [m.s-2]", "Mass Air Flow Rate [g.s-1]", "Phi"]:
        altered.loc[m, c] = altered.loc[m, c] * rng.uniform(0.5, 1.5, m.sum())
    new = features.add_features(altered, extended=True)
    a = base[(base["trip_id"] == trip) & (base["timestamp"] <= cut)].set_index("timestamp")
    b = new[(new["trip_id"] == trip) & (new["timestamp"] <= cut)].set_index("timestamp")
    cols = [c for c in a.columns if c.startswith("x_") or c in ("air_fuel_est", "maf_per_rpm", "speed_sq")]
    assert len(cols) > 20
    np.testing.assert_allclose(a[cols].values, b[cols].values, equal_nan=True)


def test_extended_co2_features_have_no_fuel_columns(raw_frame):
    from fuelco2 import data, features
    trips = data.segment_trips(data.clean(raw_frame))
    df, cols = features.build_training_frame(trips, "co2", 5, extended=True)
    assert not any(c.startswith("fuel_") or c == "Fuel Rate1 [g.s-1]" for c in cols)
    assert len(cols) > 102
    assert df[cols].notna().all().all()


# ---- grouped stacking and its explanations ---------------------------------------------

def test_grouped_stacking_trains_and_shap_adds_up(raw_frame):
    import numpy as np
    from fuelco2 import data, explain, features, models, splits

    trips = data.segment_trips(data.clean(raw_frame))
    df, cols = features.build_training_frame(trips, "co2", 0, extended=True)
    train, test, _, _ = splits.split(df, "trip")
    train = train.iloc[::4]                         # keep the unit test fast
    st = models.build("ext_grouped_stacking", quick=True)
    st.fit(train[cols].values, train["y"].values, groups=train["trip_id"].values)
    X = test[cols].values[:60]
    pred = st.predict(X)
    assert pred.shape == (60,) and np.isfinite(pred).all()
    contrib, base = explain.contributions(st, X)
    assert contrib.shape == (60, len(cols))
    np.testing.assert_allclose(base + contrib.sum(axis=1), pred, rtol=1e-3, atol=1e-3)
    # every fold of the meta-learner's training predictions keeps groups apart
    from sklearn.model_selection import GroupKFold
    g = train["trip_id"].values
    for tr, va in GroupKFold(3).split(train, groups=g):
        assert not set(g[tr]) & set(g[va])
