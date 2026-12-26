"""Reference LightGBM baseline on the public IMaTS-McGill dataset.

    python scripts/baseline.py --data-dir Dataset/Data

Writes results/public_dataset_baseline.csv. The fuel model is run WITHOUT fuel-rate history
so that the estimate (T+0) and forecast (T+5) tasks are comparable for both targets.
"""
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fuelco2 import data, features, models, splits  # noqa: E402
from fuelco2.evaluate import regression_metrics  # noqa: E402

PARAMS = dict(n_estimators=300, max_depth=8, learning_rate=0.03, num_leaves=31)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", required=True)
    p.add_argument("--out", default=str(ROOT / "results" / "public_dataset_baseline.csv"))
    args = p.parse_args()

    trips = data.prepare_training_frame(args.data_dir)
    rows = []
    for target in ("co2", "fuel"):
        for horizon in (0, 5):
            model_df, cols = features.build_training_frame(trips, target, horizon, target_history=False)
            for kind in ("trip", "vehicle"):
                train, test, _, _ = splits.split(model_df, kind)
                model = models.make_base("lgbm", **PARAMS)
                model.fit(train[cols].values, train["y"])
                m = regression_metrics(test["y"], model.predict(test[cols].values))
                rows.append([target, f"T+{horizon}", kind, len(cols), len(train), len(test),
                             round(m["MAE"], 4), round(m["RMSE"], 4), round(m["R2"], 4)])
                print(rows[-1])
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target", "horizon", "split", "n_features", "n_train", "n_test", "MAE", "RMSE", "R2"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
