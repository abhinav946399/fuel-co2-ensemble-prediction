"""Do the extended features help? LightGBM, fixed settings, standard split, public data.

    python scripts/ablate_features.py --data-dir Dataset/Data
"""
import argparse, sys, time
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fuelco2 import data, features, models, splits  # noqa: E402
from fuelco2.evaluate import regression_metrics  # noqa: E402

P = dict(n_estimators=300, max_depth=8, learning_rate=0.03, num_leaves=31, subsample=0.8, subsample_freq=1, colsample_bytree=0.8)

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", default=str(ROOT / "results" / "feature_ablation.csv"))
    a = ap.parse_args()
    trips = data.prepare_training_frame(a.data_dir)
    rows = []
    for target, horizon, hist in (("co2", 0, False), ("co2", 5, False), ("fuel", 0, False), ("fuel", 5, True)):
        for ext in (False, True):
            df, cols = features.build_training_frame(trips, target, horizon, target_history=hist, extended=ext)
            for kind in ("trip", "vehicle"):
                tr, te, _, _ = splits.split(df, kind)
                m = models.make_base("lgbm", **P).fit(tr[cols].values, tr["y"])
                r = regression_metrics(te["y"], m.predict(te[cols].values))
                rows.append([target, f"T+{horizon}", "history" if hist else "no-history", "extended" if ext else "base", kind, len(cols), round(r["MAE"], 4), round(r["R2"], 4)])
                print(rows[-1], flush=True)
    pd.DataFrame(rows, columns=["target", "horizon", "fuel_history", "features", "split", "n_features", "MAE", "R2"]).to_csv(a.out, index=False)

if __name__ == "__main__":
    main()
