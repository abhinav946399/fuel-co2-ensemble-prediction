"""Hyper-parameter search for the five base learners (RandomizedSearchCV + GroupKFold(3)).

Uses ONLY the training part of the standard vehicle-wise split, grouped by vehicle, so the
test vehicles never influence any setting. The best settings are stored in
results/tuned_params.json and reused for both targets (fuel and CO2) of the same horizon.

    python scripts/tune_models.py --data-dir Dataset/Data --horizons 0 5 --stride 8 --n-iter 6
"""
import argparse, json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fuelco2 import data, features, models, splits  # noqa: E402

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--horizons", nargs="+", type=int, default=[0, 5])
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--n-iter", type=int, default=6)
    ap.add_argument("--models", nargs="+", default=["xgb", "lgbm", "cat"],
                    help="RF/ET are not searched: with all features at every split they are very slow; they keep fixed regularised settings")
    ap.add_argument("--out", default=str(ROOT / "results" / "tuned_params.json"))
    a = ap.parse_args()
    trips = data.prepare_training_frame(a.data_dir)
    out = json.loads(Path(a.out).read_text()) if Path(a.out).exists() else {}
    for h in a.horizons:
        df, cols = features.build_training_frame(trips, "co2", h, target_history=False, extended=True)
        train, _, _, _ = splits.split(df, "vehicle")
        train = train.iloc[:: a.stride]
        print(f"[tune T+{h}] {len(train)} rows, {train['vehicle_id'].nunique()} vehicles", flush=True)
        best = {}
        for name in a.models:
            t = time.time()
            best[name] = models.tune_base(name, train[cols].values, train["y"].values, train["vehicle_id"].values, n_iter=a.n_iter)
            print(f"   {name}: {best[name]}  ({time.time() - t:.0f}s)", flush=True)
        out[f"T+{h}"] = best
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))

if __name__ == "__main__":
    main()
