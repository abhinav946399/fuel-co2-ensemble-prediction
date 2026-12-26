"""Train and evaluate one model.

Example:
    python -m fuelco2.train --data-dir Dataset/Data --target co2 --horizon 5 \
        --split vehicle --model ext_stacking
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np

from . import __version__, config as C, data, features, models, splits
from .evaluate import regression_metrics


def reference_stats(model_df) -> dict:
    """Typical target values in the training data, per vehicle class, so a new trip can be
    compared with its peers ('is this trip high?')."""
    def stats(d):
        km = float(d["dist_inc"].sum())
        return {
            "mean_rate": float(d["y"].mean()), "p90_rate": float(d["y"].quantile(0.9)),
            "per_km": float(d["y"].sum() / km) if km > 0 else None, "n_rows": int(len(d)),
        }
    out = {"all": stats(model_df)}
    for cls, d in model_df.groupby("vehicle_class"):
        out[cls] = stats(d)
    return out


def run(args) -> dict:
    t0 = time.time()
    trips = data.prepare_training_frame(args.data_dir)
    history = {"default": None, "on": True, "off": False}[args.target_history]
    model_df, cols = features.build_training_frame(trips, args.target, args.horizon, history, args.features == "extended")
    use_history = features.resolve_history(args.target, args.horizon, history)
    if args.max_trips:
        keep = model_df["trip_id"].drop_duplicates().head(args.max_trips)
        model_df = model_df[model_df["trip_id"].isin(keep)]
    train, test, train_groups, test_groups = splits.split(model_df, args.split)
    if args.stride > 1:
        train = train.iloc[:: args.stride]
    X_train, y_train = train[cols], train["y"]
    X_test, y_test = test[cols], test["y"]
    print(f"[{args.target} T+{args.horizon} {args.split}] train {X_train.shape} test {X_test.shape}")

    tuned = {}
    if args.params:
        tuned = json.loads(Path(args.params).read_text()).get(f"T+{args.horizon}", {})
    if args.tune and args.model not in ("ext_voting", "ext_stacking"):
        needed = models.BASE_MODELS if args.model in ("voting", "stacking") else [args.model]
        for b in needed:
            tuned[b] = models.tune_base(b, X_train, y_train, train["trip_id"])
            print("  tuned", b, tuned[b])

    stacking_cv = 3
    if args.grouped_stacking:
        stacking_cv = models.grouped_folds(X_train, y_train, train["trip_id"])
    model = models.build(args.model, tuned, quick=args.quick, stacking_cv=stacking_cv)
    # numpy inputs everywhere: XGBoost rejects column names containing '[' or ']'
    if isinstance(model, models.GroupedStacking):
        model.fit(X_train.values, y_train, groups=(train["vehicle_id"] if args.split == "vehicle" else train["trip_id"]).values)
    else:
        model.fit(X_train.values, y_train)
    pred = model.predict(X_test.values)
    metrics = regression_metrics(y_test, pred)
    print("  metrics:", {k: round(v, 5) for k, v in metrics.items()})

    tag = f"{args.model}_{args.split}_h{args.horizon}"
    out_dir = Path(args.out_dir) / args.target.upper().replace("CO2", "Co2").replace("FUEL", "Fuel")
    out_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "background": X_train.sample(min(500, len(X_train)), random_state=C.SEED).values,
        "reference": reference_stats(model_df),
        "model": model, "feature_cols": cols, "target": args.target, "horizon": args.horizon,
        "split": args.split, "model_name": args.model, "metrics": metrics,
        "test_groups": list(test_groups), "tuned_params": tuned, "quick": args.quick,
        "grouped_stacking": args.grouped_stacking, "target_history": use_history, "extended": args.features == "extended", "package_version": __version__,
        "n_train": int(len(X_train)), "n_test": int(len(X_test)),
    }
    if not args.no_save:
        joblib.dump(bundle, out_dir / f"{tag}.joblib")
    result = {k: v for k, v in bundle.items()
              if k not in ("model", "feature_cols", "test_groups", "background")}
    result["seconds"] = round(time.time() - t0, 1)
    if args.results_json:
        Path(args.results_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.results_json).write_text(json.dumps(result, indent=2, default=str))
    return result


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--target", choices=list(C.TARGETS), required=True)
    p.add_argument("--horizon", type=int, default=5, choices=C.SUPPORTED_HORIZONS)
    p.add_argument("--split", choices=["trip", "vehicle"], default="vehicle")
    p.add_argument("--model", choices=models.ALL_MODELS, default="ext_stacking")
    p.add_argument("--out-dir", default="Models")
    p.add_argument("--target-history", choices=["default", "on", "off"], default="default",
                   help="fuel model only: feed recent fuel-rate history (default: on, as in the notebooks)")
    p.add_argument("--features", choices=["base", "extended"], default="extended",
                   help="base = the 102/106 Stage 1 features; extended adds air-flow physics and longer history")
    p.add_argument("--tune", action="store_true", help="random-search the base learners first")
    p.add_argument("--grouped-stacking", action="store_true",
                   help="use trip-grouped folds for the stacking meta-learner (notebooks used plain 3-fold)")
    p.add_argument("--stride", type=int, default=1, help="use every k-th training second (speed-up)")
    p.add_argument("--params", default="", help="JSON of tuned parameters, e.g. results/tuned_params.json (key T+<h>)")
    p.add_argument("--quick", action="store_true", help="small ensembles for smoke tests only")
    p.add_argument("--max-trips", type=int, default=0, help="debug: use only the first N trips")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--results-json", default="")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse())
