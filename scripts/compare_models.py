"""Model comparison on the public dataset: single models vs Voting vs Stacking (and Extension).

    python scripts/compare_models.py --data-dir Dataset/Data                     # standard split (seed 42)
    python scripts/compare_models.py --data-dir Dataset/Data --seeds 0 1 2 3 4   # robustness check

Everything a model sees is identical across models: same rows, same features, same split.
Settings come from results/tuned_params.json (scripts/tune_models.py, training data only) or,
if that file is missing, from the defaults below. Nothing is tuned on the test set.

Models
  rf, et, xgb, lgbm, cat   tuned base learners
  voting                   mean of the 5 base learners
  stacking                 Ridge meta-learner on out-of-fold predictions of the 5 (GROUP-aware folds)
  ext_voting / ext_stacking  the 5 base learners + Decision Tree + Linear Regression (the report's
                           "Extension" ensembles; same recipe, base learners share the tuned settings)
  ext_stacking_pos         ext_stacking with non-negative meta weights (more stable)
  *_plain (optional)       notebook-style stacking with plain row-wise 3-fold (leaks neighbouring seconds)
Results are appended after every run, so an interrupted job resumes where it stopped.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.tree import DecisionTreeRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fuelco2 import config as C, data, features, models, splits  # noqa: E402
from fuelco2.evaluate import regression_metrics  # noqa: E402

DEFAULTS = models.DEFAULT_PARAMS
BASE = list(DEFAULTS)
EXTRA = ["dt", "lr"]
OUT_COLS = ["seed", "target", "horizon", "split", "fuel_history", "features", "model", "MSE", "RMSE", "MAE", "R2"]


def make(name, params):
    if name == "dt":
        return DecisionTreeRegressor(random_state=C.SEED)           # unlimited depth, as in the report
    if name == "lr":
        return LinearRegression()
    return models.make_base(name, **params.get(name, {}))


def fit_predict(name, params, Xtr, ytr, Xte):
    return make(name, params).fit(Xtr, ytr).predict(Xte)


def oof(name, params, X, y, folds):
    out = np.zeros(len(y))
    for tr, va in folds:
        out[va] = fit_predict(name, params, X[tr], y[tr], X[va])
    return out


def run_split(train, test, cols, kind, params, seed, plain):
    Xtr, ytr = train[cols].values, train["y"].values
    Xte, yte = test[cols].values, test["y"].values
    groups = train["vehicle_id" if kind == "vehicle" else "trip_id"].values
    gfolds = list(GroupKFold(n_splits=3).split(Xtr, ytr, groups))
    pfolds = list(KFold(n_splits=3, shuffle=True, random_state=seed).split(Xtr))
    members = BASE + EXTRA
    test_pred, oof_g, oof_p = {}, {}, {}
    for n in members:
        t = time.time()
        test_pred[n] = fit_predict(n, params, Xtr, ytr, Xte)
        oof_g[n] = oof(n, params, Xtr, ytr, gfolds)
        if plain and n in BASE + EXTRA:
            oof_p[n] = oof(n, params, Xtr, ytr, pfolds)
        print(f"      {n:5s} {time.time() - t:5.0f}s", flush=True)
    M = lambda p: regression_metrics(yte, p)  # noqa: E731
    res = {n: M(test_pred[n]) for n in members if n in BASE}
    res["voting"] = M(np.mean([test_pred[n] for n in BASE], axis=0))
    res["ext_voting"] = M(np.mean([test_pred[n] for n in members], axis=0))
    weights = {}
    for label, mem in (("stacking", BASE), ("ext_stacking", members)):
        G = np.column_stack([oof_g[n] for n in mem])
        T = np.column_stack([test_pred[n] for n in mem])
        meta = Ridge(alpha=1.0).fit(G, ytr)
        res[label] = M(meta.predict(T))
        weights[label] = dict(zip(mem, np.round(meta.coef_, 3).tolist()))
        if label == "ext_stacking":
            pos = Ridge(alpha=1.0, positive=True).fit(G, ytr)
            res["ext_stacking_pos"] = M(pos.predict(T))
            weights["ext_stacking_pos"] = dict(zip(mem, np.round(pos.coef_, 3).tolist()))
        if plain:
            P = np.column_stack([oof_p[n] for n in mem])
            res[label + "_plain"] = M(Ridge(alpha=1.0).fit(P, ytr).predict(T))
    return res, weights


def summarize(df, out_md):
    lines = ["# Model comparison on the public dataset\n"]
    for (tg, hz, sp), d in df.groupby(["target", "horizon", "split"], sort=False):
        piv = d.pivot_table(index="seed", columns="model", values="R2")
        mean, sd = piv.mean(), piv.std()
        lines.append(f"\n## {tg.upper()}  T+{hz}  unseen {sp}s  ({len(piv)} split(s))\n")
        lines.append("| model | R2 | sd |\n|---|---|---|")
        for m in mean.sort_values(ascending=False).index:
            lines.append(f"| {m} | {mean[m]:.4f} | {'' if np.isnan(sd[m]) else f'{sd[m]:.4f}'} |")
        singles = [m for m in piv.columns if m in BASE]
        best = mean[singles].idxmax()
        for s in ("stacking", "ext_stacking", "ext_stacking_pos"):
            if s in piv:
                diff = piv[s] - piv[best]
                lines.append(f"\n{s} minus best single ({best}): mean {diff.mean():+.4f}, wins {(diff > 0).sum()}/{len(diff)}")
    Path(out_md).write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-dir", required=True)
    p.add_argument("--targets", nargs="+", default=["co2", "fuel"])
    p.add_argument("--horizons", nargs="+", type=int, default=[0, 5])
    p.add_argument("--splits", nargs="+", default=["trip", "vehicle"])
    p.add_argument("--seeds", nargs="+", type=int, default=[C.SEED])
    p.add_argument("--stride", type=int, default=1, help="use every k-th second of the TRAIN rows (speed-up)")
    p.add_argument("--features", choices=["base", "extended"], default="extended")
    p.add_argument("--plain-stacking", action="store_true", help="also run notebook-style row-wise stacking")
    p.add_argument("--params", default=str(ROOT / "results" / "tuned_params.json"))
    p.add_argument("--out", default=str(ROOT / "results" / "public_dataset_comparison.csv"))
    args = p.parse_args()

    tuned = json.loads(Path(args.params).read_text()) if Path(args.params).exists() else {}
    out = Path(args.out)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame(columns=OUT_COLS)
    trips = data.prepare_training_frame(args.data_dir)
    for target in args.targets:
        for horizon in args.horizons:
            hist = target == "fuel" and horizon > 0      # as in the report: fuel forecast sees recent fuel rate
            model_df, cols = features.build_training_frame(trips, target, horizon, target_history=hist,
                                                           extended=args.features == "extended")
            params = {**DEFAULTS, **tuned.get(f"T+{horizon}", {})}
            for kind in args.splits:
                for seed in args.seeds:
                    key = ((done["seed"] == seed) & (done["target"] == target) & (done["horizon"] == horizon)
                           & (done["split"] == kind) & (done["features"] == args.features))
                    if key.any():
                        continue
                    train, test, _, tg = splits.split(model_df, kind, seed)
                    train = train.iloc[:: args.stride]
                    print(f"[{target} T+{horizon} {kind} seed {seed} {args.features}] train {len(train)} "
                          f"test {len(test)} ({len(tg)} test groups, {len(cols)} features)", flush=True)
                    res, w = run_split(train, test, cols, kind, params, seed, args.plain_stacking)
                    new = pd.DataFrame([{"seed": seed, "target": target, "horizon": horizon, "split": kind,
                                         "fuel_history": hist, "features": args.features, "model": m,
                                         **{k: r[k] for k in ("MSE", "RMSE", "MAE", "R2")}} for m, r in res.items()])
                    done = pd.concat([done, new], ignore_index=True)
                    out.parent.mkdir(parents=True, exist_ok=True)
                    done.to_csv(out, index=False)
                    print("   R2:", {m: round(r["R2"], 4) for m, r in res.items()}, flush=True)
                    print("   meta weights:", w.get("ext_stacking"), flush=True)
    summarize(done, out.with_suffix(".md"))


if __name__ == "__main__":
    main()
