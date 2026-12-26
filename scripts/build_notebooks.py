"""Generate Co2_Notebook.ipynb and Fuel_Notebook.ipynb (then execute them with nbconvert).

    python scripts/build_notebooks.py
    jupyter nbconvert --to notebook --execute --inplace Co2_Notebook.ipynb Fuel_Notebook.ipynb
"""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]

INTRO = """# {title}

**Project:** Ensemble Learning Framework for Vehicle Fuel Consumption and CO2 Emission Prediction (Stage I)
**Team:** Shevva Madhusudhan Reddy, Kallu Abhinav Reddy, Modhumpelly Jayavardhan, CVR College of Engineering
**Guide:** Dr. N. Satyanarayana

This notebook follows Chapter 4 of the Stage I report. It runs on the **public IMaTS-McGill on-road dataset**
(OBD + PEMS measurements; Alakus et al., 2024) and uses the shared `fuelco2` package in `src/`, which the
Stage II application will also use, so training and serving can never disagree.

Two tasks are evaluated for **{label}**:

| Task | Horizon | Meaning |
|---|---|---|
| Forecast | T+5 s | the rate five seconds ahead (the report's main task) |
| Estimate | T+0 s | the rate in the current second, from the current sensor signals |

Everything is evaluated on **unseen trips** and on **unseen vehicles**; random row splits are never used.
"""

SETUP = '''import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib

warnings.filterwarnings("ignore")
ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from fuelco2 import config as C, data, features, splits, models, explain
from fuelco2.evaluate import regression_metrics

TARGET = "{target}"
DATA_PATH = Path("Dataset/Data")          # public Processed Data (see scripts/get_public_dataset.sh)
HIST = {hist}                              # fuel forecast sees recent fuel-rate history (as in the report)
plt.rcParams.update({{"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False}})
'''

DATA_MD = """## 1. Data preparation
Timestamps are standardised, duplicates and physically impossible values removed, gaps of up to 3 s interpolated,
and each file is cut into **trips** wherever the clock jumps by more than 60 s (trips shorter than 30 s are dropped)."""

DATA_CODE = '''raw = data.load_dataset(DATA_PATH)
trips = data.prepare_training_frame(DATA_PATH)
print(f"files: {raw['experiment_id'].nunique()}  | vehicles: {trips['vehicle_id'].nunique()}  | trips: {trips['trip_id'].nunique()}  | rows after cleaning: {len(trips):,}")
summary = trips.groupby("vehicle_class").agg(vehicles=("vehicle_id", "nunique"), trips=("trip_id", "nunique"), rows=("timestamp", "size"))
summary'''

EDA_MD = "## 2. A first look\nHow the target is distributed and what one trip looks like."

EDA_CODE = '''col = C.TARGETS[TARGET]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
for cls, g in trips.groupby("vehicle_class"):
    ax[0].hist(g[col].clip(upper=g[col].quantile(0.99)), bins=60, alpha=.55, label=cls, density=True)
ax[0].set_xlabel(col); ax[0].set_ylabel("density"); ax[0].legend(frameon=False); ax[0].set_title("Target distribution by vehicle class")
one = trips[trips["trip_id"] == trips.groupby("trip_id").size().sort_values().index[-1]].head(600)
ax[1].plot(one["Vehicle Speed [km.h-1]"].values, color="#999", lw=1, label="speed (km/h)")
ax2 = ax[1].twinx(); ax2.plot(one[col].values, color="#c0392b", lw=1, label=col); ax2.set_ylabel(col)
ax[1].set_title("One trip: speed and target"); ax[1].set_xlabel("seconds"); plt.tight_layout(); plt.show()'''

FEAT_MD = """## 3. Features and leakage-free targets
Every feature uses the current and past seconds of the **same trip only**. The target is the signal shifted
`horizon` seconds into the future inside the trip, so nothing from the future reaches the inputs
(`tests/test_pipeline.py` checks this by changing future seconds and confirming that no feature moves).

* **Stage I base set:** driving dynamics, behaviour flags (idle, hard braking ...), trip-level running statistics,
  cold start, lags (1-5 s) and 5/10 s rolling statistics.
* **Extended set (new):** air-flow physics (`MAF x Phi / 14.7`, an estimate of fuel burned), longer rolling
  windows (20-60 s), exponential averages, longer lags, and time/distance since the vehicle last stopped."""

FEAT_CODE = '''for h in (0, 5):
    use_hist = HIST and h > 0
    _, base_cols = features.build_training_frame(trips, TARGET, h, target_history=use_hist, extended=False)
    model_df, cols = features.build_training_frame(trips, TARGET, h, target_history=use_hist, extended=True)
    print(f"T+{h}: base features {len(base_cols)}  ->  extended features {len(cols)}  | usable rows {len(model_df):,}")
groups = pd.Series([explain.group_of(c) for c in cols]).value_counts()
print("\\nextended features by cause group:\\n", groups.to_string())
assert TARGET != "co2" or not any(c.startswith("fuel_") or c == "Fuel Rate1 [g.s-1]" for c in cols), "CO2 model must not see fuel signals"'''

SPLIT_MD = """## 4. Trip-wise and vehicle-wise splits
20% of the groups are held out, stratified by vehicle class (seed 42). *Trip-wise* tests new driving episodes;
*vehicle-wise* is stricter: the held-out vehicles are never seen in training."""

SPLIT_CODE = '''model_df, cols = features.build_training_frame(trips, TARGET, 5, target_history=HIST, extended=True)
rows = []
for kind in ("trip", "vehicle"):
    tr, te, trg, teg = splits.split(model_df, kind)
    rows.append({"split": kind, "train groups": len(trg), "test groups": len(teg), "train rows": len(tr), "test rows": len(te)})
    if kind == "vehicle":
        print("held-out vehicles:", sorted(teg))
pd.DataFrame(rows).set_index("split")'''

TUNE_MD = """## 5. Models and tuning
Five base regressors (Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost), their **Voting** and **Stacking**
ensembles, and the **Extension** ensembles (the five plus a Decision Tree and Linear Regression, combined by a Ridge
meta-model).

* XGBoost, LightGBM and CatBoost were tuned with `RandomizedSearchCV` and 3-fold `GroupKFold` on the **training
  vehicles only** (`scripts/tune_models.py`). Random Forest and Extra Trees keep fixed, regularised settings.
* **Stacking is leakage-free:** the meta-model learns from out-of-fold predictions made with *group-aware* folds, so a
  trip or vehicle is never in both the fitting and the predicted part of a fold."""

TUNE_CODE = '''tuned = json.loads(Path("results/tuned_params.json").read_text())
pd.DataFrame({h: {m: str(p) for m, p in d.items()} for h, d in tuned.items()})'''

RES_MD = """## 6. Results
All numbers below are produced by `scripts/compare_models.py` (same rows, same features, same split for every model).
`R2` is the share of variance explained; MAE/RMSE are in g/s."""

RES_CODE = '''res = pd.read_csv("results/public_dataset_comparison.csv")
res = res[(res["target"] == TARGET)]
order = ["rf", "et", "xgb", "lgbm", "cat", "voting", "stacking", "ext_voting", "ext_stacking", "ext_stacking_pos"]
names = {"rf": "Random Forest", "et": "Extra Trees", "xgb": "XGBoost", "lgbm": "LightGBM", "cat": "CatBoost", "voting": "Voting",
         "stacking": "Stacking", "ext_voting": "Extension Voting", "ext_stacking": "Extension Stacking", "ext_stacking_pos": "Extension Stacking (non-negative meta)"}
def table(h):
    t = res[(res["horizon"] == h) & (res["seed"] == C.SEED)].copy()
    t["Model"] = t["model"].map(names); t["order"] = t["model"].map({m: i for i, m in enumerate(order)})
    t = t.sort_values(["order", "split"])[["Model", "split", "MSE", "RMSE", "MAE", "R2"]].round(4)
    return t.set_index(["Model", "split"])
print("Forecast 5 s ahead"); display(table(5))'''

RES0_CODE = 'print("Estimate the current second (T+0)"); display(table(0))'

PLOT_CODE = '''fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=False)
for ax, h in zip(axes, (5, 0)):
    t = res[(res["horizon"] == h) & (res["seed"] == C.SEED)]
    piv = t.pivot_table(index="model", columns="split", values="R2").reindex([m for m in order if m in set(t["model"])])
    piv.index = [names[m] for m in piv.index]
    piv.plot.barh(ax=ax, color={"trip": "#3B82F6", "vehicle": "#10B981"}, width=.75)
    lo = float(piv.min().min()); ax.set_xlim(max(0, lo - .05), float(piv.max().max()) + .02)
    ax.set_title(f"R2, T+{h} s"); ax.invert_yaxis(); ax.set_ylabel(""); ax.legend(title="unseen", frameon=False)
plt.tight_layout(); plt.show()'''

FIND_CODE = '''lines = []
for h in (5, 0):
    for kind in ("trip", "vehicle"):
        t = res[(res["horizon"] == h) & (res["split"] == kind) & (res["seed"] == C.SEED)].set_index("model")["R2"]
        singles = t[["rf", "et", "xgb", "lgbm", "cat"]]
        best_single, best = singles.idxmax(), t.idxmax()
        lines.append(f"T+{h} unseen {kind}s: best single = {names[best_single]} ({singles.max():.4f}); best overall = {names[best]} ({t.max():.4f}); "
                     f"Extension Stacking = {t['ext_stacking']:.4f} ({t['ext_stacking'] - singles.max():+.4f} vs best single)")
print("\\n".join(lines))'''

ROB_MD = """### Robustness: repeated random splits
One split is noisy with only ~74 trips from ~25 vehicles, so the model ranking is also checked over several random
grouped splits (`results/public_dataset_robustness.csv`, produced by `scripts/compare_models.py --seeds ...`)."""

ROB_CODE = '''p = Path("results/public_dataset_robustness.csv")
if p.exists():
    rb = pd.read_csv(p); rb = rb[rb["target"] == TARGET]
    out = rb.groupby(["horizon", "split", "model"])["R2"].agg(["mean", "std", "count"]).round(4)
    display(out.loc[out.index.get_level_values("model").isin(["lgbm", "rf", "voting", "stacking", "ext_stacking", "ext_stacking_pos"])])
else:
    print("run scripts/compare_models.py --seeds 0 1 2 3 4 --out results/public_dataset_robustness.csv")'''

XAI_MD = """## 7. Explainability: SHAP and LIME
The final model is the **Extension Stacking** regressor. Because the meta-model is linear, the SHAP values of the
stack are the weighted sum of the SHAP values of its members (exact, see `fuelco2.explain`). LIME explains single
predictions. Both describe what the model relies on, not physical causation."""

XAI_CODE = '''import shap
bundles = {}
for kind in ("trip", "vehicle"):
    f = Path("Models") / ("Co2" if TARGET == "co2" else "Fuel") / f"ext_grouped_stacking_{kind}_h5.joblib"
    if f.exists():
        bundles[kind] = joblib.load(f)
print("saved final models:", {k: round(v["metrics"]["R2"], 4) for k, v in bundles.items()} or "none found - train with fuelco2.train")
shap_store = {}
for kind, b in bundles.items():
    tr, te, _, _ = splits.split(model_df, kind)
    sample = te.sample(min(1500, len(te)), random_state=0)
    contrib, base = explain.contributions(b["model"], sample[b["feature_cols"]].values)
    shap_store[kind] = (contrib, sample, b)
    plt.figure()
    shap.summary_plot(contrib, sample[b["feature_cols"]].values, feature_names=[explain.describe_feature(c) for c in b["feature_cols"]],
                      show=False, max_display=15, plot_size=(9, 5.5))
    plt.title(f"SHAP summary - unseen {kind}s"); plt.tight_layout(); plt.show()'''

GROUP_CODE = '''rows = {}
for kind, (contrib, sample, b) in shap_store.items():
    ge = pd.DataFrame(contrib, columns=b["feature_cols"]).abs().mean().groupby(explain.group_of).sum()
    rows[kind] = (ge / ge.sum()).round(3)
display(pd.DataFrame(rows).sort_values(list(rows)[0], ascending=False).rename_axis("cause group").style.format("{:.1%}"))'''

LIME_CODE = '''kind = "vehicle" if "vehicle" in shap_store else next(iter(shap_store))
contrib, sample, b = shap_store[kind]
i = int(np.argmax(sample["y"].values))                                 # the highest true value in the sample
row = sample[b["feature_cols"]].values[i]
lime = explain.lime_explain(b["model"], row, b["feature_cols"], b.get("background") if b.get("background") is not None else sample[b["feature_cols"]].values, k=8)
pred = float(np.clip(b["model"].predict(row.reshape(1, -1)), 0, None)[0])
print(f"Highest-emission moment in the sample ({kind}-wise model): measured {sample['y'].values[i]:.2f} g/s, predicted {pred:.2f} g/s; local R2 of LIME surrogate {lime['local_r2']}")
shap_top = explain.top_drivers(contrib[i], row, b["feature_cols"], k=8)
display(pd.DataFrame({"LIME": [f"{x['meaning']}: {x['effect']:+.3f}" for x in lime["items"]],
                      "SHAP": [f"{x['meaning']}: {x['effect']:+.3f}" for x in shap_top][:len(lime["items"])]}))
print("agreement:", explain.agreement(shap_top, lime))'''

CONC_MD = """## 8. Conclusions
* The pipeline is leakage-checked (unit tests), evaluated on unseen trips **and** unseen vehicles, and reproducible
  from the public dataset with the commands in the README.
* **Estimating the current second is accurate; forecasting 5 s ahead is much harder.** Short-horizon driver actions
  cannot be predicted from the past alone, so every model, single or ensemble, reaches a similar ceiling.
* The ensembles are compared with the best single model above; the size and sign of the difference are reported
  exactly as measured, including over repeated random splits.
* SHAP and LIME show which operating-state signals drive the predictions. They describe the model, not physical causation.
* **Stage II** will serve this model through a FastAPI backend, a dashboard and a chatbot grounded in these results."""


def build(target: str, label: str, title: str, hist: bool):
    nb = nbf.v4.new_notebook()
    c = []
    md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
    c += [md(INTRO.format(title=title, label=label)), code(SETUP.format(target=target, hist=hist))]
    c += [md(DATA_MD), code(DATA_CODE), md(EDA_MD), code(EDA_CODE), md(FEAT_MD), code(FEAT_CODE)]
    c += [md(SPLIT_MD), code(SPLIT_CODE), md(TUNE_MD), code(TUNE_CODE), md(RES_MD), code(RES_CODE), code(RES0_CODE),
          code(PLOT_CODE), code(FIND_CODE), md(ROB_MD), code(ROB_CODE), md(XAI_MD), code(XAI_CODE), code(GROUP_CODE),
          code(LIME_CODE), md(CONC_MD)]
    nb["cells"] = c
    nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
    return nb


if __name__ == "__main__":
    nbf.write(build("co2", "CO2 emission rate (g/s)", "CO2 Emission Prediction - Stage I", False), ROOT / "Co2_Notebook.ipynb")
    nbf.write(build("fuel", "fuel-consumption rate (g/s)", "Fuel Consumption Prediction - Stage I", True), ROOT / "Fuel_Notebook.ipynb")
    print("wrote notebooks")
