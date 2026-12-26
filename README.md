# Vehicle Fuel & CO₂ Emission Estimation and Forecasting

Ensemble learning (Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost, Voting, Stacking and Extension Stacking)
to **estimate the current fuel and CO₂ emission rate** of a vehicle, and to **forecast it 5 seconds ahead**, from OBD/PEMS
telemetry, with SHAP and LIME explanations.

> B.Tech final-year project, CSE (Data Science), CVR College of Engineering, Hyderabad.
> **Stage I (data, models, ensembles, explainability): complete.** Stage II (API, dashboard, chatbot, deployment): see [docs/ROADMAP.md](docs/ROADMAP.md).

## Data

The public **IMaTS-McGill on-road dataset** ([repo](https://github.com/IMaTS-McGill/Vehicle-CO2-emissions), Alakus et al., 2024):
1 Hz OBD + PEMS measurements, 34 experiments, 27 distinct vehicles, three classes (Class I ICEV, Class I HEV, Class II).
After cleaning and trip segmentation: **74 trips, 287,718 usable rows** (`scripts/get_public_dataset.sh` downloads it).

## What was done

1. **Cleaning and trips.** Timestamps standardised; impossible values masked; gaps ≤ 3 s interpolated; a new trip starts after a gap of more than 60 s; trips shorter than 30 s dropped.
2. **Leakage-free targets and features.** The target is the signal `h` seconds ahead inside the same trip. Every feature uses only the current and past seconds (unit-tested). The CO₂ model never sees any fuel signal.
3. **Features.** The Stage I set (102 for CO₂, 106 for fuel) plus an **extended set** (146 / 150): air-flow physics (`MAF × Phi / 14.7`), longer rolling windows, exponential averages, longer lags and time/distance since the last stop.
4. **Honest evaluation.** 20 % of the *trips* or of the *vehicles* held out (stratified by vehicle class); never random rows.
5. **Models.** Five base regressors (XGBoost, LightGBM, CatBoost tuned with `RandomizedSearchCV` + `GroupKFold` on the training vehicles only; Random Forest and Extra Trees with fixed regularised settings), Voting, Stacking, and the Extension ensembles (the five plus a Decision Tree and Linear Regression, Ridge meta-model). **Stacking uses group-aware out-of-fold predictions**, so no trip or vehicle leaks between the base level and the meta-model.
6. **Explainability.** SHAP (exact for the stack: the weighted sum of its members' SHAP values) and LIME, in the notebooks.

## Results (public dataset, standard split)

R² on held-out data (standard split, seed 42; higher is better).

| Task | Unseen | Best single | Voting | Stacking | Ext. Stacking | Best model |
|---|---|---|---|---|---|---|
| Fuel, forecast 5 s ahead | trips | LightGBM 0.350 | 0.357 | 0.344 | 0.346 | **Voting 0.357** |
| Fuel, forecast 5 s ahead | vehicles | Random Forest 0.384 | 0.388 | 0.397 | 0.412 | **Ext. Stacking 0.412** |
| Fuel, current second | trips | Random Forest 0.955 | 0.938 | 0.948 | 0.946 | **Random Forest 0.955** |
| Fuel, current second | vehicles | XGBoost 0.902 | 0.897 | 0.902 | 0.904 | **Ext. Stacking (non-neg.) 0.908** |
| CO₂, forecast 5 s ahead | trips | LightGBM 0.438 | 0.438 | 0.431 | 0.432 | **Voting 0.438** |
| CO₂, forecast 5 s ahead | vehicles | Random Forest 0.375 | 0.382 | 0.324 | 0.350 | **Voting 0.382** |
| CO₂, current second | trips | LightGBM 0.913 | 0.913 | 0.911 | 0.911 | **Voting 0.913** |
| CO₂, current second | vehicles | Random Forest 0.904 | 0.904 | 0.904 | 0.920 | **Ext. Stacking (non-neg.) 0.924** |

Full tables for every model: [`results/TABLES.md`](results/TABLES.md). Raw numbers: `results/public_dataset_comparison.csv`.

### Findings

1. **Estimating the current second works well; forecasting 5 s ahead is hard.** R² is about 0.90–0.96 for T+0 but only about 0.35–0.44 for T+5, for every model. The next few seconds depend on what the driver does next, which the past signals cannot tell.
2. **Ensembles help only a little, and not always.** Across the 8 settings the best model was a Stacking variant in 3, Voting in 4 and a single model in 1. Extension Stacking vs the best single model: mean +0.000 R² (range -0.025 to +0.028); Voting: mean -0.001.
3. **Where stacking helps most is on unseen vehicles:** Fuel, forecast 5 s ahead +0.028; Fuel, current second +0.002; CO₂, forecast 5 s ahead -0.025; CO₂, current second +0.017 (Extension Stacking minus best single). A plausible reason is that the Linear Regression member extrapolates the physical link between air flow and emissions to vehicles with different operating ranges, which trees cannot.
4. **Repeated random splits (5 s forecast, mean ± sd):**
   - CO₂ unseen trips: Ext. Stacking 0.497 ± 0.030 vs XGBoost 0.486 ± 0.027 and Voting 0.491 ± 0.027 (3 random splits; Ext. Stacking beat the best single in 2/3)
   - CO₂ unseen vehicles: Ext. Stacking 0.443 ± 0.016 vs Random Forest 0.428 ± 0.016 and Voting 0.426 ± 0.026 (3 random splits; Ext. Stacking beat the best single in 3/3)
   - Fuel unseen trips: Ext. Stacking 0.486 ± 0.029 vs Random Forest 0.477 ± 0.031 and Voting 0.481 ± 0.026 (3 random splits; Ext. Stacking beat the best single in 3/3)
   - Fuel unseen vehicles: Ext. Stacking 0.415 ± 0.073 vs Random Forest 0.386 ± 0.043 and Voting 0.386 ± 0.043 (3 random splits; Ext. Stacking beat the best single in 2/3)
5. **What the paper can honestly claim:** Extension Stacking is a competitive, sometimes best, model; its advantage is small and setting-dependent. The strongest, most defensible results are the leakage-free evaluation, the extended features and the accurate current-second estimate.

### Do the new features help?
LightGBM, same settings, base vs extended features ([`results/feature_ablation.csv`](results/feature_ablation.csv)): forecasting R² improves
by about 0.01–0.04; estimating the current second is unchanged within noise.

## Quick start

```bash
git clone https://github.com/MadhuShevva/fuel-co2-ensemble-prediction.git
cd fuel-co2-ensemble-prediction
python -m venv .venv && source .venv/bin/activate
pip install -e ".[explain,dev,notebooks]"

bash scripts/get_public_dataset.sh      # downloads the public data into Dataset/Data/
pytest -q                               # unit tests (leakage, trips, splits, stacking, SHAP additivity)
bash scripts/run_stage1.sh              # re-creates every result and re-runs the notebooks (STRIDE=1 for full resolution)
```

`STRIDE` uses every k-th second of the *training* rows (neighbouring seconds are near-duplicates). The reported numbers use `STRIDE=6`
(`12` for the repeated-split check); running with `STRIDE=1` is slower and may change the third decimal.

Train a single model: `python -m fuelco2.train --data-dir Dataset/Data --target co2 --horizon 5 --split vehicle --model ext_grouped_stacking --params results/tuned_params.json`

## Repository structure

```
Co2_Notebook.ipynb, Fuel_Notebook.ipynb   Stage I notebooks (executed, with SHAP and LIME)
src/fuelco2/       shared pipeline: data, features, splits, models, evaluate, explain, train, predict
tests/             leakage, trip boundaries, split integrity, stacking and SHAP checks
scripts/           get_public_dataset.sh, tune_models.py, compare_models.py, ablate_features.py, run_stage1.sh, ...
results/           comparison tables, tuned parameters, feature ablation, robustness check
docs/              roadmap
Dataset/ Models/   data and saved models (git-ignored)
archive/           first Stage I run on a synthetic folder, kept for the record (see its README)
```

## Limitations

* The public data is small (74 trips, 27 vehicles), so held-out scores move by a few hundredths between random splits (see the robustness check).
* Forecasting 5 s ahead is intrinsically limited: the driver's next actions are not in the past signals.
* SHAP and LIME describe what the model relies on, not physical causation.
* Results come from `STRIDE=6` training subsamples on a 2-core machine; see Quick start to reproduce at full resolution.

## Team

Shevva Madhusudhan Reddy · Kallu Abhinav Reddy · Modhumpelly Jayavardhan  
Guide: Dr. N. Satyanarayana, Professor, CVR College of Engineering, Hyderabad.

## Citation and licence

Data: Alakus, C., Miranda-Moreno, L., Labbe, A., Perez Villasenor, A. & Sun, L. (2024), *Modeling Vehicle CO2 Emissions: Assessing Alternative Methods,
Lag Effects, and Internal-External Factors*. Code: [MIT](LICENSE).
