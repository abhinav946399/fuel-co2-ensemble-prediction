"""Turn results/public_dataset_comparison.csv into the report's tables (MSE, RMSE, MAE, R2 per model and split).

    python scripts/make_tables.py            # writes results/TABLES.md
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"rf": "Random Forest", "et": "Extra Trees", "xgb": "XGBoost", "lgbm": "LightGBM", "cat": "CatBoost",
         "voting": "Voting Regressor", "stacking": "Stacking Regressor", "ext_voting": "Extension Voting",
         "ext_stacking": "Extension Stacking", "ext_stacking_pos": "Extension Stacking (non-negative meta)"}
ORDER = list(NAMES)


def table(res, target, horizon):
    t = res[(res.target == target) & (res.horizon == horizon)].copy()
    t["m"] = t.model.map(NAMES); t["o"] = t.model.map({m: i for i, m in enumerate(ORDER)})
    t = t.sort_values(["o", "split"])
    rows = ["| Model | Split | MSE | RMSE | MAE | R2 |", "|---|---|---|---|---|---|"]
    best = {s: t[t.split == s].R2.max() for s in ("trip", "vehicle")}
    for _, r in t.iterrows():
        r2 = f"**{r.R2:.4f}**" if r.R2 == best[r.split] else f"{r.R2:.4f}"
        rows.append(f"| {r.m} | {r.split.capitalize()} | {r.MSE:.5f} | {r.RMSE:.5f} | {r.MAE:.5f} | {r2} |")
    return "\n".join(rows)


def main():
    res = pd.read_csv(ROOT / "results" / "public_dataset_comparison.csv")
    out = ["# Results on the public dataset (standard split, seed 42)\n", "R2 in bold = best model for that split.\n"]
    for target, label in (("fuel", "Fuel rate"), ("co2", "CO2 rate")):
        for h, what in ((5, "forecast 5 s ahead"), (0, "estimate the current second")):
            if ((res.target == target) & (res.horizon == h)).any():
                out += [f"\n## {label}: {what}\n", table(res, target, h)]
    (ROOT / "results" / "TABLES.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
