"""Rebuilds the legacy_notebook_*.csv files from the values printed by the Stage 1 notebooks.
RMSE is computed here as sqrt(MSE) so the tables are internally consistent."""
import csv, math, pathlib

HERE = pathlib.Path(__file__).parent
CO2 = [  # model, split, MSE, MAE, R2
("RandomForest","Trip",0.07353,0.21577,0.97563),("RandomForest","Vehicle",0.07132,0.21272,0.97342),
("Extra Trees","Trip",0.07225,0.21405,0.97605),("Extra Trees","Vehicle",0.07210,0.21364,0.97313),
("XGBoost","Trip",0.07159,0.21318,0.97627),("XGBoost","Vehicle",0.07028,0.21120,0.97381),
("LightGBM","Trip",0.07147,0.21316,0.97631),("LightGBM","Vehicle",0.06916,0.20946,0.97422),
("CatBoost","Trip",0.07253,0.21461,0.97596),("CatBoost","Vehicle",0.07137,0.21239,0.97340),
("Voting Regressor","Trip",0.07047,0.21155,0.97664),("Voting Regressor","Vehicle",0.06918,0.20946,0.97421),
("Stacking Regressor","Trip",0.07054,0.21166,0.97662),("Stacking Regressor","Vehicle",0.06908,0.20910,0.97425),
("Extension Voting Regressor","Trip",0.07243,0.21477,0.97599),("Extension Voting Regressor","Vehicle",0.07062,0.21157,0.97368),
("Extension Stacking Regressor","Trip",0.06933,0.21010,0.97702),("Extension Stacking Regressor","Vehicle",0.06802,0.20683,0.97465),
]
FUEL = [
("RandomForest","Trip",0.01217,0.08747,0.96531),("RandomForest","Vehicle",0.01188,0.08651,0.96291),
("Extra Trees","Trip",0.01213,0.08728,0.96544),("Extra Trees","Vehicle",0.01180,0.08619,0.96317),
("XGBoost","Trip",0.01213,0.08737,0.96542),("XGBoost","Vehicle",0.01186,0.08655,0.96296),
("LightGBM","Trip",0.01211,0.08733,0.96550),("LightGBM","Vehicle",0.01184,0.08648,0.96303),
("CatBoost","Trip",0.01230,0.08796,0.96494),("CatBoost","Vehicle",0.01207,0.08718,0.96231),
("Voting Regressor","Trip",0.01206,0.08706,0.96564),("Voting Regressor","Vehicle",0.01178,0.08620,0.96321),
("Stacking Regressor","Trip",0.01205,0.08704,0.96566),("Stacking Regressor","Vehicle",0.01179,0.08618,0.96320),
("Extension Voting Regressor","Trip",0.01245,0.08860,0.96453),("Extension Voting Regressor","Vehicle",0.01215,0.08750,0.96206),
("Extension Stacking Regressor","Trip",0.01197,0.08675,0.96590),("Extension Stacking Regressor","Vehicle",0.01174,0.08594,0.96334),
]
for name, rows in (("legacy_notebook_co2.csv", CO2), ("legacy_notebook_fuel.csv", FUEL)):
    with open(HERE / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "split", "MSE", "RMSE", "MAE", "R2"])
        for m, s, mse, mae, r2 in rows:
            w.writerow([m, s, mse, round(math.sqrt(mse), 5), mae, r2])
print("wrote legacy_notebook_co2.csv, legacy_notebook_fuel.csv")
