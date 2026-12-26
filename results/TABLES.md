# Results on the public dataset (standard split, seed 42)

R2 in bold = best model for that split.


## Fuel rate: forecast 5 s ahead

| Model | Split | MSE | RMSE | MAE | R2 |
|---|---|---|---|---|---|
| Random Forest | Trip | 0.11305 | 0.33623 | 0.23538 | 0.3473 |
| Random Forest | Vehicle | 0.15500 | 0.39370 | 0.30076 | 0.3842 |
| Extra Trees | Trip | 0.11654 | 0.34137 | 0.23815 | 0.3272 |
| Extra Trees | Vehicle | 0.16302 | 0.40376 | 0.30935 | 0.3524 |
| XGBoost | Trip | 0.11322 | 0.33649 | 0.22857 | 0.3463 |
| XGBoost | Vehicle | 0.15976 | 0.39969 | 0.30540 | 0.3654 |
| LightGBM | Trip | 0.11265 | 0.33564 | 0.22948 | 0.3496 |
| LightGBM | Vehicle | 0.15823 | 0.39778 | 0.29908 | 0.3714 |
| CatBoost | Trip | 0.11367 | 0.33716 | 0.23145 | 0.3437 |
| CatBoost | Vehicle | 0.15526 | 0.39403 | 0.29997 | 0.3832 |
| Voting Regressor | Trip | 0.11132 | 0.33365 | 0.23066 | **0.3573** |
| Voting Regressor | Vehicle | 0.15412 | 0.39258 | 0.30076 | 0.3878 |
| Stacking Regressor | Trip | 0.11361 | 0.33705 | 0.23261 | 0.3441 |
| Stacking Regressor | Vehicle | 0.15173 | 0.38952 | 0.28804 | 0.3973 |
| Extension Voting | Trip | 0.11408 | 0.33775 | 0.23504 | 0.3414 |
| Extension Voting | Vehicle | 0.15566 | 0.39454 | 0.30215 | 0.3816 |
| Extension Stacking | Trip | 0.11329 | 0.33659 | 0.23094 | 0.3459 |
| Extension Stacking | Vehicle | 0.14799 | 0.38470 | 0.28539 | **0.4121** |
| Extension Stacking (non-negative meta) | Trip | 0.11326 | 0.33654 | 0.23089 | 0.3461 |
| Extension Stacking (non-negative meta) | Vehicle | 0.15209 | 0.38998 | 0.28952 | 0.3958 |

## Fuel rate: estimate the current second

| Model | Split | MSE | RMSE | MAE | R2 |
|---|---|---|---|---|---|
| Random Forest | Trip | 0.00777 | 0.08812 | 0.03414 | **0.9551** |
| Random Forest | Vehicle | 0.03027 | 0.17399 | 0.09946 | 0.8798 |
| Extra Trees | Trip | 0.01055 | 0.10271 | 0.04781 | 0.9391 |
| Extra Trees | Vehicle | 0.02691 | 0.16404 | 0.08553 | 0.8931 |
| XGBoost | Trip | 0.01270 | 0.11270 | 0.05386 | 0.9266 |
| XGBoost | Vehicle | 0.02468 | 0.15711 | 0.07769 | 0.9020 |
| LightGBM | Trip | 0.01237 | 0.11121 | 0.05272 | 0.9286 |
| LightGBM | Vehicle | 0.02585 | 0.16078 | 0.08044 | 0.8973 |
| CatBoost | Trip | 0.01302 | 0.11410 | 0.05761 | 0.9248 |
| CatBoost | Vehicle | 0.02746 | 0.16571 | 0.09794 | 0.8910 |
| Voting Regressor | Trip | 0.01072 | 0.10354 | 0.04755 | 0.9381 |
| Voting Regressor | Vehicle | 0.02606 | 0.16143 | 0.08588 | 0.8965 |
| Stacking Regressor | Trip | 0.00895 | 0.09462 | 0.04031 | 0.9483 |
| Stacking Regressor | Vehicle | 0.02468 | 0.15711 | 0.07692 | 0.9020 |
| Extension Voting | Trip | 0.01064 | 0.10315 | 0.04771 | 0.9385 |
| Extension Voting | Vehicle | 0.02624 | 0.16198 | 0.08790 | 0.8958 |
| Extension Stacking | Trip | 0.00928 | 0.09631 | 0.04193 | 0.9464 |
| Extension Stacking | Vehicle | 0.02416 | 0.15543 | 0.07804 | 0.9041 |
| Extension Stacking (non-negative meta) | Trip | 0.00947 | 0.09733 | 0.04279 | 0.9453 |
| Extension Stacking (non-negative meta) | Vehicle | 0.02323 | 0.15241 | 0.08165 | **0.9077** |

## CO2 rate: forecast 5 s ahead

| Model | Split | MSE | RMSE | MAE | R2 |
|---|---|---|---|---|---|
| Random Forest | Trip | 0.90773 | 0.95275 | 0.65920 | 0.4163 |
| Random Forest | Vehicle | 1.07591 | 1.03726 | 0.78685 | 0.3751 |
| Extra Trees | Trip | 0.91249 | 0.95524 | 0.64807 | 0.4132 |
| Extra Trees | Vehicle | 1.12977 | 1.06291 | 0.79492 | 0.3438 |
| XGBoost | Trip | 0.87982 | 0.93799 | 0.63618 | 0.4342 |
| XGBoost | Vehicle | 1.09160 | 1.04480 | 0.77139 | 0.3660 |
| LightGBM | Trip | 0.87471 | 0.93526 | 0.62367 | 0.4375 |
| LightGBM | Vehicle | 1.07624 | 1.03742 | 0.76148 | 0.3749 |
| CatBoost | Trip | 0.88831 | 0.94250 | 0.63848 | 0.4288 |
| CatBoost | Vehicle | 1.07947 | 1.03897 | 0.77493 | 0.3730 |
| Voting Regressor | Trip | 0.87365 | 0.93469 | 0.63713 | **0.4382** |
| Voting Regressor | Vehicle | 1.06482 | 1.03190 | 0.77292 | **0.3815** |
| Stacking Regressor | Trip | 0.88470 | 0.94058 | 0.62832 | 0.4311 |
| Stacking Regressor | Vehicle | 1.16472 | 1.07922 | 0.80479 | 0.3235 |
| Extension Voting | Trip | 0.90346 | 0.95051 | 0.65491 | 0.4190 |
| Extension Voting | Vehicle | 1.11794 | 1.05733 | 0.79171 | 0.3507 |
| Extension Stacking | Trip | 0.88340 | 0.93989 | 0.62597 | 0.4319 |
| Extension Stacking | Vehicle | 1.11970 | 1.05816 | 0.78847 | 0.3497 |
| Extension Stacking (non-negative meta) | Trip | 0.88351 | 0.93995 | 0.62623 | 0.4319 |
| Extension Stacking (non-negative meta) | Vehicle | 1.11781 | 1.05726 | 0.79015 | 0.3508 |

## CO2 rate: estimate the current second

| Model | Split | MSE | RMSE | MAE | R2 |
|---|---|---|---|---|---|
| Random Forest | Trip | 0.13925 | 0.37316 | 0.12918 | 0.9104 |
| Random Forest | Vehicle | 0.16599 | 0.40741 | 0.17702 | 0.9040 |
| Extra Trees | Trip | 0.14201 | 0.37684 | 0.13295 | 0.9086 |
| Extra Trees | Vehicle | 0.16970 | 0.41195 | 0.17818 | 0.9018 |
| XGBoost | Trip | 0.13812 | 0.37164 | 0.13701 | 0.9111 |
| XGBoost | Vehicle | 0.18931 | 0.43510 | 0.20462 | 0.8905 |
| LightGBM | Trip | 0.13477 | 0.36711 | 0.13791 | 0.9133 |
| LightGBM | Vehicle | 0.18767 | 0.43321 | 0.20651 | 0.8914 |
| CatBoost | Trip | 0.14851 | 0.38537 | 0.15225 | 0.9044 |
| CatBoost | Vehicle | 0.17585 | 0.41935 | 0.22706 | 0.8982 |
| Voting Regressor | Trip | 0.13453 | 0.36678 | 0.12900 | **0.9134** |
| Voting Regressor | Vehicle | 0.16662 | 0.40819 | 0.18591 | 0.9036 |
| Stacking Regressor | Trip | 0.13821 | 0.37177 | 0.13046 | 0.9111 |
| Stacking Regressor | Vehicle | 0.16648 | 0.40802 | 0.19662 | 0.9037 |
| Extension Voting | Trip | 0.14129 | 0.37588 | 0.13566 | 0.9091 |
| Extension Voting | Vehicle | 0.15956 | 0.39945 | 0.18226 | 0.9077 |
| Extension Stacking | Trip | 0.13837 | 0.37198 | 0.13013 | 0.9110 |
| Extension Stacking | Vehicle | 0.13743 | 0.37071 | 0.16696 | 0.9205 |
| Extension Stacking (non-negative meta) | Trip | 0.13745 | 0.37075 | 0.12859 | 0.9116 |
| Extension Stacking (non-negative meta) | Vehicle | 0.13160 | 0.36277 | 0.16403 | **0.9239** |
