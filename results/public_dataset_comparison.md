# Model comparison on the public dataset


## CO2  T+0  unseen trips  (1 split(s))

| model | R2 | sd |
|---|---|---|
| voting | 0.9134 |  |
| lgbm | 0.9133 |  |
| ext_stacking_pos | 0.9116 |  |
| xgb | 0.9111 |  |
| stacking | 0.9111 |  |
| ext_stacking | 0.9110 |  |
| rf | 0.9104 |  |
| ext_voting | 0.9091 |  |
| et | 0.9086 |  |
| cat | 0.9044 |  |

stacking minus best single (lgbm): mean -0.0022, wins 0/1

ext_stacking minus best single (lgbm): mean -0.0023, wins 0/1

ext_stacking_pos minus best single (lgbm): mean -0.0017, wins 0/1

## CO2  T+0  unseen vehicles  (1 split(s))

| model | R2 | sd |
|---|---|---|
| ext_stacking_pos | 0.9239 |  |
| ext_stacking | 0.9205 |  |
| ext_voting | 0.9077 |  |
| rf | 0.9040 |  |
| stacking | 0.9037 |  |
| voting | 0.9036 |  |
| et | 0.9018 |  |
| cat | 0.8982 |  |
| lgbm | 0.8914 |  |
| xgb | 0.8905 |  |

stacking minus best single (rf): mean -0.0003, wins 0/1

ext_stacking minus best single (rf): mean +0.0165, wins 1/1

ext_stacking_pos minus best single (rf): mean +0.0199, wins 1/1

## CO2  T+5  unseen trips  (1 split(s))

| model | R2 | sd |
|---|---|---|
| voting | 0.4382 |  |
| lgbm | 0.4375 |  |
| xgb | 0.4342 |  |
| ext_stacking | 0.4319 |  |
| ext_stacking_pos | 0.4319 |  |
| stacking | 0.4311 |  |
| cat | 0.4288 |  |
| ext_voting | 0.4190 |  |
| rf | 0.4163 |  |
| et | 0.4132 |  |

stacking minus best single (lgbm): mean -0.0064, wins 0/1

ext_stacking minus best single (lgbm): mean -0.0056, wins 0/1

ext_stacking_pos minus best single (lgbm): mean -0.0057, wins 0/1

## CO2  T+5  unseen vehicles  (1 split(s))

| model | R2 | sd |
|---|---|---|
| voting | 0.3815 |  |
| rf | 0.3751 |  |
| lgbm | 0.3749 |  |
| cat | 0.3730 |  |
| xgb | 0.3660 |  |
| ext_stacking_pos | 0.3508 |  |
| ext_voting | 0.3507 |  |
| ext_stacking | 0.3497 |  |
| et | 0.3438 |  |
| stacking | 0.3235 |  |

stacking minus best single (rf): mean -0.0516, wins 0/1

ext_stacking minus best single (rf): mean -0.0254, wins 0/1

ext_stacking_pos minus best single (rf): mean -0.0243, wins 0/1

## FUEL  T+0  unseen trips  (1 split(s))

| model | R2 | sd |
|---|---|---|
| rf | 0.9551 |  |
| stacking | 0.9483 |  |
| ext_stacking | 0.9464 |  |
| ext_stacking_pos | 0.9453 |  |
| et | 0.9391 |  |
| ext_voting | 0.9385 |  |
| voting | 0.9381 |  |
| lgbm | 0.9286 |  |
| xgb | 0.9266 |  |
| cat | 0.9248 |  |

stacking minus best single (rf): mean -0.0069, wins 0/1

ext_stacking minus best single (rf): mean -0.0087, wins 0/1

ext_stacking_pos minus best single (rf): mean -0.0099, wins 0/1

## FUEL  T+0  unseen vehicles  (1 split(s))

| model | R2 | sd |
|---|---|---|
| ext_stacking_pos | 0.9077 |  |
| ext_stacking | 0.9041 |  |
| stacking | 0.9020 |  |
| xgb | 0.9020 |  |
| lgbm | 0.8973 |  |
| voting | 0.8965 |  |
| ext_voting | 0.8958 |  |
| et | 0.8931 |  |
| cat | 0.8910 |  |
| rf | 0.8798 |  |

stacking minus best single (xgb): mean +0.0000, wins 1/1

ext_stacking minus best single (xgb): mean +0.0021, wins 1/1

ext_stacking_pos minus best single (xgb): mean +0.0058, wins 1/1

## FUEL  T+5  unseen trips  (1 split(s))

| model | R2 | sd |
|---|---|---|
| voting | 0.3573 |  |
| lgbm | 0.3496 |  |
| rf | 0.3473 |  |
| xgb | 0.3463 |  |
| ext_stacking_pos | 0.3461 |  |
| ext_stacking | 0.3459 |  |
| stacking | 0.3441 |  |
| cat | 0.3437 |  |
| ext_voting | 0.3414 |  |
| et | 0.3272 |  |

stacking minus best single (lgbm): mean -0.0055, wins 0/1

ext_stacking minus best single (lgbm): mean -0.0037, wins 0/1

ext_stacking_pos minus best single (lgbm): mean -0.0035, wins 0/1

## FUEL  T+5  unseen vehicles  (1 split(s))

| model | R2 | sd |
|---|---|---|
| ext_stacking | 0.4121 |  |
| stacking | 0.3973 |  |
| ext_stacking_pos | 0.3958 |  |
| voting | 0.3878 |  |
| rf | 0.3842 |  |
| cat | 0.3832 |  |
| ext_voting | 0.3816 |  |
| lgbm | 0.3714 |  |
| xgb | 0.3654 |  |
| et | 0.3524 |  |

stacking minus best single (rf): mean +0.0130, wins 1/1

ext_stacking minus best single (rf): mean +0.0278, wins 1/1

ext_stacking_pos minus best single (rf): mean +0.0116, wins 1/1
