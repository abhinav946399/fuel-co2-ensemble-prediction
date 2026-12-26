# Model comparison on the public dataset


## CO2  T+5  unseen trips  (3 split(s))

| model | R2 | sd |
|---|---|---|
| ext_stacking | 0.4967 | 0.0298 |
| ext_stacking_pos | 0.4966 | 0.0297 |
| stacking | 0.4914 | 0.0290 |
| voting | 0.4910 | 0.0272 |
| xgb | 0.4858 | 0.0270 |
| lgbm | 0.4857 | 0.0245 |
| et | 0.4821 | 0.0312 |
| ext_voting | 0.4798 | 0.0354 |
| rf | 0.4795 | 0.0364 |
| cat | 0.4793 | 0.0221 |

stacking minus best single (xgb): mean +0.0056, wins 3/3

ext_stacking minus best single (xgb): mean +0.0109, wins 3/3

ext_stacking_pos minus best single (xgb): mean +0.0108, wins 3/3

## CO2  T+5  unseen vehicles  (3 split(s))

| model | R2 | sd |
|---|---|---|
| ext_stacking_pos | 0.4428 | 0.0203 |
| ext_stacking | 0.4425 | 0.0164 |
| stacking | 0.4285 | 0.0196 |
| rf | 0.4283 | 0.0161 |
| voting | 0.4257 | 0.0259 |
| et | 0.4240 | 0.0114 |
| ext_voting | 0.4218 | 0.0189 |
| xgb | 0.4198 | 0.0295 |
| lgbm | 0.4045 | 0.0450 |
| cat | 0.3992 | 0.0305 |

stacking minus best single (rf): mean +0.0002, wins 1/3

ext_stacking minus best single (rf): mean +0.0142, wins 3/3

ext_stacking_pos minus best single (rf): mean +0.0145, wins 3/3

## FUEL  T+5  unseen trips  (3 split(s))

| model | R2 | sd |
|---|---|---|
| ext_stacking_pos | 0.4865 | 0.0288 |
| ext_stacking | 0.4864 | 0.0290 |
| stacking | 0.4837 | 0.0270 |
| voting | 0.4815 | 0.0256 |
| rf | 0.4765 | 0.0309 |
| xgb | 0.4738 | 0.0266 |
| cat | 0.4735 | 0.0264 |
| ext_voting | 0.4729 | 0.0308 |
| lgbm | 0.4717 | 0.0239 |
| et | 0.4658 | 0.0325 |

stacking minus best single (rf): mean +0.0072, wins 3/3

ext_stacking minus best single (rf): mean +0.0099, wins 3/3

ext_stacking_pos minus best single (rf): mean +0.0100, wins 3/3

## FUEL  T+5  unseen vehicles  (3 split(s))

| model | R2 | sd |
|---|---|---|
| ext_stacking | 0.4148 | 0.0726 |
| ext_stacking_pos | 0.4131 | 0.0756 |
| ext_voting | 0.3895 | 0.0617 |
| stacking | 0.3895 | 0.0572 |
| voting | 0.3860 | 0.0430 |
| rf | 0.3860 | 0.0432 |
| xgb | 0.3781 | 0.0610 |
| lgbm | 0.3775 | 0.0596 |
| cat | 0.3699 | 0.0341 |
| et | 0.3696 | 0.0533 |

stacking minus best single (rf): mean +0.0035, wins 2/3

ext_stacking minus best single (rf): mean +0.0288, wins 2/3

ext_stacking_pos minus best single (rf): mean +0.0270, wins 2/3
