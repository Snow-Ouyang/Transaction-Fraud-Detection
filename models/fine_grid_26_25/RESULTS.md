# Fixed-input parameter retuning

Status: complete; complete configurations 16/16; new fits planned 48.

Fixed CB26 / XGB25 pruned engineered input columns. Score = 50TP-100FN-5FP. Main rank is equal-window mean absolute score/10000; pooled total shown separately. Thresholds optimized only in preceding calibration windows. No official test predictions or Git push.

Full local Cartesian grids: CatBoost trees1000/1200/1400 x L2 20/30/40; XGBoost trees1400/1600/1800 x L2 5/10/15. Each center is a reused baseline. Depth10 and LR0.05/0.03 unchanged; XGBoost child weight1 unchanged. No feature changes. Full grid is frozen in protocol.json.

| Family | Run | depth | Trees | LR | L2 | Child | D1 score | D2 score | D3 score | Mean/10000 | Mean gain | Total score | Total gain | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| catboost | CBG02 | 10 | 1000 | 0.05 | 30 | - | 46640 | 46320 | 27080 | 3029.75 | +7.79 | 120040 | +405 | 2/3 |
| catboost | CBG01 | 10 | 1000 | 0.05 | 20 | - | 46880 | 46615 | 26795 | 3029.72 | +7.76 | 120290 | +655 | 2/3 |
| catboost | CBA__drop__hour_activity_acceleration | 10 | 1200 | 0.05 | 30 | - | 46475 | 46000 | 27160 | 3021.96 | +0.00 | 119635 | +0 | 0/3 |
| catboost | CBG06 | 10 | 1200 | 0.05 | 40 | - | 46540 | 45850 | 27230 | 3021.75 | -0.20 | 119620 | -15 | 2/3 |
| catboost | CBG03 | 10 | 1000 | 0.05 | 40 | - | 46310 | 46055 | 27000 | 3014.49 | -7.47 | 119365 | -270 | 1/3 |
| catboost | CBG09 | 10 | 1400 | 0.05 | 40 | - | 45685 | 46260 | 27095 | 3014.43 | -7.52 | 119040 | -595 | 1/3 |
| catboost | CBG04 | 10 | 1200 | 0.05 | 20 | - | 46890 | 45190 | 27195 | 3007.96 | -14.00 | 119275 | -360 | 2/3 |
| catboost | CBG08 | 10 | 1400 | 0.05 | 30 | - | 45000 | 46190 | 27160 | 3004.92 | -17.04 | 118350 | -1285 | 1/3 |
| catboost | CBG07 | 10 | 1400 | 0.05 | 20 | - | 44275 | 46020 | 27085 | 2986.48 | -35.47 | 117380 | -2255 | 1/3 |
| xgboost | XGA__drop__supported_category_amount_deviation | 10 | 1600 | 0.03 | 10 | 1 | 45785 | 47810 | 27830 | 3087.01 | +0.00 | 121425 | +0 | 0/3 |
| xgboost | XGG08 | 10 | 1800 | 0.03 | 10 | 1 | 45640 | 47715 | 27895 | 3084.92 | -2.09 | 121250 | -175 | 1/3 |
| xgboost | XGG02 | 10 | 1400 | 0.03 | 10 | 1 | 45670 | 47835 | 27790 | 3084.34 | -2.67 | 121295 | -130 | 1/3 |
| xgboost | XGG06 | 10 | 1600 | 0.03 | 15 | 1 | 45390 | 47790 | 27835 | 3080.76 | -6.25 | 121015 | -410 | 1/3 |
| xgboost | XGG03 | 10 | 1400 | 0.03 | 15 | 1 | 45465 | 47550 | 27820 | 3074.86 | -12.14 | 120835 | -590 | 0/3 |
| xgboost | XGG09 | 10 | 1800 | 0.03 | 15 | 1 | 45535 | 47560 | 27700 | 3071.34 | -15.67 | 120795 | -630 | 0/3 |
| xgboost | XGG01 | 10 | 1400 | 0.03 | 5 | 1 | 45465 | 47410 | 27760 | 3068.70 | -18.31 | 120635 | -790 | 0/3 |
| xgboost | XGG07 | 10 | 1800 | 0.03 | 5 | 1 | 45405 | 47275 | 27720 | 3062.58 | -24.43 | 120400 | -1025 | 0/3 |
| xgboost | XGG04 | 10 | 1600 | 0.03 | 5 | 1 | 45205 | 47370 | 27665 | 3059.90 | -27.11 | 120240 | -1185 | 0/3 |

## Locked leaders and June reused diagnosis

| Family | View | Run | June score | FP | FN |
|---|---|---|---:|---:|---:|
| catboost | baseline | CBA__drop__hour_activity_acceleration | 20950 | 190 | 12 |
| catboost | equal-window leader | CBG02 | 20655 | 219 | 13 |
| catboost | pooled leader | CBG01 | 20690 | 152 | 15 |
| xgboost | baseline | XGA__drop__supported_category_amount_deviation | 20580 | 144 | 16 |
| xgboost | equal-window leader | XGA__drop__supported_category_amount_deviation | 20580 | 144 | 16 |
| xgboost | pooled leader | XGA__drop__supported_category_amount_deviation | 20580 | 144 | 16 |

QA: 1288/1288; 11,731,198 saved prediction rows checked.

Development windows and June have been repeatedly observed. Candidate ranking is research selection, not independent validation. Inputs are fixed; no old drops are restored and no third-tier variables are tested in this round.
