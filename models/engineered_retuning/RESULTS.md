# Fixed-input parameter retuning

Status: complete; complete configurations 16/16; new fits planned 48.

Fixed CB27 / XGB26 engineered input columns. Score = 50TP-100FN-5FP. Main rank is equal-window mean absolute score/10000; pooled total shown separately. Thresholds optimized only in preceding calibration windows. No official test predictions or Git push.

More features do not imply a deeper optimum. Every new configuration tests equal/deeper trees and equal/larger tree budgets relative to its current engineered baseline; learning rate and constraints are varied in the predeclared finite grid. Larger L2/min_child_weight strengthen constraints. Full fixed grid is in protocol.json.

| Family | Run | depth | Trees | LR | L2 | Child | D1 score | D2 score | D3 score | Mean/10000 | Mean gain | Total score | Total gain | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| catboost | CBE01 | 10 | 1200 | 0.05 | 30 | - | 46550 | 46190 | 26880 | 3016.85 | +0.99 | 119620 | -310 | 2/3 |
| catboost | CBF__all_engineered | 10 | 800 | 0.05 | 30 | - | 47090 | 46175 | 26665 | 3015.86 | +0.00 | 119930 | +0 | 0/3 |
| catboost | CBE05 | 10 | 1200 | 0.05 | 10 | - | 46475 | 45585 | 26980 | 3003.61 | -12.26 | 119040 | -890 | 1/3 |
| catboost | CBE07 | 10 | 1200 | 0.05 | 60 | - | 45765 | 46330 | 26710 | 3001.96 | -13.91 | 118805 | -1125 | 2/3 |
| catboost | CBE02 | 10 | 1600 | 0.03 | 30 | - | 45655 | 46575 | 26510 | 2998.78 | -17.09 | 118740 | -1190 | 1/3 |
| catboost | CBE03 | 12 | 800 | 0.05 | 30 | - | 45265 | 45865 | 26965 | 2992.34 | -23.52 | 118095 | -1835 | 1/3 |
| catboost | CBE08 | 11 | 1000 | 0.04 | 30 | - | 44465 | 46535 | 26720 | 2988.35 | -27.52 | 117720 | -2210 | 2/3 |
| catboost | CBE04 | 12 | 1200 | 0.03 | 30 | - | 44935 | 46470 | 26150 | 2970.64 | -45.22 | 117555 | -2375 | 1/3 |
| catboost | CBE06 | 12 | 800 | 0.05 | 60 | - | 45120 | 46060 | 26055 | 2958.63 | -57.24 | 117235 | -2695 | 0/3 |
| xgboost | XGE05 | 10 | 1600 | 0.03 | 10 | 1 | 45410 | 47840 | 27545 | 3070.68 | +58.82 | 120795 | +2790 | 3/3 |
| xgboost | XGF__all_engineered | 10 | 1200 | 0.03 | 30 | 5 | 43715 | 47050 | 27240 | 3011.86 | +0.00 | 118005 | +0 | 0/3 |
| xgboost | XGE01 | 10 | 1800 | 0.03 | 30 | 5 | 42605 | 46490 | 27510 | 2991.16 | -20.69 | 116605 | -1400 | 1/3 |
| xgboost | XGE03 | 12 | 1200 | 0.03 | 30 | 5 | 41390 | 46870 | 27515 | 2983.30 | -28.56 | 115775 | -2230 | 1/3 |
| xgboost | XGE02 | 10 | 2000 | 0.02 | 30 | 5 | 41480 | 46300 | 27585 | 2972.25 | -39.60 | 115365 | -2640 | 1/3 |
| xgboost | XGE04 | 12 | 1600 | 0.02 | 30 | 5 | 41370 | 46880 | 26795 | 2954.19 | -57.66 | 115045 | -2960 | 0/3 |
| xgboost | XGE08 | 11 | 1600 | 0.025 | 30 | 5 | 42640 | 46430 | 26500 | 2949.30 | -62.56 | 115570 | -2435 | 0/3 |
| xgboost | XGE06 | 12 | 1200 | 0.03 | 60 | 10 | 41170 | 46025 | 26375 | 2911.40 | -100.46 | 113570 | -4435 | 0/3 |
| xgboost | XGE07 | 10 | 1600 | 0.03 | 60 | 10 | 41140 | 46375 | 25990 | 2904.75 | -107.10 | 113505 | -4500 | 0/3 |

## Locked leaders and June reused diagnosis

| Family | View | Run | June score | FP | FN |
|---|---|---|---:|---:|---:|
| catboost | baseline | CBF__all_engineered | 20535 | 273 | 12 |
| catboost | equal-window leader | CBE01 | 20665 | 217 | 13 |
| catboost | pooled leader | CBF__all_engineered | 20535 | 273 | 12 |
| xgboost | baseline | XGF__all_engineered | 21290 | 212 | 9 |
| xgboost | equal-window leader | XGE05 | 20745 | 351 | 8 |
| xgboost | pooled leader | XGE05 | 20745 | 351 | 8 |

QA: 1285/1285; 11,731,198 saved prediction rows checked.

Development windows and June have been repeatedly observed. Candidate ranking is research selection, not independent validation. Inputs are fixed; no old drops are restored and no third-tier variables are tested in this round.
