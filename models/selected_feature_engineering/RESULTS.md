# Selected-predictor feature engineering at fixed retuned parameters

Status: complete; branches 13/13; fits 39.

CBT01: depth10/800 trees/LR0.05/L2=30; XGT02: depth10/1200 trees/LR0.03/L2=30/child5. Existing CB16/XGB15 inputs unchanged. Five meaningful groups: absolute amount deviations, recent activity regime, category budget ratios, category history support, circular hour. All eleven inputs already selected in both baselines; no third-tier fields.

Main score is equal-window mean absolute 50TP-100FN-5FP per10000; pooled total and window wins are separate diagnostics. Every initial branch is independently compared with its own retuned family baseline.

| Family | Run | Added derived fields | Inputs | D1 score | D2 score | D3 score | Mean/10000 | Mean gain | Total score | Total gain | Wins |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| catboost | CBF__all_engineered | amount_excess_personal, amount_excess_recent7d, amount_excess_category, hour_activity_acceleration, gap_recent_activity_scale, category_mean_to_personal_mean, category_mean_to_recent_mean, category_history_count, supported_category_amount_deviation, hour_sin, hour_cos | 27 | 47090 | 46175 | 26665 | 3015.86 | +59.08 | 119930 | +4680 | 2/3 |
| catboost | CBT01 | baseline | 16 | 42095 | 45950 | 27205 | 2956.78 | +0.00 | 115250 | +0 | 0/3 |
| catboost | CBF__circular_hour | hour_sin, hour_cos | 18 | 45065 | 45745 | 26225 | 2956.26 | -0.52 | 117035 | +1785 | 1/3 |
| catboost | CBF__category_support | category_history_count, supported_category_amount_deviation | 18 | 41475 | 45815 | 27030 | 2936.81 | -19.97 | 114320 | -930 | 0/3 |
| catboost | CBF__absolute_amount_deviation | amount_excess_personal, amount_excess_recent7d, amount_excess_category | 19 | 42750 | 45170 | 26940 | 2935.07 | -21.71 | 114860 | -390 | 1/3 |
| catboost | CBF__activity_regime | hour_activity_acceleration, gap_recent_activity_scale | 18 | 42935 | 45960 | 25995 | 2920.78 | -36.00 | 114890 | -360 | 2/3 |
| catboost | CBF__category_budget | category_mean_to_personal_mean, category_mean_to_recent_mean | 18 | 42675 | 44685 | 25625 | 2867.89 | -88.89 | 112985 | -2265 | 1/3 |
| xgboost | XGF__all_engineered | amount_excess_personal, amount_excess_recent7d, amount_excess_category, hour_activity_acceleration, gap_recent_activity_scale, category_mean_to_personal_mean, category_mean_to_recent_mean, category_history_count, supported_category_amount_deviation, hour_sin, hour_cos | 26 | 43715 | 47050 | 27240 | 3011.86 | +47.48 | 118005 | +2995 | 2/3 |
| xgboost | XGF__positive_union | hour_activity_acceleration, gap_recent_activity_scale, category_history_count, supported_category_amount_deviation, hour_sin, hour_cos | 21 | 41695 | 47390 | 27210 | 2989.44 | +25.06 | 116295 | +1285 | 2/3 |
| xgboost | XGF__activity_regime | hour_activity_acceleration, gap_recent_activity_scale | 17 | 39370 | 47970 | 27520 | 2982.60 | +18.22 | 114860 | -150 | 2/3 |
| xgboost | XGF__circular_hour | hour_sin, hour_cos | 17 | 41150 | 47065 | 27205 | 2972.39 | +8.01 | 115420 | +410 | 2/3 |
| xgboost | XGF__category_support | category_history_count, supported_category_amount_deviation | 17 | 41360 | 46500 | 27345 | 2966.10 | +1.72 | 115205 | +195 | 2/3 |
| xgboost | XGT02 | baseline | 15 | 40625 | 47415 | 26970 | 2964.38 | +0.00 | 115010 | +0 | 0/3 |
| xgboost | XGF__category_budget | category_mean_to_personal_mean, category_mean_to_recent_mean | 17 | 41385 | 46695 | 27125 | 2962.80 | -1.58 | 115205 | +195 | 2/3 |
| xgboost | XGF__absolute_amount_deviation | amount_excess_personal, amount_excess_recent7d, amount_excess_category | 18 | 39420 | 46895 | 26805 | 2925.76 | -38.61 | 113120 | -1890 | 0/3 |

## Locked leaders and June reused diagnosis

| Family | View | Run | June score | FP | FN |
|---|---|---|---:|---:|---:|
| catboost | baseline | CBT01 | 20030 | 224 | 17 |
| catboost | mean leader | CBF__all_engineered | 20535 | 273 | 12 |
| catboost | pooled leader | CBF__all_engineered | 20535 | 273 | 12 |
| xgboost | baseline | XGT02 | 20380 | 214 | 15 |
| xgboost | mean leader | XGF__all_engineered | 21290 | 212 | 9 |
| xgboost | pooled leader | XGF__all_engineered | 21290 | 212 | 9 |

QA 1086/1086; 9,834,517 saved prediction rows checked.

Selection and all unions are locked before new June scores. June and development windows were previously observed, not independent validation. New features are deterministic row-wise transformations of existing strict-past predictors; no new outside input or fitted statistics. No official test use or GitHub push.
