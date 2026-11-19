# Ablation of eleven newly engineered inputs

Status: complete; branches 38/38; new fits 114.

Fixed CBE01 CB27 / XGE05 XGB26 parameters. Only new model input columns removed; all other feature values unchanged. Mean absolute official score per10000 is primary; pooled total shown separately. Positive deletion gain means the smaller input set scored better.

| Family | Run | Removed inputs | Inputs | D1 score | D2 score | D3 score | Mean/10000 | Mean gain | Total score | Total gain | Wins |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| catboost | CBA__drop__hour_activity_acceleration | hour_activity_acceleration | 26 | 46475 | 46000 | 27160 | 3021.96 | +5.11 | 119635 | +15 | 1/3 |
| catboost | CBA__drop__category_mean_to_personal_mean | category_mean_to_personal_mean | 26 | 46465 | 46715 | 26690 | 3021.93 | +5.07 | 119870 | +250 | 1/3 |
| catboost | CBE01 | full baseline | 27 | 46550 | 46190 | 26880 | 3016.85 | +0.00 | 119620 | +0 | 0/3 |
| catboost | CBA__dropgroup__category_support | category_history_count, supported_category_amount_deviation | 25 | 45610 | 45885 | 27375 | 3014.60 | -2.25 | 118870 | -750 | 1/3 |
| catboost | CBA__keep_top3 | amount_excess_personal, amount_excess_recent7d, amount_excess_category, hour_activity_acceleration, gap_recent_activity_scale, category_mean_to_personal_mean, category_history_count, supported_category_amount_deviation | 19 | 44910 | 46340 | 27140 | 3006.77 | -10.08 | 118390 | -1230 | 2/3 |
| catboost | CBA__drop__amount_excess_recent7d | amount_excess_recent7d | 26 | 45910 | 46345 | 26720 | 3004.94 | -11.92 | 118975 | -645 | 1/3 |
| catboost | CBA__drop__amount_excess_personal | amount_excess_personal | 26 | 47070 | 45565 | 26805 | 3004.93 | -11.92 | 119440 | -180 | 1/3 |
| catboost | CBA__drop__gap_recent_activity_scale | gap_recent_activity_scale | 26 | 46895 | 45540 | 26845 | 3003.25 | -13.60 | 119280 | -340 | 1/3 |
| catboost | CBA__drop__amount_excess_category | amount_excess_category | 26 | 46655 | 45885 | 26665 | 3001.60 | -15.25 | 119205 | -415 | 1/3 |
| catboost | CBA__drop__supported_category_amount_deviation | supported_category_amount_deviation | 26 | 45265 | 46500 | 26750 | 3000.62 | -16.23 | 118515 | -1105 | 1/3 |
| catboost | CBA__drop__category_history_count | category_history_count | 26 | 45820 | 45435 | 27180 | 2997.86 | -18.99 | 118435 | -1185 | 1/3 |
| catboost | CBA__drop__category_mean_to_recent_mean | category_mean_to_recent_mean | 26 | 45800 | 45595 | 27050 | 2996.58 | -20.27 | 118445 | -1175 | 1/3 |
| catboost | CBA__drop__hour_sin | hour_sin | 26 | 46540 | 45955 | 26535 | 2996.49 | -20.36 | 119030 | -590 | 0/3 |
| catboost | CBA__drop__hour_cos | hour_cos | 26 | 44975 | 45895 | 27100 | 2994.25 | -22.61 | 117970 | -1650 | 1/3 |
| catboost | CBA__dropgroup__absolute_amount_deviation | amount_excess_personal, amount_excess_recent7d, amount_excess_category | 24 | 45655 | 45800 | 26845 | 2991.60 | -25.25 | 118300 | -1320 | 0/3 |
| catboost | CBA__mean_positive | hour_activity_acceleration, category_mean_to_personal_mean | 25 | 45125 | 46070 | 26695 | 2984.81 | -32.04 | 117890 | -1730 | 0/3 |
| catboost | CBA__dropgroup__category_budget | category_mean_to_personal_mean, category_mean_to_recent_mean | 25 | 45315 | 45300 | 27055 | 2981.63 | -35.22 | 117670 | -1950 | 1/3 |
| catboost | CBA__drop_all_new | amount_excess_personal, amount_excess_recent7d, amount_excess_category, hour_activity_acceleration, gap_recent_activity_scale, category_mean_to_personal_mean, category_mean_to_recent_mean, category_history_count, supported_category_amount_deviation, hour_sin, hour_cos | 16 | 42165 | 45590 | 27515 | 2960.73 | -56.12 | 115270 | -4350 | 1/3 |
| catboost | CBA__dropgroup__activity_regime | hour_activity_acceleration, gap_recent_activity_scale | 25 | 44965 | 45110 | 26255 | 2939.01 | -77.84 | 116330 | -3290 | 0/3 |
| catboost | CBA__dropgroup__circular_hour | hour_sin, hour_cos | 25 | 44565 | 44265 | 26120 | 2904.99 | -111.86 | 114950 | -4670 | 0/3 |
| xgboost | XGA__drop__supported_category_amount_deviation | supported_category_amount_deviation | 25 | 45785 | 47810 | 27830 | 3087.01 | +16.33 | 121425 | +630 | 2/3 |
| xgboost | XGA__mean_positive | amount_excess_category, supported_category_amount_deviation | 24 | 45745 | 47505 | 27770 | 3075.84 | +5.16 | 121020 | +225 | 2/3 |
| xgboost | XGA__drop__amount_excess_category | amount_excess_category | 25 | 45090 | 47675 | 27815 | 3072.38 | +1.70 | 120580 | -215 | 1/3 |
| xgboost | XGE05 | full baseline | 26 | 45410 | 47840 | 27545 | 3070.68 | +0.00 | 120795 | +0 | 0/3 |
| xgboost | XGA__drop__hour_cos | hour_cos | 25 | 45410 | 47390 | 27760 | 3067.34 | -3.34 | 120560 | -235 | 1/3 |
| xgboost | XGA__drop__category_mean_to_recent_mean | category_mean_to_recent_mean | 25 | 45470 | 47380 | 27640 | 3063.13 | -7.55 | 120490 | -305 | 2/3 |
| xgboost | XGA__drop__hour_activity_acceleration | hour_activity_acceleration | 25 | 44875 | 47470 | 27725 | 3060.05 | -10.63 | 120070 | -725 | 1/3 |
| xgboost | XGA__dropgroup__absolute_amount_deviation | amount_excess_personal, amount_excess_recent7d, amount_excess_category | 23 | 44645 | 47680 | 27615 | 3057.77 | -12.91 | 119940 | -855 | 1/3 |
| xgboost | XGA__drop__category_history_count | category_history_count | 25 | 44880 | 47795 | 27365 | 3054.26 | -16.42 | 120040 | -755 | 0/3 |
| xgboost | XGA__dropgroup__activity_regime | hour_activity_acceleration, gap_recent_activity_scale | 24 | 44705 | 47410 | 27630 | 3052.06 | -18.62 | 119745 | -1050 | 1/3 |
| xgboost | XGA__drop__gap_recent_activity_scale | gap_recent_activity_scale | 25 | 44290 | 47540 | 27425 | 3041.03 | -29.65 | 119255 | -1540 | 0/3 |
| xgboost | XGA__drop__amount_excess_personal | amount_excess_personal | 25 | 44890 | 47570 | 27025 | 3034.68 | -36.00 | 119485 | -1310 | 0/3 |
| xgboost | XGA__drop__hour_sin | hour_sin | 25 | 44130 | 47140 | 27520 | 3031.79 | -38.89 | 118790 | -2005 | 0/3 |
| xgboost | XGA__dropgroup__category_budget | category_mean_to_personal_mean, category_mean_to_recent_mean | 24 | 44515 | 46620 | 27615 | 3027.51 | -43.17 | 118750 | -2045 | 1/3 |
| xgboost | XGA__dropgroup__category_support | category_history_count, supported_category_amount_deviation | 24 | 44050 | 47195 | 27270 | 3021.96 | -48.72 | 118515 | -2280 | 0/3 |
| xgboost | XGA__keep_top3 | amount_excess_personal, amount_excess_category, hour_activity_acceleration, gap_recent_activity_scale, category_mean_to_recent_mean, category_history_count, supported_category_amount_deviation, hour_cos | 18 | 44840 | 46975 | 27085 | 3020.46 | -50.22 | 118900 | -1895 | 0/3 |
| xgboost | XGA__drop__category_mean_to_personal_mean | category_mean_to_personal_mean | 25 | 44150 | 47375 | 26800 | 3009.29 | -61.39 | 118325 | -2470 | 0/3 |
| xgboost | XGA__dropgroup__circular_hour | hour_sin, hour_cos | 24 | 44980 | 46350 | 27115 | 3007.08 | -63.60 | 118445 | -2350 | 0/3 |
| xgboost | XGA__drop__amount_excess_recent7d | amount_excess_recent7d | 25 | 43970 | 47495 | 26380 | 2992.84 | -77.84 | 117845 | -2950 | 0/3 |
| xgboost | XGA__drop_all_new | amount_excess_personal, amount_excess_recent7d, amount_excess_category, hour_activity_acceleration, gap_recent_activity_scale, category_mean_to_personal_mean, category_mean_to_recent_mean, category_history_count, supported_category_amount_deviation, hour_sin, hour_cos | 15 | 41370 | 46510 | 26560 | 2934.82 | -135.86 | 114440 | -6355 | 0/3 |

## Locked leaders and reused June diagnosis

| Family | View | Run | June score | FP | FN |
|---|---|---|---:|---:|---:|
| catboost | baseline | CBE01 | 20665 | 217 | 13 |
| catboost | mean leader | CBA__drop__hour_activity_acceleration | 20950 | 190 | 12 |
| catboost | pooled leader | CBA__drop__category_mean_to_personal_mean | 20870 | 236 | 11 |
| xgboost | baseline | XGE05 | 20745 | 351 | 8 |
| xgboost | mean leader | XGA__drop__supported_category_amount_deviation | 20580 | 144 | 16 |
| xgboost | pooled leader | XGA__drop__supported_category_amount_deviation | 20580 | 144 | 16 |

QA 2822/2822; 25,727,970 saved prediction rows checked.

Initial single/group/all-new deletions and deduplicated positive-drop unions/top-three-only probes are predeclared. Top-three is a heuristic chosen on reused development data, not an optimal subset proof. Choices locked before new June diagnosis. Neither development nor June is independent blind validation. No official test scoring or push.
