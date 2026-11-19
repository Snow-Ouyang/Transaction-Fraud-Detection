# Fixed-input parameter retuning

## 本轮结论

- 26 个新参数配置、78 次训练全部完成；CatBoost16 / XGBoost15 输入不变。独立 QA 1,988/1,988 通过，核验 18,229,024 行保存的预测。
- 主指标最优 CatBoost：depth=10、800 树、LR=0.05、L2=30。平均 score 2926.45 → 2956.78（+30.33/万笔），总分 +410，2/3 窗口提高；六月 19335 → 20030。
- 主指标最优 XGBoost：depth=10、1200 树、LR=0.03、lambda=30、min_child_weight=5。平均 score 2960.49 → 2964.38（+3.89/万笔），总分 -265，仅 1/3 窗口提高；六月 20075 → 20380。增益很小且跨窗口混合，不能称明显稳定提升。
- CatBoost 另有总分最优候选：depth=10、800 树、LR=0.05、L2=10；平均 +27.31/万笔、总分 +1240、3/3 窗口提高，六月 20280。保留作次级候选；未用六月重新选择。
- 两模型的主指标最优都保持深度10。提高到12未胜出；本轮深度8对照也未胜出。增加特征不要求把所有参数调大，树数、学习率、正则需配合。
- 完整新参数注册表见 selected_models.json；原 configs/current_models.json 和旧模型均保持为比较基线。本轮没有恢复旧删项、引入第三档变量或推送 GitHub。六月已被观察，只是诊断。

Status: complete; complete configurations 26/26; new fits planned 78.

Fixed CB16 / XGB15 input columns. Score = 50TP-100FN-5FP. Main rank is equal-window mean absolute score/10000; pooled total shown separately. Thresholds optimized only in preceding calibration windows. No official test predictions or Git push.

More features do not imply a deeper optimum. Most configurations test equal/deeper trees and larger budgets, with two shallower controls per family. Larger L2/min_child_weight strengthen constraints. Full fixed grid is in protocol.json.

| Family | Run | depth | Trees | LR | L2 | Child | D1 score | D2 score | D3 score | Mean/10000 | Mean gain | Total score | Total gain | Wins |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| catboost | CBT01 | 10 | 800 | 0.05 | 30 | - | 42095 | 45950 | 27205 | 2956.78 | +30.33 | 115250 | +410 | 2/3 |
| catboost | CBT07 | 10 | 800 | 0.05 | 10 | - | 43475 | 46060 | 26545 | 2953.75 | +27.31 | 116080 | +1240 | 3/3 |
| catboost | CBT08 | 10 | 800 | 0.08 | 30 | - | 43365 | 45350 | 27015 | 2952.12 | +25.68 | 115730 | +890 | 2/3 |
| catboost | CB__combined | 10 | 500 | 0.05 | 30 | - | 42670 | 45890 | 26280 | 2926.45 | +0.00 | 114840 | +0 | 0/3 |
| catboost | CBT05 | 10 | 800 | 0.05 | 60 | - | 42690 | 44430 | 27230 | 2926.11 | -0.33 | 114350 | -490 | 2/3 |
| catboost | CBT02 | 10 | 1200 | 0.03 | 30 | - | 43030 | 45130 | 26500 | 2920.43 | -6.02 | 114660 | -180 | 2/3 |
| catboost | CBT04 | 12 | 800 | 0.05 | 30 | - | 42290 | 44555 | 26440 | 2891.56 | -34.89 | 113285 | -1555 | 1/3 |
| catboost | CBT09 | 10 | 1200 | 0.03 | 60 | - | 40810 | 44655 | 26745 | 2884.36 | -42.09 | 112210 | -2630 | 1/3 |
| catboost | CBT10 | 8 | 800 | 0.05 | 30 | - | 43545 | 45170 | 25265 | 2879.35 | -47.10 | 113980 | -860 | 1/3 |
| catboost | CBT11 | 8 | 800 | 0.05 | 60 | - | 41755 | 44535 | 26245 | 2875.13 | -51.32 | 112535 | -2305 | 0/3 |
| catboost | CBT06 | 12 | 500 | 0.05 | 60 | - | 41050 | 43480 | 26275 | 2837.59 | -88.85 | 110805 | -4035 | 0/3 |
| catboost | CBT03 | 12 | 500 | 0.05 | 30 | - | 41550 | 44140 | 25200 | 2819.31 | -107.14 | 110890 | -3950 | 0/3 |
| xgboost | XGT02 | 10 | 1200 | 0.03 | 30 | 5 | 40625 | 47415 | 26970 | 2964.38 | +3.89 | 115010 | -265 | 1/3 |
| xgboost | XGT06 | 12 | 500 | 0.05 | 60 | 5 | 41030 | 47025 | 27020 | 2962.05 | +1.56 | 115075 | -200 | 2/3 |
| xgboost | XGB__joint__mean_positive | 10 | 500 | 0.05 | 30 | 5 | 41590 | 46690 | 26995 | 2960.49 | +0.00 | 115275 | +0 | 0/3 |
| xgboost | XGT03 | 12 | 500 | 0.05 | 30 | 5 | 41345 | 46370 | 27240 | 2958.17 | -2.33 | 114955 | -320 | 1/3 |
| xgboost | XGT05 | 10 | 800 | 0.05 | 60 | 5 | 41855 | 46650 | 26850 | 2957.54 | -2.95 | 115355 | +80 | 1/3 |
| xgboost | XGT11 | 10 | 800 | 0.08 | 30 | 5 | 40715 | 46550 | 27225 | 2952.92 | -7.57 | 114490 | -785 | 1/3 |
| xgboost | XGT01 | 10 | 800 | 0.05 | 30 | 5 | 39815 | 47015 | 27130 | 2948.01 | -12.48 | 113960 | -1315 | 2/3 |
| xgboost | XGT13 | 8 | 800 | 0.05 | 30 | 5 | 40035 | 46570 | 27305 | 2946.49 | -14.00 | 113910 | -1365 | 1/3 |
| xgboost | XGT04 | 12 | 800 | 0.05 | 30 | 5 | 40280 | 46220 | 27295 | 2940.42 | -20.08 | 113795 | -1480 | 1/3 |
| xgboost | XGT07 | 10 | 800 | 0.05 | 10 | 5 | 39315 | 46245 | 27195 | 2922.58 | -37.91 | 112755 | -2520 | 1/3 |
| xgboost | XGT08 | 10 | 800 | 0.05 | 30 | 1 | 40555 | 46030 | 25375 | 2861.93 | -98.56 | 111960 | -3315 | 0/3 |
| xgboost | XGT10 | 12 | 800 | 0.05 | 60 | 10 | 38155 | 45490 | 26600 | 2861.00 | -99.49 | 110245 | -5030 | 0/3 |
| xgboost | XGT14 | 8 | 800 | 0.05 | 60 | 10 | 38990 | 45240 | 26365 | 2857.35 | -103.14 | 110595 | -4680 | 0/3 |
| xgboost | XGT09 | 10 | 800 | 0.05 | 30 | 10 | 38070 | 45825 | 26305 | 2856.76 | -103.73 | 110200 | -5075 | 0/3 |
| xgboost | XGT12 | 10 | 1200 | 0.03 | 60 | 10 | 37785 | 44625 | 26400 | 2824.28 | -136.22 | 108810 | -6465 | 0/3 |
| xgboost | XGT15 | 10 | 800 | 0.05 | 30 | 20 | 35165 | 44730 | 26060 | 2774.07 | -186.42 | 105955 | -9320 | 0/3 |

## Locked leaders and June reused diagnosis

| Family | View | Run | June score | FP | FN |
|---|---|---|---:|---:|---:|
| catboost | baseline | CB__combined | 19335 | 273 | 20 |
| catboost | equal-window leader | CBT01 | 20030 | 224 | 17 |
| catboost | pooled leader | CBT07 | 20280 | 114 | 19 |
| xgboost | baseline | XGB__joint__mean_positive | 20075 | 305 | 14 |
| xgboost | equal-window leader | XGT02 | 20380 | 214 | 15 |
| xgboost | pooled leader | XGT05 | 20225 | 335 | 12 |

QA: 1988/1988; 18,229,024 saved prediction rows checked.

Development windows and June have been repeatedly observed. Candidate ranking is research selection, not independent validation. Inputs are fixed; no old drops are restored and no third-tier variables are tested in this round.
