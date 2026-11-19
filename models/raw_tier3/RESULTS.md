# Raw third-tier variables at fixed retuned parameters

## 本轮结论

- 固定所选最优参数 CBT01（depth10/800树/LR0.05/L2=30）和 XGT02（depth10/1200树/LR0.03/lambda30/child5），已有 CB16 / XGB15 输入不变。没有新的特征工程。
- 14 个分支、42 次拟合全部完成。性别、州、城市人口、客户坐标对、商户坐标对五个自然组，以及全部坐标/全部七项两个组合，在两个模型中均未提高开发期等窗口平均 score。
- 没有平均提分的自然组，预设的条件联合未触发；两模型主指标均保留原调参后基线，不新增第三档输入。
- 最接近的商户坐标组：CatBoost 平均 -10.68/万笔，只有1/3窗口提高；总分虽+205，六月却20030→19830。XGBoost 平均 -18.66/万笔，0/3窗口提高。
- 七项全部加入：CatBoost 平均 -37.32/万笔、总分-565；XGBoost 平均 -70.74/万笔、总分-3220。堆叠所有原始字段没有收益。
- 结论针对固定参数、现有输入和本轮分组加入方式；不证明原始变量完全没有信息。坐标是成对/成组测试，没有逐一拆开经纬度，也没有构造距离等派生项。
- 独立核验1151/1151通过，检查10378966行保存的预测，新增七个字段与原CSV逐值一致，所有旧特征逐值保持不变。六月已被观察，仅为诊断；没有官方测试预测或GitHub推送。

Status: complete; branches 14/14; fits 42.

CBT01: depth10/800 trees/LR0.05/L2=30; XGT02: depth10/1200 trees/LR0.03/L2=30/child5. Existing CB16/XGB15 inputs unchanged. Only literal gender/state/city_pop/lat/long/merch_lat/merch_long added; no new feature engineering.

Main score is equal-window mean absolute 50TP-100FN-5FP per10000; pooled total and window wins are separate diagnostics. Every initial branch is independently compared with its own retuned family baseline.

| Family | Run | Added raw fields | Inputs | D1 score | D2 score | D3 score | Mean/10000 | Mean gain | Total score | Total gain | Wins |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| catboost | CBT01 | baseline | 16 | 42095 | 45950 | 27205 | 2956.78 | +0.00 | 115250 | +0 | 0/3 |
| catboost | CBR__merchant_coordinates | merch_lat, merch_long | 18 | 43030 | 45600 | 26825 | 2946.10 | -10.68 | 115455 | +205 | 1/3 |
| catboost | CBR__customer_coordinates | lat, long | 18 | 42545 | 45545 | 26785 | 2935.75 | -21.03 | 114875 | -375 | 1/3 |
| catboost | CBR__state | state | 17 | 43175 | 44825 | 26990 | 2934.24 | -22.54 | 114990 | -260 | 1/3 |
| catboost | CBR__population | city_pop | 17 | 42320 | 45145 | 26960 | 2928.76 | -28.02 | 114425 | -825 | 1/3 |
| catboost | CBR__gender | gender | 17 | 41165 | 45710 | 26805 | 2920.28 | -36.50 | 113680 | -1570 | 0/3 |
| catboost | CBR__all_raw | gender, state, city_pop, lat, long, merch_lat, merch_long | 23 | 42960 | 45405 | 26320 | 2919.45 | -37.32 | 114685 | -565 | 1/3 |
| catboost | CBR__all_coordinates | lat, long, merch_lat, merch_long | 20 | 42475 | 45125 | 26675 | 2919.04 | -37.74 | 114275 | -975 | 1/3 |
| xgboost | XGT02 | baseline | 15 | 40625 | 47415 | 26970 | 2964.38 | +0.00 | 115010 | +0 | 0/3 |
| xgboost | XGR__merchant_coordinates | merch_lat, merch_long | 17 | 40500 | 46915 | 26885 | 2945.72 | -18.66 | 114300 | -710 | 0/3 |
| xgboost | XGR__customer_coordinates | lat, long | 17 | 39785 | 46430 | 27390 | 2942.44 | -21.94 | 113605 | -1405 | 1/3 |
| xgboost | XGR__population | city_pop | 16 | 39645 | 46375 | 27280 | 2934.43 | -29.95 | 113300 | -1710 | 1/3 |
| xgboost | XGR__gender | gender | 16 | 39800 | 46295 | 27215 | 2931.99 | -32.39 | 113310 | -1700 | 1/3 |
| xgboost | XGR__all_coordinates | lat, long, merch_lat, merch_long | 19 | 39225 | 46725 | 26935 | 2923.55 | -40.83 | 112885 | -2125 | 0/3 |
| xgboost | XGR__all_raw | gender, state, city_pop, lat, long, merch_lat, merch_long | 22 | 38850 | 46375 | 26565 | 2893.64 | -70.74 | 111790 | -3220 | 0/3 |
| xgboost | XGR__state | state | 16 | 38530 | 46120 | 26850 | 2893.54 | -70.84 | 111500 | -3510 | 0/3 |

## Locked leaders and June reused diagnosis

| Family | View | Run | June score | FP | FN |
|---|---|---|---:|---:|---:|
| catboost | baseline | CBT01 | 20030 | 224 | 17 |
| catboost | mean leader | CBT01 | 20030 | 224 | 17 |
| catboost | pooled leader | CBR__merchant_coordinates | 19830 | 204 | 19 |
| xgboost | baseline | XGT02 | 20380 | 214 | 15 |
| xgboost | mean leader | XGT02 | 20380 | 214 | 15 |
| xgboost | pooled leader | XGT02 | 20380 | 214 | 15 |

QA 1151/1151; 10,378,966 saved prediction rows checked.

Selection and all unions are locked before new June scores. June and development windows were previously observed, not independent validation. Native models may learn interactions among raw inputs; no explicit new distances, transforms or crosses are constructed. No official test use or GitHub push.
