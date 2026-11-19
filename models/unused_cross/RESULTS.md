# 未用变量×类别/行为背景交叉

6组有含义交叉分别加入和全部联合，两模型共42次拟合；6进程，每模型4线程。等窗口平均score/万笔为主，汇总总分为辅。未启用类别加权。

## catboost

|配置|参数|平均/万笔|增量/万笔|总分增量|提分窗|
|---|---|---:|---:|---:|---:|
|baseline|{"id": "CBG02", "depth": 10, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|3557.75|+0.00|+0|0/3|
|catboost__geographic_habit|{"id": "CBG02", "depth": 10, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|3541.86|-15.89|-595|2/3|
|catboost__all_crosses|{"id": "CBG02", "depth": 10, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|3537.36|-20.40|-760|0/3|
|catboost__hour_band_category|{"id": "CBG02", "depth": 10, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|3531.08|-26.68|-880|0/3|
|catboost__job_category|{"id": "CBG02", "depth": 10, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|3526.83|-30.92|-1335|0/3|
|catboost__state_category|{"id": "CBG02", "depth": 10, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|3520.75|-37.01|-2025|0/3|
|catboost__population_category|{"id": "CBG02", "depth": 10, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|3512.95|-44.81|-1795|0/3|
|catboost__demographic_category|{"id": "CBG02", "depth": 10, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|3498.92|-58.83|-1835|0/3|

均值候选：baseline；总分候选：baseline。逐窗增量及六月复用诊断见results.json，不据六月重选。

## xgboost

|配置|参数|平均/万笔|增量/万笔|总分增量|提分窗|
|---|---|---:|---:|---:|---:|
|baseline|{"id": "XGE05", "max_depth": 10, "n_estimators": 1600, "reg_lambda": 10, "min_child_weight": 1, "learning_rate": 0.03}|3567.45|+0.00|+0|0/3|
|xgboost__demographic_category|{"id": "XGE05", "max_depth": 10, "n_estimators": 1600, "reg_lambda": 10, "min_child_weight": 1, "learning_rate": 0.03}|3534.22|-33.23|-1155|0/3|
|xgboost__geographic_habit|{"id": "XGE05", "max_depth": 10, "n_estimators": 1600, "reg_lambda": 10, "min_child_weight": 1, "learning_rate": 0.03}|3532.90|-34.55|-1305|0/3|
|xgboost__all_crosses|{"id": "XGE05", "max_depth": 10, "n_estimators": 1600, "reg_lambda": 10, "min_child_weight": 1, "learning_rate": 0.03}|3522.11|-45.34|-1880|0/3|
|xgboost__job_category|{"id": "XGE05", "max_depth": 10, "n_estimators": 1600, "reg_lambda": 10, "min_child_weight": 1, "learning_rate": 0.03}|3521.85|-45.60|-1360|0/3|
|xgboost__hour_band_category|{"id": "XGE05", "max_depth": 10, "n_estimators": 1600, "reg_lambda": 10, "min_child_weight": 1, "learning_rate": 0.03}|3518.59|-48.86|-1545|0/3|
|xgboost__population_category|{"id": "XGE05", "max_depth": 10, "n_estimators": 1600, "reg_lambda": 10, "min_child_weight": 1, "learning_rate": 0.03}|3518.28|-49.17|-2015|0/3|
|xgboost__state_category|{"id": "XGE05", "max_depth": 10, "n_estimators": 1600, "reg_lambda": 10, "min_child_weight": 1, "learning_rate": 0.03}|3510.87|-56.58|-2275|0/3|

均值候选：baseline；总分候选：baseline。逐窗增量及六月复用诊断见results.json，不据六月重选。

这些是反复使用的本地开发窗口，不是独立验证。未读取官方test、未生成或提交预测、未保存原生权重、未push。固定源码/参数/schema/紧凑概率保留用于审计；不能仅因输入增加就断言需要更复杂模型。
