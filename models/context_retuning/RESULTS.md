# 固定40/40输入的容量搜索

42组网格配置（2组复用基线），新增120次拟合；6进程，每模型4线程。等窗口平均score/万笔为主，汇总总分为辅。未启用类别加权。

## catboost

|配置|参数|平均/万笔|增量/万笔|总分增量|提分窗|
|---|---|---:|---:|---:|---:|
|baseline|{"id": "CBG02", "depth": 10, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|3557.75|+0.00|+0|0/3|
|catboost__CBR06|{"id": "CBR06", "depth": 10, "iterations": 1400, "l2_leaf_reg": 60, "learning_rate": 0.05}|3556.31|-1.44|-180|1/3|
|catboost__CBR17|{"id": "CBR17", "depth": 12, "iterations": 1400, "l2_leaf_reg": 30, "learning_rate": 0.05}|3549.93|-7.82|-295|1/3|
|catboost__CBR10|{"id": "CBR10", "depth": 11, "iterations": 1400, "l2_leaf_reg": 10, "learning_rate": 0.05}|3547.11|-10.64|-575|1/3|
|catboost__CBR18|{"id": "CBR18", "depth": 12, "iterations": 1400, "l2_leaf_reg": 60, "learning_rate": 0.05}|3546.49|-11.26|-225|1/3|
|catboost__CBR15|{"id": "CBR15", "depth": 12, "iterations": 1000, "l2_leaf_reg": 60, "learning_rate": 0.05}|3545.52|-12.23|-350|0/3|
|catboost__CBR03|{"id": "CBR03", "depth": 10, "iterations": 1000, "l2_leaf_reg": 60, "learning_rate": 0.05}|3545.26|-12.49|-435|1/3|
|catboost__CBR05|{"id": "CBR05", "depth": 10, "iterations": 1400, "l2_leaf_reg": 30, "learning_rate": 0.05}|3542.13|-15.63|-655|1/3|
|catboost__CBR07|{"id": "CBR07", "depth": 11, "iterations": 1000, "l2_leaf_reg": 10, "learning_rate": 0.05}|3538.97|-18.78|-900|0/3|
|catboost__CBR14|{"id": "CBR14", "depth": 12, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|3537.64|-20.12|-770|0/3|
|catboost__CBR13|{"id": "CBR13", "depth": 12, "iterations": 1000, "l2_leaf_reg": 10, "learning_rate": 0.05}|3537.61|-20.15|-520|1/3|
|catboost__CBR11|{"id": "CBR11", "depth": 11, "iterations": 1400, "l2_leaf_reg": 30, "learning_rate": 0.05}|3535.33|-22.43|-865|0/3|
|catboost__CBR16|{"id": "CBR16", "depth": 12, "iterations": 1400, "l2_leaf_reg": 10, "learning_rate": 0.05}|3534.47|-23.28|-565|1/3|
|catboost__CBR08|{"id": "CBR08", "depth": 11, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|3531.80|-25.95|-1050|1/3|
|catboost__CBR09|{"id": "CBR09", "depth": 11, "iterations": 1000, "l2_leaf_reg": 60, "learning_rate": 0.05}|3530.21|-27.54|-1340|0/3|
|catboost__CBR04|{"id": "CBR04", "depth": 10, "iterations": 1400, "l2_leaf_reg": 10, "learning_rate": 0.05}|3529.54|-28.21|-1200|0/3|
|catboost__CBR12|{"id": "CBR12", "depth": 11, "iterations": 1400, "l2_leaf_reg": 60, "learning_rate": 0.05}|3525.84|-31.91|-1450|0/3|
|catboost__CBR01|{"id": "CBR01", "depth": 10, "iterations": 1000, "l2_leaf_reg": 10, "learning_rate": 0.05}|3512.70|-45.05|-1595|0/3|

均值候选：baseline；总分候选：baseline。逐窗增量及六月复用诊断见results.json，不据六月重选。

## xgboost

|配置|参数|平均/万笔|增量/万笔|总分增量|提分窗|
|---|---|---:|---:|---:|---:|
|baseline|{"id": "XGE05", "max_depth": 10, "n_estimators": 1600, "reg_lambda": 10, "min_child_weight": 1, "learning_rate": 0.03}|3567.45|+0.00|+0|0/3|
|xgboost__XGR09|{"id": "XGR09", "max_depth": 11, "n_estimators": 1600, "reg_lambda": 10, "min_child_weight": 1, "learning_rate": 0.03}|3566.69|-0.76|-195|1/3|
|xgboost__XGR04|{"id": "XGR04", "max_depth": 10, "n_estimators": 1600, "reg_lambda": 30, "min_child_weight": 5, "learning_rate": 0.03}|3566.18|-1.27|-245|1/3|
|xgboost__XGR22|{"id": "XGR22", "max_depth": 12, "n_estimators": 2200, "reg_lambda": 10, "min_child_weight": 5, "learning_rate": 0.03}|3564.94|-2.51|-520|1/3|
|xgboost__XGR10|{"id": "XGR10", "max_depth": 11, "n_estimators": 1600, "reg_lambda": 10, "min_child_weight": 5, "learning_rate": 0.03}|3564.43|-3.02|-545|2/3|
|xgboost__XGR08|{"id": "XGR08", "max_depth": 10, "n_estimators": 2200, "reg_lambda": 30, "min_child_weight": 5, "learning_rate": 0.03}|3563.46|-3.99|-340|1/3|
|xgboost__XGR06|{"id": "XGR06", "max_depth": 10, "n_estimators": 2200, "reg_lambda": 10, "min_child_weight": 5, "learning_rate": 0.03}|3562.79|-4.66|-575|1/3|
|xgboost__XGR14|{"id": "XGR14", "max_depth": 11, "n_estimators": 2200, "reg_lambda": 10, "min_child_weight": 5, "learning_rate": 0.03}|3562.21|-5.25|-610|1/3|
|xgboost__XGR24|{"id": "XGR24", "max_depth": 12, "n_estimators": 2200, "reg_lambda": 30, "min_child_weight": 5, "learning_rate": 0.03}|3561.62|-5.83|-395|1/3|
|xgboost__XGR05|{"id": "XGR05", "max_depth": 10, "n_estimators": 2200, "reg_lambda": 10, "min_child_weight": 1, "learning_rate": 0.03}|3560.26|-7.20|-645|1/3|
|xgboost__XGR18|{"id": "XGR18", "max_depth": 12, "n_estimators": 1600, "reg_lambda": 10, "min_child_weight": 5, "learning_rate": 0.03}|3559.93|-7.52|-595|1/3|
|xgboost__XGR16|{"id": "XGR16", "max_depth": 11, "n_estimators": 2200, "reg_lambda": 30, "min_child_weight": 5, "learning_rate": 0.03}|3559.83|-7.63|-525|1/3|
|xgboost__XGR02|{"id": "XGR02", "max_depth": 10, "n_estimators": 1600, "reg_lambda": 10, "min_child_weight": 5, "learning_rate": 0.03}|3559.66|-7.80|-670|1/3|
|xgboost__XGR20|{"id": "XGR20", "max_depth": 12, "n_estimators": 1600, "reg_lambda": 30, "min_child_weight": 5, "learning_rate": 0.03}|3555.69|-11.76|-715|1/3|
|xgboost__XGR21|{"id": "XGR21", "max_depth": 12, "n_estimators": 2200, "reg_lambda": 10, "min_child_weight": 1, "learning_rate": 0.03}|3555.11|-12.34|-415|0/3|
|xgboost__XGR13|{"id": "XGR13", "max_depth": 11, "n_estimators": 2200, "reg_lambda": 10, "min_child_weight": 1, "learning_rate": 0.03}|3553.28|-14.17|-1185|1/3|
|xgboost__XGR19|{"id": "XGR19", "max_depth": 12, "n_estimators": 1600, "reg_lambda": 30, "min_child_weight": 1, "learning_rate": 0.03}|3551.65|-15.80|-810|1/3|
|xgboost__XGR23|{"id": "XGR23", "max_depth": 12, "n_estimators": 2200, "reg_lambda": 30, "min_child_weight": 1, "learning_rate": 0.03}|3551.38|-16.08|-840|1/3|
|xgboost__XGR12|{"id": "XGR12", "max_depth": 11, "n_estimators": 1600, "reg_lambda": 30, "min_child_weight": 5, "learning_rate": 0.03}|3551.04|-16.41|-810|1/3|
|xgboost__XGR17|{"id": "XGR17", "max_depth": 12, "n_estimators": 1600, "reg_lambda": 10, "min_child_weight": 1, "learning_rate": 0.03}|3547.70|-19.75|-885|0/3|
|xgboost__XGR15|{"id": "XGR15", "max_depth": 11, "n_estimators": 2200, "reg_lambda": 30, "min_child_weight": 1, "learning_rate": 0.03}|3538.34|-29.12|-1325|1/3|
|xgboost__XGR11|{"id": "XGR11", "max_depth": 11, "n_estimators": 1600, "reg_lambda": 30, "min_child_weight": 1, "learning_rate": 0.03}|3536.44|-31.01|-1405|1/3|
|xgboost__XGR07|{"id": "XGR07", "max_depth": 10, "n_estimators": 2200, "reg_lambda": 30, "min_child_weight": 1, "learning_rate": 0.03}|3536.20|-31.25|-1300|0/3|
|xgboost__XGR03|{"id": "XGR03", "max_depth": 10, "n_estimators": 1600, "reg_lambda": 30, "min_child_weight": 1, "learning_rate": 0.03}|3529.07|-38.39|-1525|0/3|

均值候选：baseline；总分候选：baseline。逐窗增量及六月复用诊断见results.json，不据六月重选。

这些是反复使用的本地开发窗口，不是独立验证。未读取官方test、未生成或提交预测、未保存原生权重、未push。固定源码/参数/schema/紧凑概率保留用于审计；不能仅因输入增加就断言需要更复杂模型。
