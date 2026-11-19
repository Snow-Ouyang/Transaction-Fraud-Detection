# CatBoost深度×category×全局频率交互

8组完整因子配置（1组复用基线），新增21次拟合；6进程，每模型4线程。等窗口平均score/万笔为主，汇总总分为辅。未启用类别加权。

## catboost

|配置|参数|平均/万笔|增量/万笔|总分增量|提分窗|
|---|---|---:|---:|---:|---:|
|baseline|{"id": "CBG02", "depth": 10, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|3557.75|+0.00|+0|0/3|
|cb_d10_category0_frequency1|{"id": "CBI06", "depth": 10, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|3511.72|-46.03|-2175|0/3|
|cb_d8_category0_frequency0|{"id": "CBI01", "depth": 8, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|3509.36|-48.39|-1475|0/3|
|cb_d8_category0_frequency1|{"id": "CBI02", "depth": 8, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|3507.08|-50.67|-2200|0/3|
|cb_d10_category1_frequency1|{"id": "CBI08", "depth": 10, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|3467.77|-89.98|-4290|0/3|
|cb_d8_category1_frequency1|{"id": "CBI04", "depth": 8, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|3455.37|-102.39|-5175|0/3|
|cb_d8_category1_frequency0|{"id": "CBI03", "depth": 8, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|-11196.53|-14754.28|-646800|0/3|
|cb_d10_category1_frequency0|{"id": "CBI07", "depth": 10, "iterations": 1000, "l2_leaf_reg": 30, "learning_rate": 0.05}|-12196.67|-15754.42|-835575|0/3|

均值候选：baseline；总分候选：baseline。逐窗增量及六月复用诊断见results.json，不据六月重选。

这些是反复使用的本地开发窗口，不是独立验证。未读取官方test、未生成或提交预测、未保存原生权重、未push。固定源码/参数/schema/紧凑概率保留用于审计；不能仅因输入增加就断言需要更复杂模型。
