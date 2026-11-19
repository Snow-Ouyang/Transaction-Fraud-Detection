# 实际运行参数与特征语义对照

以下参数来自实际拟合模型get_all_params记录，并非默认值猜测。

|参数|队友CatBoost50|我们CatBoost40|
|---|---|---|
|iterations|800|1000|
|depth|8|10|
|learning_rate|0.05000000074505806|0.05000000074505806|
|l2_leaf_reg|3|30|
|has_time|False|True|
|random_seed|42|7406|
|boosting_type|Plain|Plain|
|bootstrap_type|MVS|MVS|
|counter_calc_method|SkipTest|SkipTest|
|max_ctr_complexity|4|4|
|border_count|254|254|
|leaf_estimation_iterations|10|10|

两者boosting_type均为Plain、bootstrap均为MVS、counter_calc_method均SkipTest，不能把这些相同设置说成差异。队友关键差异含L2=3与has_time=False；此前40项搜索L2范围10/30/60且has_time始终True，因此没有检验这组设置，深度8实验阴性不等于已排除队友配置。

|方面|队友原实现|我们的当前实现|
|---|---|---|
|分类输入|原始category|CB为hour；XGB为hour/weekday/merchant|
|时段|数值hour/dow/is_weekend|分类hour及sin/cos，XGB另weekday|
|金额|amt与log_amt及历史比例|amt与丰富相对/差额/支持度表示|
|近期全局频率|category/merchant/hour/state/job×1/7日×份额/次数，共20项|CB不保留；XGB只保留global_state_share_1d|
|类别金额|全体同类别7日log金额基准与偏离|两模型保留相应两项，但严格排除同秒并cast float32|
|个人类别背景|new_category及类别重复间隔等|另有category_past_share、收缩类别金额均值及其背景交叉|
|客户匹配|first/last/dob/street拼接|first/last/dob/street/zip规范化后内部hash|
|同秒历史|按时间/行序的先前行可计入同秒交易|所有同秒相互排除|
|上一商户|上一行商户位置|上一不同时间戳全部商户位置的均值|
|速度|时间差至少60秒|使用实际正间隔，不另设60秒下限|
|标准差冷启动|只有一笔历史时仍NaN|已有一笔历史时总体std=0|
|距离半径|6371km|6371.0088km|
|最新公共提交最终训练|全标签+六块OOF阈值（用户报告149210，CSV绑定未核实）|preJune拟合+June阈值（CB135310/XGB133025）|

两模型六块OOF和向前比较均保持各自的特征定义、参数、编码和历史语义。这是完整固定模型/管线对比，没有因果隔离每一处差异。
