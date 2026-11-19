# XGBoost30 depth8 + CatBoost46变量差集

用户授权将当前CatBoost46包含且XGB30缺席的变量合并加入XGBoost；先只将XGB原参数depth5改为depth8，800树及其余参数保持不变。CatBoost46是暂停前完整四轮路径（删除card_max_prior、lcnt_hour_1d、amt_z、speed_kmh），并非尚未完成轮的结果。严格排除同值同模型角色的amt与peer__rel_category_1d两个已有输入；数值peer__hour与XGB分类hour角色不同，保留。相似但不完全相同的变量均保留。差集共44项，合并后74项。

只测一个联合候选而非自动逐项添加或多轮迭代；深度8原30项五prefix复用 `../xgb30_depth8_existing_add/` 经审计基线，新增联合候选五次严格前推拟合。每个外层块阈值仅用本候选此前prefix概率与标签选择；主比较相同2024Q4/2025Q1/2025Q2 pooled官方score，也对照depth5原30项及逐期FP/FN。原队友变量保留较早行同秒历史语义，与本方严格排除同秒的历史不同；分类词表仅在每个fit上建立。

原输入、来源、概率及源码hash冻结，成功折checkpoint。完成后独立复核候选集合、去重和原始特征hash、各折训练参数/native、ID、概率/词表、阈值及逐期/总分；仅开发结果，不代表公开或独立盲测。不读取官方test、不预测、不提交、不改变类别权重或额外参数、不覆盖已有基线。
