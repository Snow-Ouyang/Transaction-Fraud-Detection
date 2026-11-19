# XGBoost30：历史高相关/近常数删除项独立加回

来源原41→34联合精简删除7项，不是40→36。固定当前公开生产30/fullhistory/d5/800/LR.05/lambda10/child1/seed7406/classweight1，基线260755。没有采用recent12数值+5对照。每项独立加入同一个30基线，成为31项，35新fits+5基线复用。

|加回变量|score|增量|逐期增量|FP|FN|
|---|---:|---:|---|---:|---:|
|has_customer_history|260755|+0|[0, 0, 0]|239|10|
|amount_excess_personal|260600|-155|[-105, 0, -50]|270|10|
|peer__rel_state_1d|260450|-305|[-300, 10, -15]|240|12|
|amount_excess_category|260160|-595|[-410, -85, -100]|328|11|
|personal_nmerch_24h|260150|-605|[-385, -25, -195]|270|13|
|seconds_same_category|260025|-730|[-600, -195, 65]|325|12|
|amount_to_shrunk_category_mean|259990|-765|[-505, -125, -135]|362|11|

每候选独立用此前prefix1..k-1概率选阈值，评估共同2024Q4/2025Q1/2025Q2；pooled官方score主排序，记录AP/AUC/precision/recall/F1/FPR/logloss/Brier辅助。单项结果不能机械联合，也不把相关性或近常数当作无信息的证明。

只重建2列，5列共享CatBoost40复访原哈希一致重建缓存；新增2列原NPY哈希也完全一致。peer州频率保留原历史行顺序同秒语义，自有历史整秒排除不改。1worker×4线程减少对正在运行CB循环影响，不改变模型超参数。无CatBoost中断、原生权重封存、新特征、HPO、权重、officialtest、预测、Kaggle、push；score仍反复选择本地开发非网站。


最终结论：七项无正收益，保留30项260755。has_customer_history不仅score持平，5个prefix的完整预测概率也逐位相同（最大差0）；这支持其在当前配置下未增加预测信息，不能扩展为所有模型/未来数据永久无用。其余6项均负，无需机械联合加回。

完整35拟合及8组阈值/指标/native/ID/schema/fit-only词表/来源hash独立QA通过，原session79591退出0，无错误恢复或成功折重训。清理后删除本轮35份非最佳逐笔预测及2列自建未选中候选数组，共67.7MiB（准确字节见qa/post_cleanup.json）；外部基线5折及CatBoost共享5列保留且基线哈希不变。原源码/参数/阈值/小JSON/schema/native/历史QA与manifest字节不改。全量旧重放需要重建已主动删除的候选中间件，不称清理后还能直接全量验证。

清理清单、原hash及保留hash见qa/post_cleanup_plan.json。未生成新预测或Kaggle提交/查分，不修改CatBoost循环，原XGB30/public150945仍为用户报告公开最佳。
