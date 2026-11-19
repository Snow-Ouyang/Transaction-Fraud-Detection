# 当前30项CatBoost全单删

使用此前CatBoost40参数搜索最高score设置depth8/800/LR.05/L2=30，保留has_time=True/Plain/SkipTest/seed7406/4线程/普通Logloss；本轮不另行调参，也不使用速度折中d7/600。参数最高分来源models/block_lightweight_fine/selected_models.json，历史40项OOF467730只说明原搜索范围，不给当前30项赋旧分。

当前输入严格等于XGBoost生产30项，来自models/xgb29_behavior_campaign/selected_model.json；所有列源/顺序冻结。当前XGBoost同输入/同验证260755作参考。新建CatBoost30五前缀基线+各单删五前缀，共155拟合，6进程x4线程。每个删项模型都独立重新拟合、只以更早prefix概率最大化score选阈值，再评估2024Q4/2025Q1/2025Q2，按基线score−删后score升序（负值为提分）排名。

分类词表仅fit行记录，CatBoost保留原字符串类别/未知类别原生处理；数值NaN为原生处理，不因删列重新构造其他变量。历史列保持既有严格过去与peer已记录语义，不改公式。参数/constructor/native/prob/ID/schema/哈希逐fit检查；成功折复用并锁防重复；全155完成统一读结果，pipeline随后独立audit_results.py重算31组阈值/指标。

只做全单删，不自动联合、逐步删、XGBoost修改、调参/加权/新特征/官方test/预测/提交/查分/push或封存。历史开发窗口反复筛选，结果不是盲测或网站保证。参数在当前30项不保证最优，输入由XGBoost选择也不代表CatBoost最佳输入。
