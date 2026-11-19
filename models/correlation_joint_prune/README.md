# 高相关与近常数变量联合精简

用户要求中断全部单删，直接删除每个高相关pair一端及近常数列观察整体效果。current_feature_audit单删已暂停，成功折不删除，不自动恢复。

依据冻结EDA，以|Pearson|>=.97或|Spearman|>=.98定义高相关边；主导值>=99.9%定义近常数（实际只有has_customer_history）。保留raw amt、直接交易频次、amount_to_past_mean、近期金额差额，去除替代列。所有高相关边都至少去除一端，覆盖QA通过，具体理由见protocol。

- CB40→34：删distinct_merchants_1h、personal_nmerch_24h、seconds_same_category、amount_excess_category、amount_to_shrunk_category_mean、has_customer_history。
- XGB41→34：删peer__rel_state_1d、personal_nmerch_24h、seconds_same_category、amount_excess_personal、amount_excess_category、amount_to_shrunk_category_mean、has_customer_history。

gap_seconds与seconds_same_category仅秩相关很高、Pearson很低，语义不完全重复；金额派生和冷启动指示可能有预测价值。这是有意的联合精简实验，不预设能提分，不把VIF当树模型的线性假设。

只测试两套联合配置，共12新拟合，原CB40/7/600和XGB41/5/1200同参数基线复用，六块OOF/tie-safe阈值规则保持，4线程每模型/6进程。单个变量的影响不在本实验隔离；若下降不能立即归因某一列。全部完成后结果/逐块增益/混淆矩阵/计时统一汇总。无自动继续单删、额外组合、变量、权重、调参、test预测/上传查分/push/封存。
