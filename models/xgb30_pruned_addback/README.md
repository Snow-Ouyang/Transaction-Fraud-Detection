# XGBoost30：历史联合精简7项独立加回

用户记忆对应models/correlation_joint_prune：原XGBoost41→34，共7删除项，而非40→36：peer__rel_state_1d、personal_nmerch_24h、seconds_same_category、amount_excess_personal、amount_excess_category、amount_to_shrunk_category_mean、has_customer_history。其中has_customer_history在原全训练>=99.9%同值，其余来自高Pearson/Spearman或近重复州频率；不能据此断定无增量。

使用当前公开生产最佳XGB30/local260755/public150945用户报告，full-history/d5/800/LR.05/lambda10/child1/seed7406/scale_pos_weight1，未采用recent12仅+5数值对照。7项均不在当前30中，每项独立单加成31项，7x5=35新增拟合，基线5prefix精确复用。当前strict-forward外层2024Q4/2025Q1/2025Q2，每个候选只用此前prefix1..k-1预测标签选tie-safe阈值，按pooled官方score排序。

复用现有5列（CatBoost40重建后原NPY哈希一致）；仅本目录重建personal绝对金额偏离=amt−past_mean_amt与peer州频率=(此前同州1d笔数+.5)/(此前所有1d笔数+1)，全部7列SHA256与原删除文件完全相同。peer保留原历史行顺序允许同秒先前行，个人历史严格整秒排除；不改变原公式。独立peer真实点/同秒/5000前缀及白名单拒绝标签QA通过，不读officialtest。

CatBoost循环照常不改不暂停；本轮单worker×4线程降低并发争用，纯fit计时单列，和旧负载速度比较不是独占基准。成功fit检查点/锁防重，全部35结束统一读score，独立audit_results重算8组阈值/metrics/fit词表/native/ID/schema/prob/sourcehash。

只做独立加回，不联合叠加、不自动改生产、无HPO/类别权重/新公式/test/预测/Kaggle/查分/push/原生封存。完整QA后按磁盘偏好保留最佳候选及基线原紧凑概率、代码/MD/小JSON/历史QA，非最佳逐行预测清理并记录hash；不删除CatBoost共享依赖或改旧manifest。这里是反复筛选本地开发，并非新盲测或网站保证。
