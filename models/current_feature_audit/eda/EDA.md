# 当前已提交模型：简要特征审计

仅使用1402996笔已标注训练数据。质量统计使用全部行；相关性、VIF和跨月中位数使用固定seed7406的200000行样本。分类列不强行当连续值计算VIF。无official test。

树模型不会像无正则线性回归那样因共线性直接失去可识别性；但相关列可能增加冗余、分散重要性或增加筛选不稳定。相关性/VIF只是线索，不能代替单删score检验。

## catboost：40项

精确重复组：[]；无穷值：0。

|特征|缺失率|最常见值占比|不同值数|
|---|---:|---:|---:|
|seconds_same_category|1.000%|1.000%|154329|
|mean_7d_to_past_mean|0.092%|0.998%|1387640|
|category_mean_to_recent_mean|0.092%|0.788%|1388326|
|amount_to_mean_7d|0.092%|0.092%|1401676|
|amount_excess_recent7d|0.092%|0.092%|1398680|
|category_mean_to_personal_mean|0.078%|2.622%|1277718|
|supported_category_amount_deviation|0.078%|0.922%|1388962|
|personal_night_share|0.078%|0.920%|186351|

|相关变量对|Pearson|Spearman|
|---|---:|---:|
|count_1h / distinct_merchants_1h|0.9979844794110871|0.9998523975838354|
|count_24h / personal_nmerch_24h|0.9886417730589141|0.9933615256429742|
|gap_seconds / seconds_same_category|0.06284200662712036|0.9871809993239107|
|amt / amount_excess_category|0.9816783043963581|0.8485962918761364|
|amount_to_past_mean / amount_to_shrunk_category_mean|0.9710631168606189|0.9775565145217667|
|amt / amount_to_past_mean|0.9530855872240571|0.9756862431052797|
|amount_excess_recent7d / amount_excess_category|0.9743532072008669|0.8870604201203377|
|amt / logamt_vs_global_category_7d|0.43481699198557267|0.9639598537238363|
|amt / amount_excess_recent7d|0.9638787401196701|0.8042922744869458|
|amount_to_shrunk_category_mean / supported_category_amount_deviation|0.9370348753174014|0.9636048747104939|
|amount_to_past_mean / personal_amt_rank|0.37851991635711596|0.9599411775497654|
|amount_to_mean_7d / amount_to_shrunk_category_mean|0.9218821959181073|0.9597746676360408|

VIF最高项（中位数填补后的数值列诊断，不是线性模型假设或删除建议）：
- amount_excess_category: 836.4
- amt: 669.7
- amount_excess_recent7d: 396.5
- distinct_merchants_1h: 250.7
- count_1h: 250.6
- amount_to_shrunk_category_mean: 56.5
- personal_nmerch_24h: 46.2
- count_24h: 46.0

跨月中位数跨度/global IQR较大的列（描述性漂移，不代表无效）：
- amt_over_personal_max: 3.72
- hour_unusualness: 1.82
- personal_max_prior: 1.70
- personal_std_prior: 1.60
- global_category_logmean_7d: 1.55

## xgboost：41项

精确重复组：[]；无穷值：0。

|特征|缺失率|最常见值占比|不同值数|
|---|---:|---:|---:|
|seconds_same_category|1.000%|1.000%|154329|
|mean_7d_to_past_mean|0.092%|0.998%|1387640|
|category_mean_to_recent_mean|0.092%|0.788%|1388326|
|amount_to_mean_7d|0.092%|0.092%|1401676|
|amount_excess_recent7d|0.092%|0.092%|1398680|
|category_past_share|0.078%|7.932%|255612|
|personal_night_share|0.078%|0.920%|186351|
|personal_amt_rank|0.078%|0.579%|537491|

|相关变量对|Pearson|Spearman|
|---|---:|---:|
|global_state_share_1d / peer__rel_state_1d|0.9999999225335789|0.9999997603831146|
|count_24h / personal_nmerch_24h|0.9886417730589141|0.9933615256429742|
|amt / amount_excess_personal|0.991117156241534|0.883720517785222|
|amount_excess_personal / amount_excess_category|0.9888133676446101|0.9164345397138288|
|gap_seconds / seconds_same_category|0.06284200662712036|0.9871809993239107|
|amt / amount_excess_category|0.9816783043963581|0.8485962918761364|
|amount_to_past_mean / amount_to_shrunk_category_mean|0.9710631168606189|0.9775565145217667|
|amt / amount_to_past_mean|0.9530855872240571|0.9756862431052797|
|amount_excess_recent7d / amount_excess_category|0.9743532072008669|0.8870604201203377|
|amount_excess_personal / amount_excess_recent7d|0.9704433811813065|0.8550165003340156|
|amt / logamt_vs_global_category_7d|0.43481699198557267|0.9639598537238363|
|amt / amount_excess_recent7d|0.9638787401196701|0.8042922744869458|

VIF最高项（中位数填补后的数值列诊断，不是线性模型假设或删除建议）：
- peer__rel_state_1d: 6455357.0
- global_state_share_1d: 6455356.4
- amount_excess_personal: 2804.5
- amt: 2449.7
- amount_excess_recent7d: 350.5
- amount_excess_category: 73.9
- count_24h: 47.5
- personal_nmerch_24h: 45.9

跨月中位数跨度/global IQR较大的列（描述性漂移，不代表无效）：
- category_past_share: 8.39
- amt_over_personal_max: 3.72
- peer__lcnt_category_7d: 1.63
- personal_std_prior: 1.60
- past_count: 1.58

所有分布、每月中位数、标签分组缺失率与缺失模式见results.json。个人历史冷启动缺失与接近常数的has_customer_history可能带信息，不能当数据坏掉直接删。金额派生比值的非线性依赖也不一定被Pearson/VIF捕捉。本轮随后对全部当前输入做固定参数单删，不按EDA隐性过滤。
