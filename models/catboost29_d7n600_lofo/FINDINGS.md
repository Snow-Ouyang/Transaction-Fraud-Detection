# CatBoost29：去merchant、d7/600，再全单删

固定d7/600/LR.05/L2=30/has_time=True/seed7406/未加权。29项基线score258010，FP218，FN29；同29项旧d8/800参考258130（FP164/FN30）。各drop只再删1项成为28项，每组自己用更早prefix概率选阈值。

|排名|再删除变量|score|损失（负数为提分）|三个时期增量|FP|FN|
|---:|---|---:|---:|---|---:|---:|
|1|personal_std_prior|259480|-1470|[330, 975, 165]|254|18|
|2|hour|259295|-1285|[-40, 1155, 170]|231|20|
|3|amount_to_mean_7d|258995|-985|[-140, 970, 155]|321|19|
|4|hour_sin|258955|-945|[-50, 905, 90]|359|18|
|5|global_state_share_1d|258905|-895|[-180, 955, 120]|279|21|
|6|personal_sum_24h|258710|-700|[-75, 620, 155]|258|23|
|7|bc3_category_past_share_transition_context_z|258700|-690|[-330, 900, 120]|230|24|
|8|home_merchant_km|258600|-590|[110, 445, 35]|220|25|
|9|mean_7d_to_past_mean|258410|-400|[-170, 110, 460]|228|26|
|10|hour_activity_acceleration|258340|-330|[-190, 270, 250]|182|28|
|11|amount_excess_recent7d|258300|-290|[65, 405, -180]|160|29|
|12|personal_ncat_24h|258295|-285|[35, 160, 90]|251|26|
|13|category_past_share|258200|-190|[-85, 405, -130]|240|27|
|14|gap_seconds|258115|-105|[-235, 140, 200]|197|29|
|15|count_24h|258090|-80|[45, -15, 50]|232|28|
|16|logamt_vs_global_category_7d|258060|-50|[-510, 770, -210]|238|28|
|17|gap_recent_activity_scale|257965|+45|[-345, 170, 130]|227|29|
|18|personal_night_share|257940|+70|[25, 10, -105]|202|30|
|19|amt|257890|+120|[-390, 45, 225]|242|29|
|20|merchant_speed_kmh|257700|+310|[-840, 500, 30]|160|33|
|21|past_count|257700|+310|[-385, -220, 295]|220|31|
|22|amt_over_personal_max|257580|+430|[-150, -95, -185]|184|33|
|23|nf_seq_previous_amount_z|257570|+440|[115, -115, -440]|186|33|
|24|category_history_count|257315|+695|[-440, 250, -505]|147|36|
|25|previous_merchant_km|257240|+770|[-320, -510, 60]|162|36|
|26|nf_last5_mean_regime|257165|+845|[-470, -680, 305]|207|35|
|27|hour_cos|254395|+3615|[-1030, -1785, -800]|101|57|
|28|nf_seq_last5_category_diversity|248865|+9145|[-2775, -3460, -2910]|187|91|
|29|peer__rel_category_1d|239950|+18060|[-8440, -7070, -2550]|50|155|

150新拟合含5基线+145单删，29个分支独立，不累计、不自动联合删除。所有阈值仅由更早prefix1..k−1选取，在共同2024Q4/2025Q1/2025Q2外层评估；pooled官方score主排序。记录AP/AUC/precision/recall/F1/FPR/logloss/Brier辅助指标。

变量由XGBoost多轮筛选而来，因此跨模型对比是固定输入诊断，不是各自最优管线的公平上限比较。已反复观察的开发数据不等于新盲测。本轮只测试指定CatBoost设置，原30 XGBoost生产/public150945保持；无官方test、预测、Kaggle、push、新HPO/权重/特征或封存。


## 验收恢复及清理边界

全部150次拟合已完成；删除hour后只剩数值变量，CatBoost native导出不含has_time和counter_calc_method。原验证直接取键抛KeyError，主进程在等待全部已提交任务退出后报错，进度计数停在5不代表其余没有训练。每份记录的actual_constructor仍明确has_time=True/SkipTest。

原run_experiment.py/manifest/失败日志保留未改。独立resume_metadata_only.py仅允许没有任何类别输入时用已保存constructor核实这两个被省略的类别处理参数，其余native/概率/ID/schema/hash仍逐条检查。第一次元数据恢复仅处理has_time，随后发现counter_calc_method同样省略，初次恢复脚本/日志保留在qa/metadata_recovery_initial。最终150份result哈希全部不变，0新增拟合，独立重算30候选全部阈值和指标通过。不是重新训练或修改模型参数。

依用户清理偏好，验收完成后删除140份非最佳分支scores.npz，保留29基线及最佳28项（删personal_std_prior）共10份成功前缀预测；全部代码/MD/参数/阈值/小JSON/schema/native记录和历史QA仍保留。清理清单、删除前hash/bytes、保留文件哈希在qa/post_cleanup_plan.json与post_cleanup.json。旧全量验证入口依赖已删除中间概率，不能再声称可直接全量重算，不自动重训或改旧manifest。

同29项纯fit平均：旧d8/800为236.29秒/前缀，本轮d7/600为88.91秒/前缀，观察减少约62.4%。属于不同批次并发负载下的观测，非严格独占性能基准；本轮29基线score258010，较旧258130少120。

本轮16项单删提分。最佳删personal_std_prior至28项259480（+1470，三期+330/+975/+165，FN29→18，FP218→254）；不机械联合其余正收益删项。原XGB30/public150945保持，尚无新网站结果。
