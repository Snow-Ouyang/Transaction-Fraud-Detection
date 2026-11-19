# 特征覆盖与公式审计

现有32项与历史所有列的公式来源：models/catboost_progression/features.py、models/behavior_context/features.py、models/selected_feature_engineering/feature_definitions.py、models/new_context/features.py；历史人口交叉见models/unused_cross。新列不恢复原始category或identity作为模型输入。

新方向为个人场景条件金额与频次、近期N笔序列、多尺度异常、商户场景金额、地理习惯。它们与旧均值/频次共享原始信息，但条件分组、参考窗口或相邻事件不同；不声称每个数值变换都带来独立信息。完全相等的float32列与旧数值列/新列去重，常数排除，高相关不直接排除。

所有历史只看严格早于当前秒的无标签事件；fit分类词表仅拟合期建立。个人hour分6小时段、weekday为0..6、weekend为weekday>=5、地理cell为0.5度网格。条件均值以5笔个人全历史一二阶矩收缩。z均为(当前金额-均值)/(标准差+1)。logratio为log1p当前金额减log1p参考均值。窗口[当前时刻-window,当前时刻)，标准差为总体标准差。

个人窗口额外公式：sum_daily_relative=窗口金额/(个人累计金额/max(历史跨度天数,1)+1)；count_rate_relative=(窗口次数+.5)/(历史日均次数*窗口天数+.5)；mean_regime=log1p窗口均值-log1p个人均值。lastK的gap_relative=当前交易间隔/(此前K笔跨度/max(K实际笔数-1,1)+1)。global rate7_vs23=log((7日次数+.5)/(前23日次数*7/23+.5))。序列前一秒金额使用该秒全笔均值/标准差。个人地理centroid为历史商户经纬度均值，dispersion=111.2*sqrt(lat_std²+(long_std*cos(mean_lat))²)。

|特征|家族|参数|
|---|---|---|
|n2_person_cat_weekday_logcount|conditional_new|{"keys": ["customer_key", "category", "weekday"], "metric": "logcount"}|
|n2_person_cat_weekday_shrunk_logratio|conditional_new|{"keys": ["customer_key", "category", "weekday"], "metric": "shrunk_logratio"}|
|n2_person_cat_weekday_shrunk_z|conditional_new|{"keys": ["customer_key", "category", "weekday"], "metric": "shrunk_z"}|
|n2_person_cat_weekday_log_recency|conditional_new|{"keys": ["customer_key", "category", "weekday"], "metric": "log_recency"}|
|n2_person_cat_weekday_logcount7|conditional_new|{"keys": ["customer_key", "category", "weekday"], "metric": "logcount7"}|
|n2_person_cat_weekday_share7|conditional_new|{"keys": ["customer_key", "category", "weekday"], "metric": "share7"}|
|n2_person_cat_weekday_shrunk_logratio7|conditional_new|{"keys": ["customer_key", "category", "weekday"], "metric": "shrunk_logratio7"}|
|n2_person_merchant_weekend_logcount|conditional_new|{"keys": ["customer_key", "merchant", "weekend"], "metric": "logcount"}|
|n2_person_merchant_weekend_shrunk_logratio|conditional_new|{"keys": ["customer_key", "merchant", "weekend"], "metric": "shrunk_logratio"}|
|n2_person_merchant_weekend_shrunk_z|conditional_new|{"keys": ["customer_key", "merchant", "weekend"], "metric": "shrunk_z"}|
|n2_person_merchant_weekend_log_recency|conditional_new|{"keys": ["customer_key", "merchant", "weekend"], "metric": "log_recency"}|
|n2_person_merchant_weekend_logcount7|conditional_new|{"keys": ["customer_key", "merchant", "weekend"], "metric": "logcount7"}|
|n2_person_merchant_weekend_share7|conditional_new|{"keys": ["customer_key", "merchant", "weekend"], "metric": "share7"}|
|n2_person_merchant_weekend_shrunk_logratio7|conditional_new|{"keys": ["customer_key", "merchant", "weekend"], "metric": "shrunk_logratio7"}|
|n2_global_cat_weekday_mean_logratio7|global_new|{"keys": ["category", "weekday"], "metric": "mean_logratio7"}|
|n2_global_cat_weekday_z7|global_new|{"keys": ["category", "weekday"], "metric": "z7"}|
|n2_global_cat_weekday_mean_logratio30|global_new|{"keys": ["category", "weekday"], "metric": "mean_logratio30"}|
|n2_global_cat_weekday_z30|global_new|{"keys": ["category", "weekday"], "metric": "z30"}|
|n2_global_cat_weekday_rate7_vs23|global_new|{"keys": ["category", "weekday"], "metric": "rate7_vs23"}|
|n2_global_cell_band_mean_logratio7|global_new|{"keys": ["cell", "band"], "metric": "mean_logratio7"}|
|n2_global_cell_band_z7|global_new|{"keys": ["cell", "band"], "metric": "z7"}|
|n2_global_cell_band_mean_logratio30|global_new|{"keys": ["cell", "band"], "metric": "mean_logratio30"}|
|n2_global_cell_band_z30|global_new|{"keys": ["cell", "band"], "metric": "z30"}|
|n2_global_cell_band_rate7_vs23|global_new|{"keys": ["cell", "band"], "metric": "rate7_vs23"}|
|n2_robust20_median_logratio|robust|{"k": 20, "metric": "median_logratio"}|
|n2_robust20_median_relative|robust|{"k": 20, "metric": "median_relative"}|
|n2_robust20_iqr_z|robust|{"k": 20, "metric": "iqr_z"}|
|n2_robust20_iqr_relative|robust|{"k": 20, "metric": "iqr_relative"}|
|n2_robust20_percentile|robust|{"k": 20, "metric": "percentile"}|
|n2_robust20_above_q90|robust|{"k": 20, "metric": "above_q90"}|
|n2_robust50_median_logratio|robust|{"k": 50, "metric": "median_logratio"}|
|n2_robust50_median_relative|robust|{"k": 50, "metric": "median_relative"}|
|n2_robust50_iqr_z|robust|{"k": 50, "metric": "iqr_z"}|
|n2_robust50_iqr_relative|robust|{"k": 50, "metric": "iqr_relative"}|
|n2_robust50_percentile|robust|{"k": 50, "metric": "percentile"}|
|n2_robust50_above_q90|robust|{"k": 50, "metric": "above_q90"}|
|n2_robust100_median_logratio|robust|{"k": 100, "metric": "median_logratio"}|
|n2_robust100_median_relative|robust|{"k": 100, "metric": "median_relative"}|
|n2_robust100_iqr_z|robust|{"k": 100, "metric": "iqr_z"}|
|n2_robust100_iqr_relative|robust|{"k": 100, "metric": "iqr_relative"}|
|n2_robust100_percentile|robust|{"k": 100, "metric": "percentile"}|
|n2_robust100_above_q90|robust|{"k": 100, "metric": "above_q90"}|
|n2_sequence_category_transition_surprise|transition|{"metric": "category_transition_surprise"}|
|n2_sequence_category_repeat_run|transition|{"metric": "category_repeat_run"}|
|n2_sequence_merchant_repeat_run|transition|{"metric": "merchant_repeat_run"}|
|n2_sequence_amount_up_run|transition|{"metric": "amount_up_run"}|
|n2_sequence_log_gap_vs_median20|transition|{"metric": "log_gap_vs_median20"}|

声明47项，保留47项，排除0项；逐项定义由冻结features.py及独立literal实现共同确定。字段支持稀疏/缺失是自然冷启动，不用未来补值。
