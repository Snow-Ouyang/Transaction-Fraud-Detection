# 特征覆盖与公式审计

现有32项与历史所有列的公式来源：models/catboost_progression/features.py、models/behavior_context/features.py、models/selected_feature_engineering/feature_definitions.py、models/new_context/features.py；历史人口交叉见models/unused_cross。新列不恢复原始category或identity作为模型输入。

新方向为个人场景条件金额与频次、近期N笔序列、多尺度异常、商户场景金额、地理习惯。它们与旧均值/频次共享原始信息，但条件分组、参考窗口或相邻事件不同；不声称每个数值变换都带来独立信息。完全相等的float32列与旧数值列/新列去重，常数排除，高相关不直接排除。

所有历史只看严格早于当前秒的无标签事件；fit分类词表仅拟合期建立。个人hour分6小时段、weekday为0..6、weekend为weekday>=5、地理cell为0.5度网格。条件均值以5笔个人全历史一二阶矩收缩。z均为(当前金额-均值)/(标准差+1)。logratio为log1p当前金额减log1p参考均值。窗口[当前时刻-window,当前时刻)，标准差为总体标准差。

个人窗口额外公式：sum_daily_relative=窗口金额/(个人累计金额/max(历史跨度天数,1)+1)；count_rate_relative=(窗口次数+.5)/(历史日均次数*窗口天数+.5)；mean_regime=log1p窗口均值-log1p个人均值。lastK的gap_relative=当前交易间隔/(此前K笔跨度/max(K实际笔数-1,1)+1)。global rate7_vs23=log((7日次数+.5)/(前23日次数*7/23+.5))。序列前一秒金额使用该秒全笔均值/标准差。个人地理centroid为历史商户经纬度均值，dispersion=111.2*sqrt(lat_std²+(long_std*cos(mean_lat))²)。

|特征|家族|参数|
|---|---|---|
|nf_person_band_logcount|context|{"context": "person_band", "metric": "logcount", "keys": ["customer_key", "band"]}|
|nf_person_band_shrunk_logratio|context|{"context": "person_band", "metric": "shrunk_logratio", "keys": ["customer_key", "band"]}|
|nf_person_band_shrunk_z|context|{"context": "person_band", "metric": "shrunk_z", "keys": ["customer_key", "band"]}|
|nf_person_band_log_recency|context|{"context": "person_band", "metric": "log_recency", "keys": ["customer_key", "band"]}|
|nf_person_band_logcount7|context|{"context": "person_band", "metric": "logcount7", "keys": ["customer_key", "band"]}|
|nf_person_band_share7|context|{"context": "person_band", "metric": "share7", "keys": ["customer_key", "band"]}|
|nf_person_band_shrunk_logratio7|context|{"context": "person_band", "metric": "shrunk_logratio7", "keys": ["customer_key", "band"]}|
|nf_person_weekday_logcount|context|{"context": "person_weekday", "metric": "logcount", "keys": ["customer_key", "weekday"]}|
|nf_person_weekday_shrunk_logratio|context|{"context": "person_weekday", "metric": "shrunk_logratio", "keys": ["customer_key", "weekday"]}|
|nf_person_weekday_shrunk_z|context|{"context": "person_weekday", "metric": "shrunk_z", "keys": ["customer_key", "weekday"]}|
|nf_person_weekday_log_recency|context|{"context": "person_weekday", "metric": "log_recency", "keys": ["customer_key", "weekday"]}|
|nf_person_weekday_logcount7|context|{"context": "person_weekday", "metric": "logcount7", "keys": ["customer_key", "weekday"]}|
|nf_person_weekday_share7|context|{"context": "person_weekday", "metric": "share7", "keys": ["customer_key", "weekday"]}|
|nf_person_weekday_shrunk_logratio7|context|{"context": "person_weekday", "metric": "shrunk_logratio7", "keys": ["customer_key", "weekday"]}|
|nf_person_weekend_logcount|context|{"context": "person_weekend", "metric": "logcount", "keys": ["customer_key", "weekend"]}|
|nf_person_weekend_shrunk_logratio|context|{"context": "person_weekend", "metric": "shrunk_logratio", "keys": ["customer_key", "weekend"]}|
|nf_person_weekend_shrunk_z|context|{"context": "person_weekend", "metric": "shrunk_z", "keys": ["customer_key", "weekend"]}|
|nf_person_weekend_log_recency|context|{"context": "person_weekend", "metric": "log_recency", "keys": ["customer_key", "weekend"]}|
|nf_person_weekend_logcount7|context|{"context": "person_weekend", "metric": "logcount7", "keys": ["customer_key", "weekend"]}|
|nf_person_weekend_share7|context|{"context": "person_weekend", "metric": "share7", "keys": ["customer_key", "weekend"]}|
|nf_person_weekend_shrunk_logratio7|context|{"context": "person_weekend", "metric": "shrunk_logratio7", "keys": ["customer_key", "weekend"]}|
|nf_person_merchant_logcount|context|{"context": "person_merchant", "metric": "logcount", "keys": ["customer_key", "merchant"]}|
|nf_person_merchant_shrunk_logratio|context|{"context": "person_merchant", "metric": "shrunk_logratio", "keys": ["customer_key", "merchant"]}|
|nf_person_merchant_shrunk_z|context|{"context": "person_merchant", "metric": "shrunk_z", "keys": ["customer_key", "merchant"]}|
|nf_person_merchant_log_recency|context|{"context": "person_merchant", "metric": "log_recency", "keys": ["customer_key", "merchant"]}|
|nf_person_merchant_logcount7|context|{"context": "person_merchant", "metric": "logcount7", "keys": ["customer_key", "merchant"]}|
|nf_person_merchant_share7|context|{"context": "person_merchant", "metric": "share7", "keys": ["customer_key", "merchant"]}|
|nf_person_merchant_shrunk_logratio7|context|{"context": "person_merchant", "metric": "shrunk_logratio7", "keys": ["customer_key", "merchant"]}|
|nf_person_cat_band_logcount|context|{"context": "person_cat_band", "metric": "logcount", "keys": ["customer_key", "category", "band"]}|
|nf_person_cat_band_shrunk_logratio|context|{"context": "person_cat_band", "metric": "shrunk_logratio", "keys": ["customer_key", "category", "band"]}|
|nf_person_cat_band_shrunk_z|context|{"context": "person_cat_band", "metric": "shrunk_z", "keys": ["customer_key", "category", "band"]}|
|nf_person_cat_band_log_recency|context|{"context": "person_cat_band", "metric": "log_recency", "keys": ["customer_key", "category", "band"]}|
|nf_person_cat_band_logcount7|context|{"context": "person_cat_band", "metric": "logcount7", "keys": ["customer_key", "category", "band"]}|
|nf_person_cat_band_share7|context|{"context": "person_cat_band", "metric": "share7", "keys": ["customer_key", "category", "band"]}|
|nf_person_cat_band_shrunk_logratio7|context|{"context": "person_cat_band", "metric": "shrunk_logratio7", "keys": ["customer_key", "category", "band"]}|
|nf_person_cat_weekend_logcount|context|{"context": "person_cat_weekend", "metric": "logcount", "keys": ["customer_key", "category", "weekend"]}|
|nf_person_cat_weekend_shrunk_logratio|context|{"context": "person_cat_weekend", "metric": "shrunk_logratio", "keys": ["customer_key", "category", "weekend"]}|
|nf_person_cat_weekend_shrunk_z|context|{"context": "person_cat_weekend", "metric": "shrunk_z", "keys": ["customer_key", "category", "weekend"]}|
|nf_person_cat_weekend_log_recency|context|{"context": "person_cat_weekend", "metric": "log_recency", "keys": ["customer_key", "category", "weekend"]}|
|nf_person_cat_weekend_logcount7|context|{"context": "person_cat_weekend", "metric": "logcount7", "keys": ["customer_key", "category", "weekend"]}|
|nf_person_cat_weekend_share7|context|{"context": "person_cat_weekend", "metric": "share7", "keys": ["customer_key", "category", "weekend"]}|
|nf_person_cat_weekend_shrunk_logratio7|context|{"context": "person_cat_weekend", "metric": "shrunk_logratio7", "keys": ["customer_key", "category", "weekend"]}|
|nf_person_cell_logcount|context|{"context": "person_cell", "metric": "logcount", "keys": ["customer_key", "cell"]}|
|nf_person_cell_shrunk_logratio|context|{"context": "person_cell", "metric": "shrunk_logratio", "keys": ["customer_key", "cell"]}|
|nf_person_cell_shrunk_z|context|{"context": "person_cell", "metric": "shrunk_z", "keys": ["customer_key", "cell"]}|
|nf_person_cell_log_recency|context|{"context": "person_cell", "metric": "log_recency", "keys": ["customer_key", "cell"]}|
|nf_person_cell_logcount7|context|{"context": "person_cell", "metric": "logcount7", "keys": ["customer_key", "cell"]}|
|nf_person_cell_share7|context|{"context": "person_cell", "metric": "share7", "keys": ["customer_key", "cell"]}|
|nf_person_cell_shrunk_logratio7|context|{"context": "person_cell", "metric": "shrunk_logratio7", "keys": ["customer_key", "cell"]}|
|nf_window_30m_logcount|window|{"seconds": 1800, "metric": "logcount"}|
|nf_window_30m_mean_logratio|window|{"seconds": 1800, "metric": "mean_logratio"}|
|nf_window_30m_z|window|{"seconds": 1800, "metric": "z"}|
|nf_window_30m_std_relative|window|{"seconds": 1800, "metric": "std_relative"}|
|nf_window_30m_sum_daily_relative|window|{"seconds": 1800, "metric": "sum_daily_relative"}|
|nf_window_30m_count_rate_relative|window|{"seconds": 1800, "metric": "count_rate_relative"}|
|nf_window_30m_mean_regime|window|{"seconds": 1800, "metric": "mean_regime"}|
|nf_window_3h_logcount|window|{"seconds": 10800, "metric": "logcount"}|
|nf_window_3h_mean_logratio|window|{"seconds": 10800, "metric": "mean_logratio"}|
|nf_window_3h_z|window|{"seconds": 10800, "metric": "z"}|
|nf_window_3h_std_relative|window|{"seconds": 10800, "metric": "std_relative"}|
|nf_window_3h_sum_daily_relative|window|{"seconds": 10800, "metric": "sum_daily_relative"}|
|nf_window_3h_count_rate_relative|window|{"seconds": 10800, "metric": "count_rate_relative"}|
|nf_window_3h_mean_regime|window|{"seconds": 10800, "metric": "mean_regime"}|
|nf_window_6h_logcount|window|{"seconds": 21600, "metric": "logcount"}|
|nf_window_6h_mean_logratio|window|{"seconds": 21600, "metric": "mean_logratio"}|
|nf_window_6h_z|window|{"seconds": 21600, "metric": "z"}|
|nf_window_6h_std_relative|window|{"seconds": 21600, "metric": "std_relative"}|
|nf_window_6h_sum_daily_relative|window|{"seconds": 21600, "metric": "sum_daily_relative"}|
|nf_window_6h_count_rate_relative|window|{"seconds": 21600, "metric": "count_rate_relative"}|
|nf_window_6h_mean_regime|window|{"seconds": 21600, "metric": "mean_regime"}|
|nf_window_3d_logcount|window|{"seconds": 259200, "metric": "logcount"}|
|nf_window_3d_mean_logratio|window|{"seconds": 259200, "metric": "mean_logratio"}|
|nf_window_3d_z|window|{"seconds": 259200, "metric": "z"}|
|nf_window_3d_std_relative|window|{"seconds": 259200, "metric": "std_relative"}|
|nf_window_3d_sum_daily_relative|window|{"seconds": 259200, "metric": "sum_daily_relative"}|
|nf_window_3d_count_rate_relative|window|{"seconds": 259200, "metric": "count_rate_relative"}|
|nf_window_3d_mean_regime|window|{"seconds": 259200, "metric": "mean_regime"}|
|nf_window_30d_logcount|window|{"seconds": 2592000, "metric": "logcount"}|
|nf_window_30d_mean_logratio|window|{"seconds": 2592000, "metric": "mean_logratio"}|
|nf_window_30d_z|window|{"seconds": 2592000, "metric": "z"}|
|nf_window_30d_std_relative|window|{"seconds": 2592000, "metric": "std_relative"}|
|nf_window_30d_sum_daily_relative|window|{"seconds": 2592000, "metric": "sum_daily_relative"}|
|nf_window_30d_count_rate_relative|window|{"seconds": 2592000, "metric": "count_rate_relative"}|
|nf_window_30d_mean_regime|window|{"seconds": 2592000, "metric": "mean_regime"}|
|nf_global_merchant_mean_logratio7|global|{"context": "merchant", "metric": "mean_logratio7", "keys": ["merchant"]}|
|nf_global_merchant_z7|global|{"context": "merchant", "metric": "z7", "keys": ["merchant"]}|
|nf_global_merchant_mean_logratio30|global|{"context": "merchant", "metric": "mean_logratio30", "keys": ["merchant"]}|
|nf_global_merchant_z30|global|{"context": "merchant", "metric": "z30", "keys": ["merchant"]}|
|nf_global_merchant_rate7_vs23|global|{"context": "merchant", "metric": "rate7_vs23", "keys": ["merchant"]}|
|nf_global_cat_band_mean_logratio7|global|{"context": "cat_band", "metric": "mean_logratio7", "keys": ["category", "band"]}|
|nf_global_cat_band_z7|global|{"context": "cat_band", "metric": "z7", "keys": ["category", "band"]}|
|nf_global_cat_band_mean_logratio30|global|{"context": "cat_band", "metric": "mean_logratio30", "keys": ["category", "band"]}|
|nf_global_cat_band_z30|global|{"context": "cat_band", "metric": "z30", "keys": ["category", "band"]}|
|nf_global_cat_band_rate7_vs23|global|{"context": "cat_band", "metric": "rate7_vs23", "keys": ["category", "band"]}|
|nf_global_merchant_band_mean_logratio7|global|{"context": "merchant_band", "metric": "mean_logratio7", "keys": ["merchant", "band"]}|
|nf_global_merchant_band_z7|global|{"context": "merchant_band", "metric": "z7", "keys": ["merchant", "band"]}|
|nf_global_merchant_band_mean_logratio30|global|{"context": "merchant_band", "metric": "mean_logratio30", "keys": ["merchant", "band"]}|
|nf_global_merchant_band_z30|global|{"context": "merchant_band", "metric": "z30", "keys": ["merchant", "band"]}|
|nf_global_merchant_band_rate7_vs23|global|{"context": "merchant_band", "metric": "rate7_vs23", "keys": ["merchant", "band"]}|
|nf_last3_mean_logratio|last|{"k": 3, "metric": "mean_logratio"}|
|nf_last5_mean_logratio|last|{"k": 5, "metric": "mean_logratio"}|
|nf_last10_mean_logratio|last|{"k": 10, "metric": "mean_logratio"}|
|nf_last20_mean_logratio|last|{"k": 20, "metric": "mean_logratio"}|
|nf_last3_z|last|{"k": 3, "metric": "z"}|
|nf_last5_z|last|{"k": 5, "metric": "z"}|
|nf_last10_z|last|{"k": 10, "metric": "z"}|
|nf_last20_z|last|{"k": 20, "metric": "z"}|
|nf_last3_cv|last|{"k": 3, "metric": "cv"}|
|nf_last5_cv|last|{"k": 5, "metric": "cv"}|
|nf_last10_cv|last|{"k": 10, "metric": "cv"}|
|nf_last20_cv|last|{"k": 20, "metric": "cv"}|
|nf_last3_max_ratio|last|{"k": 3, "metric": "max_ratio"}|
|nf_last5_max_ratio|last|{"k": 5, "metric": "max_ratio"}|
|nf_last10_max_ratio|last|{"k": 10, "metric": "max_ratio"}|
|nf_last20_max_ratio|last|{"k": 20, "metric": "max_ratio"}|
|nf_last3_range_relative|last|{"k": 3, "metric": "range_relative"}|
|nf_last5_range_relative|last|{"k": 5, "metric": "range_relative"}|
|nf_last10_range_relative|last|{"k": 10, "metric": "range_relative"}|
|nf_last20_range_relative|last|{"k": 20, "metric": "range_relative"}|
|nf_last3_mean_regime|last|{"k": 3, "metric": "mean_regime"}|
|nf_last5_mean_regime|last|{"k": 5, "metric": "mean_regime"}|
|nf_last10_mean_regime|last|{"k": 10, "metric": "mean_regime"}|
|nf_last20_mean_regime|last|{"k": 20, "metric": "mean_regime"}|
|nf_last3_gap_relative|last|{"k": 3, "metric": "gap_relative"}|
|nf_last5_gap_relative|last|{"k": 5, "metric": "gap_relative"}|
|nf_last10_gap_relative|last|{"k": 10, "metric": "gap_relative"}|
|nf_last20_gap_relative|last|{"k": 20, "metric": "gap_relative"}|
|nf_seq_previous_amount_logratio|sequence|{"metric": "previous_amount_logratio"}|
|nf_seq_previous_amount_z|sequence|{"metric": "previous_amount_z"}|
|nf_seq_previous_amount_trend|sequence|{"metric": "previous_amount_trend"}|
|nf_seq_previous_gap_acceleration|sequence|{"metric": "previous_gap_acceleration"}|
|nf_seq_category_changed|sequence|{"metric": "category_changed"}|
|nf_seq_merchant_changed|sequence|{"metric": "merchant_changed"}|
|nf_seq_last5_category_share|sequence|{"metric": "last5_category_share"}|
|nf_seq_last5_merchant_share|sequence|{"metric": "last5_merchant_share"}|
|nf_seq_last5_category_diversity|sequence|{"metric": "last5_category_diversity"}|
|nf_seq_last5_merchant_diversity|sequence|{"metric": "last5_merchant_diversity"}|
|nf_seq_last20_category_share|sequence|{"metric": "last20_category_share"}|
|nf_seq_last20_merchant_share|sequence|{"metric": "last20_merchant_share"}|
|nf_seq_last20_category_diversity|sequence|{"metric": "last20_category_diversity"}|
|nf_seq_last20_merchant_diversity|sequence|{"metric": "last20_merchant_diversity"}|
|nf_geo_home_distance_logratio|geo|{"metric": "home_distance_logratio"}|
|nf_geo_home_distance_z|geo|{"metric": "home_distance_z"}|
|nf_geo_centroid_distance|geo|{"metric": "centroid_distance"}|
|nf_geo_centroid_scaled_distance|geo|{"metric": "centroid_scaled_distance"}|
|nf_geo_centroid7_distance|geo|{"metric": "centroid7_distance"}|
|nf_geo_location_dispersion|geo|{"metric": "location_dispersion"}|

声明147项，保留147项，排除0项；逐项定义由冻结features.py及独立literal实现共同确定。字段支持稀疏/缺失是自然冷启动，不用未来补值。
