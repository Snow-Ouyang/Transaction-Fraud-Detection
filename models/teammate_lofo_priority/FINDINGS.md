# 优先单删与此前单删合并排名

原模型50项基线score 492070；已测试 31 项，各自独立删除。

|排名|变量|score变化|
|---:|---|---:|
|1|rel_merchant_1d|+380|
|2|amt_ratio_prior|+230|
|3|amt_vs_cat_7d|+75|
|4|rel_category_7d|-215|
|5|speed_kmh|-430|
|6|log_amt|-670|
|7|amt|-725|
|8|cnt_1h|-780|
|9|new_merchant|-780|
|10|dist_prev_merch|-810|
|11|lcnt_merchant_1d|-890|
|12|rel_category_1d|-1320|
|13|cnt_24h|-1370|
|14|rel_state_7d|-1530|
|15|lcnt_merchant_7d|-1550|
|16|rel_state_1d|-1550|
|17|secs_since_prev|-1565|
|18|lcnt_category_1d|-1650|
|19|rel_hour_1d|-1710|
|20|dow|-1725|
|21|dist_home_merch|-1915|
|22|lcnt_category_7d|-2030|
|23|new_category|-2060|
|24|lcnt_hour_1d|-2140|
|25|mean_amt_prior|-2240|
|26|is_weekend|-2355|
|27|rel_merchant_7d|-2370|
|28|nmerch_24h|-2605|
|29|category|-2680|
|30|sum_24h|-3140|
|31|hour|-4450|

仅筛中且此前未测的4项补测；未测变量不能判定无效。六块OOF反复用于阈值和变量选择，不是独立盲测或网站分数。
