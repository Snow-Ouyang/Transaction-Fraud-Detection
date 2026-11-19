# Single-drop ranking

Baseline inputs: 30; score 260415. Loss=baseline minus drop score; negative improves. Fixed parameters and strict-forward evaluation.

|Rank|Removed|Loss|Score|Period losses|FP delta|FN delta|
|---:|---|---:|---:|---|---:|---:|
|1|personal_amt_z|+30|260385|[-110, 120, 20]|-24|+1|
|2|past_count|+105|260310|[5, 125, -25]|-9|+1|
|3|amount_to_mean_7d|+190|260225|[105, 35, 50]|+38|+0|
|4|personal_ncat_24h|+210|260205|[25, 170, 15]|+12|+1|
|5|gap_recent_activity_scale|+215|260200|[10, 190, 15]|+13|+1|
|6|merchant|+225|260190|[30, 235, -40]|-45|+3|
|7|mean_7d_to_past_mean|+310|260105|[90, 180, 40]|+2|+2|
|8|home_merchant_km|+335|260080|[195, 60, 80]|+67|+0|
|9|personal_sum_24h|+335|260080|[235, 50, 50]|+67|+0|
|10|amt_over_personal_max|+340|260075|[110, 190, 40]|+38|+1|
|11|count_24h|+425|259990|[195, 185, 45]|+55|+1|
|12|merchant_speed_kmh|+440|259975|[255, 85, 100]|+88|+0|
|13|hour_sin|+480|259935|[225, 135, 120]|+96|+0|
|14|nf_last5_mean_regime|+480|259935|[180, 205, 95]|+66|+1|
|15|gap_seconds|+505|259910|[340, 75, 90]|+101|+0|
|16|amount_excess_recent7d|+530|259885|[320, 115, 95]|+106|+0|
|17|hour_activity_acceleration|+540|259875|[220, 165, 155]|+138|-1|
|18|personal_std_prior|+565|259850|[205, 190, 170]|+83|+1|
|19|global_state_share_1d|+575|259840|[420, 150, 5]|+85|+1|
|20|hour_cos|+590|259825|[345, 130, 115]|+88|+1|
|21|category_past_share|+640|259775|[285, 235, 120]|+98|+1|
|22|previous_merchant_km|+670|259745|[295, 255, 120]|+104|+1|
|23|category_history_count|+675|259740|[385, 320, -30]|+105|+1|
|24|personal_night_share|+710|259705|[355, 300, 55]|-8|+5|
|25|hour|+780|259635|[420, 195, 165]|+156|+0|
|26|logamt_vs_global_category_7d|+790|259625|[405, 390, -5]|+98|+2|
|27|amt|+1210|259205|[695, 370, 145]|+122|+4|
|28|nf_seq_previous_amount_z|+1210|259205|[625, 340, 245]|+62|+6|
|29|nf_seq_last5_category_diversity|+3700|256715|[1665, 1835, 200]|+200|+18|
|30|peer__rel_category_1d|+4615|255800|[2065, 1635, 915]|+23|+30|

FP/FN变化=删后−基线。这里只是当前组合的条件贡献/冗余线索，不证明噪音或全局最精简，不机械合并删除。历史月份反复选择，本地结果非网站成绩，公开35项150005保持。未测试其他变量、自动新增组合或预测/提交/查分/push/HPO/权重封存。
