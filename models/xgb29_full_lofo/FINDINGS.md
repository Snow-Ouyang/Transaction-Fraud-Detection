# Single-drop ranking

Baseline inputs: 29; score 260200. Loss=baseline minus drop score; negative improves. Fixed parameters and strict-forward evaluation.

|Rank|Removed|Loss|Score|Period losses|FP delta|FN delta|
|---:|---|---:|---:|---|---:|---:|
|1|gap_seconds|-80|260280|[-45, -100, 65]|+44|-2|
|2|home_merchant_km|-50|260250|[-35, -10, -5]|-10|+0|
|3|past_count|-45|260245|[75, -130, 10]|+21|-1|
|4|personal_std_prior|-25|260225|[20, -35, -10]|-5|+0|
|5|personal_sum_24h|-20|260220|[150, -240, 70]|+56|-2|
|6|hour_activity_acceleration|+5|260195|[55, -45, -5]|-29|+1|
|7|mean_7d_to_past_mean|+40|260160|[95, -20, -35]|-22|+1|
|8|personal_amt_z|+85|260115|[40, 30, 15]|+17|+0|
|9|amount_excess_recent7d|+115|260085|[85, 15, 15]|+23|+0|
|10|amount_to_mean_7d|+170|260030|[225, -125, 70]|+34|+0|
|11|personal_ncat_24h|+180|260020|[250, -100, 30]|+36|+0|
|12|hour_sin|+190|260010|[110, 15, 65]|+38|+0|
|13|category_past_share|+220|259980|[135, 45, 40]|+44|+0|
|14|global_state_share_1d|+260|259940|[255, -10, 15]|+52|+0|
|15|count_24h|+280|259920|[230, -75, 125]|+86|-1|
|16|previous_merchant_km|+285|259915|[170, 45, 70]|+57|+0|
|17|amt_over_personal_max|+295|259905|[210, -55, 140]|+89|-1|
|18|hour|+370|259830|[205, 20, 145]|+134|-2|
|19|nf_last5_mean_regime|+375|259825|[160, 90, 125]|+105|-1|
|20|hour_cos|+380|259820|[230, 25, 125]|+76|+0|
|21|merchant_speed_kmh|+390|259810|[415, -5, -20]|+48|+1|
|22|personal_night_share|+425|259775|[265, 45, 115]|+55|+1|
|23|logamt_vs_global_category_7d|+450|259750|[180, 175, 95]|+60|+1|
|24|category_history_count|+515|259685|[430, -35, 120]|+133|-1|
|25|merchant|+615|259585|[155, 370, 90]|-57|+6|
|26|amt|+895|259305|[335, 265, 295]|-1|+6|
|27|nf_seq_previous_amount_z|+915|259285|[540, 140, 235]|+93|+3|
|28|nf_seq_last5_category_diversity|+3635|256565|[1840, 1635, 160]|+157|+19|
|29|peer__rel_category_1d|+5005|255195|[2625, 1455, 925]|-49|+35|

FP/FN变化=删后−基线。这里只是当前组合的条件贡献/冗余线索，不证明噪音或全局最精简，不机械合并删除。历史月份反复选择，本地结果非网站成绩，公开35项150005保持。未测试其他变量、自动新增组合或预测/提交/查分/push/HPO/权重封存。
