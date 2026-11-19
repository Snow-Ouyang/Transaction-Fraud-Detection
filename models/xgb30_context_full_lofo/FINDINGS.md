# Single-drop ranking

Baseline inputs: 30; score 260755. Loss=baseline minus drop score; negative improves. Fixed parameters and strict-forward evaluation.

|Rank|Removed|Loss|Score|Period losses|FP delta|FN delta|
|---:|---|---:|---:|---|---:|---:|
|1|personal_std_prior|+340|260415|[115, 180, 45]|+38|+1|
|2|bc3_category_past_share_transition_context_z|+370|260385|[140, 180, 50]|+14|+2|
|3|hour_activity_acceleration|+385|260370|[135, 190, 60]|+47|+1|
|4|nf_last5_mean_regime|+425|260330|[230, 260, -65]|+85|+0|
|5|personal_ncat_24h|+425|260330|[270, 65, 90]|+55|+1|
|6|global_state_share_1d|+485|260270|[430, 50, 5]|+37|+2|
|7|personal_sum_24h|+490|260265|[215, 45, 230]|+68|+1|
|8|gap_recent_activity_scale|+500|260255|[305, 75, 120]|+100|+0|
|9|home_merchant_km|+510|260245|[310, 100, 100]|+102|+0|
|10|previous_merchant_km|+570|260185|[100, 420, 50]|-6|+4|
|11|hour_sin|+610|260145|[370, 130, 110]|+122|+0|
|12|category_past_share|+615|260140|[420, 110, 85]|+93|+1|
|13|count_24h|+615|260140|[395, 175, 45]|+33|+3|
|14|logamt_vs_global_category_7d|+615|260140|[375, 110, 130]|+123|+0|
|15|personal_night_share|+615|260140|[295, 205, 115]|+63|+2|
|16|category_history_count|+655|260100|[520, 100, 35]|+101|+1|
|17|gap_seconds|+740|260015|[200, 430, 110]|-2|+5|
|18|amount_to_mean_7d|+760|259995|[495, 115, 150]|+152|+0|
|19|amount_excess_recent7d|+790|259965|[515, 195, 80]|+98|+2|
|20|mean_7d_to_past_mean|+800|259955|[335, 255, 210]|+10|+5|
|21|merchant|+845|259910|[250, 435, 160]|-11|+6|
|22|hour_cos|+850|259905|[485, 350, 15]|+80|+3|
|23|past_count|+860|259895|[310, 410, 140]|+52|+4|
|24|merchant_speed_kmh|+930|259825|[660, 215, 55]|+156|+1|
|25|amt_over_personal_max|+935|259820|[645, 215, 75]|+157|+1|
|26|amt|+1090|259665|[600, 380, 110]|+98|+4|
|27|nf_seq_previous_amount_z|+1180|259575|[550, 465, 165]|+56|+6|
|28|hour|+1200|259555|[635, 535, 30]|+180|+2|
|29|nf_seq_last5_category_diversity|+3155|257600|[1440, 1575, 140]|+211|+14|
|30|peer__rel_category_1d|+5225|255530|[1860, 2645, 720]|-35|+36|

FP/FN变化=删后−基线。这里只是当前组合的条件贡献/冗余线索，不证明噪音或全局最精简，不机械合并删除。历史月份反复选择，本地结果非网站成绩，当前30项公开150945为用户报告，本轮只比较本地score。未测试其他变量、自动新增组合或预测/提交/查分/push/HPO/权重封存。


## 验收结论

30项全部单删均降分，最小损失personal_std_prior340（+38FP/+1FN），不支持本轮继续按单删提分。merchant_speed_kmh删除损失930，等价于加回+930，三期[660,215,55]，加回减少156FP/1FN；不同于旧34项的独立删除+70结果，当前组合条件贡献已改变。新增bc3背景删除损失370，仍通过此前>=200保留条件。当前30项public150945与报告榜首差5520；本地排名不能换算为公开提升。保持原生产模型，不自动联合删除或生成提交。
