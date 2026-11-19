# 当前公开最佳35项：完整单删排名

基线score260195。按score下降=基线−删除后score从小到大排列，负值表示删后提分。每行独立删除一项，不累积；原参数和前推评价保持。

|排名|删除变量|score下降|删除后score|三个时期下降|FP变化|FN变化|复用|
|---:|---|---:|---:|---|---:|---:|---|
|1|amount_to_past_mean|-5|260200|[-20, 25, -10]|-1|+0|False|
|2|hour_sin|+75|260120|[100, -15, -10]|-15|+1|False|
|3|gap_recent_activity_scale|+90|260105|[-15, 125, -20]|-12|+1|False|
|4|global_state_share_1d|+105|260090|[20, 95, -10]|-9|+1|False|
|5|weekday|+120|260075|[20, 130, -30]|-36|+2|False|
|6|merchant_speed_kmh|+135|260060|[195, -35, -25]|-33|+2|False|
|7|personal_amt_z|+165|260030|[85, 120, -40]|-27|+2|False|
|8|logamt_vs_global_category_7d|+185|260010|[-15, 260, -60]|-23|+2|False|
|9|count_1h|+215|259980|[200, 15, 0]|+13|+1|False|
|10|home_merchant_km|+265|259930|[280, -15, 0]|-7|+2|False|
|11|hour_activity_acceleration|+270|259925|[250, 20, 0]|-6|+2|False|
|12|gap_seconds|+285|259910|[70, 225, -10]|-63|+4|False|
|13|past_mean_amt|+300|259895|[305, 60, -65]|+90|-1|False|
|14|amount_to_mean_7d|+315|259880|[105, 245, -35]|-57|+4|False|
|15|amount_excess_recent7d|+330|259865|[235, 55, 40]|+36|+1|False|
|16|hour_cos|+345|259850|[290, 105, -50]|-51|+4|False|
|17|category_mean_to_recent_mean|+370|259825|[160, 270, -60]|-46|+4|False|
|18|merchant|+375|259820|[200, 245, -70]|-75|+5|False|
|19|personal_ncat_24h|+380|259815|[190, 220, -30]|-44|+4|False|
|20|previous_merchant_km|+390|259805|[205, 165, 20]|+18|+2|False|
|21|personal_std_prior|+410|259785|[140, 175, 95]|+52|+1|False|
|22|nf_seq_previous_amount_z|+435|259760|[145, 215, 75]|-63|+5|True|
|23|past_count|+440|259755|[255, 260, -75]|-2|+3|False|
|24|nf_last5_mean_regime|+505|259690|[370, 125, 10]|-19|+4|True|
|25|amt_over_personal_max|+525|259670|[395, 135, -5]|-45|+5|False|
|26|mean_7d_to_past_mean|+650|259545|[445, 100, 105]|+100|+1|False|
|27|category_past_share|+655|259540|[535, 150, -30]|+131|+0|False|
|28|count_24h|+755|259440|[525, 270, -40]|-29|+6|False|
|29|category_history_count|+845|259350|[660, 165, 20]|+19|+5|False|
|30|personal_sum_24h|+905|259290|[965, -5, -55]|+151|+1|False|
|31|personal_night_share|+1000|259195|[450, 490, 60]|-40|+8|False|
|32|amt|+1010|259185|[750, 310, -50]|+22|+6|False|
|33|hour|+1080|259115|[490, 390, 200]|+216|+0|False|
|34|nf_seq_last5_category_diversity|+3905|256290|[1870, 1665, 370]|+151|+21|False|
|35|peer__rel_category_1d|+6090|254105|[2225, 2865, 1000]|-102|+44|False|

FP/FN变化为删后减基线，正数表示增加。条件loss=150×FN变化+5×FP变化。删除后提分、近零或小损失可作噪音/冗余线索；不能认定变量无信息，也不能机械合并删除。辅助指标不作隐藏否决，完整AP/AUC/logloss等见results.json。

所有35项完整比较，源/参数/概率/ID/schema/hash及阈值复核。两个成功单删分支10fold精确复用，其余165新拟合；公开35项150005不变。历史月份反复使用，不是独立泛化验证，无新官方test预测、Kaggle提交/查分、push、HPO、权重或封存。

## 最终验收（2026-10-25 America/New_York）

35个独立单删全部完成，165新fit+10精确复用fit，另5baseline复用；audit_completion.py重新复核全部175候选fit以及35项阈值/完整指标、输入顺序、原生参数、概率/ID/schema/source哈希与loss分解，全部通过。

唯一删后提分amount_to_past_mean，260195→260200(+5)，仅少1个FP/FN不变，幅度极小。接下来删除损失小的hour_sin75、gap_recent_activity_scale90、global_state_share_1d105、weekday120、merchant_speed_kmh135、personal_amt_z165、logamt_vs_global_category_7d185。可作下一步低贡献/替代性线索，不直接标记噪音。

用户先前关注的nf_seq_previous_amount_z删除loss435，排22/35；nf_last5_mean_regime删除loss505，排24/35。两项删除均三个时期降分，并非最低贡献一批。损失最大peer__rel_category_1d6090（FN+44/FP−102，三期均降），nf_seq_last5_category_diversity3905（FN+21/FP+151，三期均降）。低删除贡献意味着当前其他输入可替代其部分信息，不证明原变量无预测信息；不机械合并小loss项。

公开35项150005保持，局部5分提分不自动推广模型。未新预测/提交/查分/push/调参/权重或封存；此前三份小增益预测按用户转向暂停在最终fit之前，不恢复。
