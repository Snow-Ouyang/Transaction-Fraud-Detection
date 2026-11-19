# 新增35项输入消融：固定未加权参数

两模型各35项单删与4组删除，78分支/234次拟合。旧26/25项输入不动，始终相对完整CB61/XGB60对照。平均score/万笔为主；阈值只用此前校准。

近似持平：平均变化±5/万笔且每窗变化均±10/万笔内。这是实践容差，不是统计等效。稳定提分：平均>5/万笔且至少2/3窗提高。所有小幅正增益仍完整报告。单删/组删不是逐步删除，不能机械合并所有可删项。

## catboost

完整baseline平均3511.79/万笔，总分141320。

|类型|删除项/组|剩余输入|平均/万笔|增量/万笔|D1变化/万笔|D2变化/万笔|D3变化/万笔|总分增量|提分窗|近似持平|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
|group|global_frequency|41|3540.08|+28.30|+64.54|+5.21|+15.14|+1625|3/3|False|
|single|global_category_logmean_7d|60|3522.79|+11.00|+9.22|-20.43|+44.22|+315|2/3|False|
|single|personal_sum_24h|60|3515.40|+3.61|+32.61|-4.81|-16.96|+525|1/3|False|
|single|global_category_logcount_7d|60|3514.79|+3.00|+8.99|-1.20|+1.21|+195|2/3|True|
|single|previous_merchant_km|60|3512.27|+0.48|+14.39|+4.01|-16.96|+230|2/3|False|
|single|personal_nmerch_24h|60|3510.24|-1.55|+11.69|+0.00|-16.35|+125|1/3|False|
|single|global_job_share_7d|60|3510.03|-1.76|+8.10|+4.81|-18.17|+90|2/3|False|
|group|global_category_amount|59|3509.80|-1.99|+1.35|-17.63|+10.30|-105|2/3|False|
|single|global_merchant_share_7d|60|3508.55|-3.24|-10.12|-0.80|+1.21|-225|1/3|False|
|single|personal_max_prior|60|3506.83|-4.96|-0.67|-14.82|+0.61|-195|1/3|False|
|single|global_hour_logcount_1d|60|3506.51|-5.28|-13.04|-4.01|+1.21|-330|1/3|False|
|single|personal_amt_z|60|3504.83|-6.96|+8.54|-31.25|+1.82|-185|2/3|False|
|single|global_state_share_1d|60|3504.68|-7.11|-5.17|+0.80|-16.96|-245|1/3|False|
|single|global_merchant_share_1d|60|3504.65|-7.14|-5.40|-17.23|+1.21|-325|1/3|False|
|single|global_job_logcount_1d|60|3504.50|-7.29|-8.32|+2.80|-16.35|-285|1/3|False|
|single|global_category_share_1d|60|3503.68|-8.11|+13.27|-21.23|-16.35|-105|1/3|False|
|single|global_hour_logcount_7d|60|3502.74|-9.05|+20.01|-12.02|-35.13|+5|1/3|False|
|single|global_category_logcount_1d|60|3501.88|-9.91|+15.07|-28.44|-16.35|-155|1/3|False|
|single|global_merchant_logcount_1d|60|3500.87|-10.92|+2.02|-17.23|-17.57|-315|1/3|False|
|single|personal_amt_rank|60|3500.72|-11.06|+7.20|-24.04|-16.35|-275|1/3|False|
|single|global_hour_share_1d|60|3500.69|-11.10|-4.72|-11.62|-16.96|-390|0/3|False|
|group|geography|58|3500.45|-11.34|+5.17|-21.63|-17.57|-300|1/3|False|
|single|merchant_speed_kmh|60|3500.06|-11.73|+15.52|+2.00|-52.70|-65|2/3|False|
|single|global_state_logcount_1d|60|3498.26|-13.53|+0.00|-23.64|-16.96|-435|0/3|False|
|single|global_hour_share_7d|60|3497.98|-13.81|-9.89|+3.61|-35.13|-465|1/3|False|
|single|amt_over_personal_max|60|3497.65|-14.14|+12.14|-20.03|-34.53|-265|1/3|False|
|single|global_state_share_7d|60|3497.03|-14.76|+6.07|-15.22|-35.13|-345|1/3|False|
|single|home_merchant_km|60|3496.21|-15.58|-0.45|+6.41|-52.70|-365|1/3|False|
|single|logamt_vs_global_category_7d|60|3493.69|-18.10|+2.47|-21.63|-35.13|-505|1/3|False|
|single|personal_std_prior|60|3492.61|-19.18|+6.97|-11.22|-53.30|-425|1/3|False|
|single|personal_night_share|60|3491.28|-20.50|+9.22|-16.83|-53.91|-450|1/3|False|
|single|global_merchant_logcount_7d|60|3491.28|-20.51|-13.72|-30.85|-16.96|-830|0/3|False|
|single|global_job_share_1d|60|3491.02|-20.77|+8.10|-34.05|-36.34|-545|1/3|False|
|single|global_state_logcount_7d|60|3487.34|-24.45|+5.40|-26.04|-52.70|-640|1/3|False|
|single|seconds_same_category|60|3486.20|-25.59|+4.05|-95.34|+14.54|-980|2/3|False|
|single|global_job_logcount_7d|60|3483.62|-28.17|-2.02|-11.62|-70.87|-775|0/3|False|
|single|global_category_share_7d|60|3475.63|-36.16|-25.18|-12.42|-70.87|-1300|0/3|False|
|single|personal_ncat_24h|60|3436.39|-75.40|-16.64|-153.83|-55.73|-2750|0/3|False|
|group|personal_history|51|3401.59|-110.19|-43.85|-223.14|-63.60|-4285|0/3|False|

## xgboost

完整baseline平均3500.76/万笔，总分141210。

|类型|删除项/组|剩余输入|平均/万笔|增量/万笔|D1变化/万笔|D2变化/万笔|D3变化/万笔|总分增量|提分窗|近似持平|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
|group|global_frequency|40|3552.85|+52.09|+45.87|+29.24|+81.16|+2055|3/3|False|
|single|personal_sum_24h|59|3531.37|+30.61|+28.33|+62.89|+0.61|+1420|3/3|False|
|single|personal_max_prior|59|3525.21|+24.45|+2.25|+20.83|+50.27|+725|3/3|False|
|single|global_category_share_1d|59|3523.59|+22.83|+16.19|+23.23|+29.07|+890|3/3|False|
|single|global_category_logcount_1d|59|3514.59|+13.83|-6.97|+48.47|+0.00|+450|1/3|False|
|single|global_job_share_7d|59|3514.33|+13.57|+2.92|+19.63|+18.17|+460|3/3|False|
|single|merchant_speed_kmh|59|3512.90|+12.14|-0.22|+37.26|-0.61|+455|1/3|False|
|single|home_merchant_km|59|3511.71|+10.95|+0.67|+15.22|+16.96|+345|3/3|False|
|single|global_job_share_1d|59|3510.88|+10.12|-0.67|+31.65|-0.61|+375|1/3|False|
|single|personal_night_share|59|3510.76|+10.00|-15.52|+12.82|+32.71|+85|2/3|False|
|group|geography|57|3510.28|+9.53|+3.15|+26.04|-0.61|+390|2/3|False|
|single|global_job_logcount_7d|59|3510.01|+9.26|-4.27|+33.25|-1.21|+310|1/3|False|
|single|logamt_vs_global_category_7d|59|3508.43|+7.68|+3.82|+21.63|-2.42|+335|2/3|False|
|single|global_category_logmean_7d|59|3508.41|+7.65|-2.70|+24.44|+1.21|+255|2/3|False|
|single|global_state_logcount_1d|59|3505.09|+4.33|+1.57|+12.02|-0.61|+180|2/3|False|
|single|global_hour_share_7d|59|3505.01|+4.25|-0.67|+12.82|+0.61|+150|2/3|False|
|single|global_merchant_share_1d|59|3504.93|+4.17|+4.50|+8.01|+0.00|+200|2/3|True|
|single|global_category_share_7d|59|3504.60|+3.84|+1.80|-4.81|+14.54|+100|2/3|False|
|single|global_hour_logcount_7d|59|3504.03|+3.27|+0.00|+9.21|+0.61|+120|2/3|True|
|single|global_state_logcount_7d|59|3503.91|+3.16|+0.67|+11.22|-2.42|+135|2/3|False|
|single|global_state_share_1d|59|3503.86|+3.10|+0.90|+9.61|-1.21|+130|2/3|True|
|single|global_merchant_logcount_1d|59|3503.82|+3.06|-3.82|+13.62|-0.61|+80|1/3|False|
|single|global_category_logcount_7d|59|3503.62|+2.86|+0.00|+11.62|-3.03|+120|1/3|False|
|single|personal_amt_z|59|3503.08|+2.32|-0.45|+8.01|-0.61|+85|1/3|True|
|single|amt_over_personal_max|59|3502.96|+2.20|-1.35|-9.61|+17.57|-5|1/3|False|
|single|personal_std_prior|59|3502.92|+2.17|+4.50|+2.00|+0.00|+125|2/3|True|
|single|global_merchant_logcount_7d|59|3502.89|+2.13|-5.62|+12.02|+0.00|+25|1/3|False|
|single|personal_amt_rank|59|3502.82|+2.07|+3.60|+3.20|-0.61|+115|2/3|True|
|single|previous_merchant_km|59|3501.44|+0.68|+0.45|+1.60|+0.00|+30|2/3|True|
|single|global_hour_share_1d|59|3500.61|-0.15|-4.05|+4.81|-1.21|-40|1/3|True|
|single|global_merchant_share_7d|59|3500.57|-0.19|-6.97|+6.41|+0.00|-75|1/3|True|
|single|global_hour_logcount_1d|59|3500.52|-0.23|-2.70|+2.00|+0.00|-35|1/3|True|
|single|seconds_same_category|59|3500.21|-0.54|-4.27|-52.48|+55.12|-295|1/3|False|
|single|global_job_logcount_1d|59|3499.51|-1.25|+0.67|-2.00|-2.42|-30|1/3|True|
|single|global_state_share_7d|59|3499.33|-1.42|-6.07|+2.40|-0.61|-110|1/3|True|
|group|global_category_amount|58|3499.17|-1.59|-3.37|-3.20|+1.82|-100|1/3|True|
|single|personal_nmerch_24h|59|3499.01|-1.74|+7.20|-11.22|-1.21|+10|1/3|False|
|single|personal_ncat_24h|59|3482.72|-18.04|-10.79|-36.05|-7.27|-750|0/3|False|
|group|personal_history|50|3429.07|-71.69|-82.08|-160.24|+27.26|-3600|1/3|False|

完整结果/六月复用诊断见results.json。开发排序在六月计算前锁定，未据六月改选。开发/六月反复使用，不能宣称独立泛化或统计显著。官方test未读，无新提交分数。只删除模型输入，其他依赖原始信息的派生项保持不变。原生模型不另存，保留紧凑概率/参数/schema与审计。
