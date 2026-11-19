# 早期两轮特征工程消融：固定未加权参数

保留当前CB41/XGB40背景。早期两轮保留输入逐项删除、分轮删除及两轮联合删除，共38分支/114次拟合。平均score/万笔为主；阈值只用此前校准。

近似持平：平均变化±5/万笔且每窗变化均±10/万笔内。这是实践容差，不是统计等效。稳定提分：平均>5/万笔且至少2/3窗提高。所有小幅正增益仍完整报告。单删/组删不是逐步删除，不能机械合并所有可删项。

## catboost

完整baseline平均3540.08/万笔，总分142945。

|类型|删除项/组|剩余输入|平均/万笔|增量/万笔|D1变化/万笔|D2变化/万笔|D3变化/万笔|总分增量|提分窗|近似持平|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
|single|amount_excess_personal|40|3557.75|+17.67|+7.42|+5.61|+39.98|+565|3/3|False|
|single|amount_excess_recent7d|40|3555.89|+15.81|+14.17|-17.63|+50.88|+515|2/3|False|
|single|hour_cos|40|3552.98|+12.89|+3.60|+6.01|+29.07|+395|3/3|False|
|single|category_mean_to_personal_mean|40|3552.87|+12.79|+8.54|+8.01|+21.81|+470|3/3|False|
|single|hour_sin|40|3551.37|+11.28|+0.90|-5.21|+38.16|+270|2/3|False|
|single|distinct_merchants_1h|40|3548.60|+8.52|-22.49|+0.80|+47.25|-100|2/3|False|
|single|gap_recent_activity_scale|40|3541.91|+1.83|-15.07|+6.01|+14.54|-140|2/3|False|
|group|round1_behavior|34|3541.82|+1.73|+3.15|+20.83|-18.78|+175|2/3|False|
|single|amount_to_shrunk_category_mean|40|3540.25|+0.16|+0.67|-26.84|+26.65|-100|2/3|False|
|single|count_1h|40|3539.56|-0.52|+3.60|-36.05|+30.89|-115|2/3|False|
|single|category_mean_to_recent_mean|40|3538.77|-1.31|-0.22|-16.42|+12.72|-105|1/3|False|
|single|mean_7d_to_past_mean|40|3538.52|-1.56|+2.02|-44.87|+38.16|-200|2/3|False|
|single|amount_to_mean_7d|40|3536.33|-3.76|+15.52|-8.01|-18.78|+90|1/3|False|
|single|hour_unusualness|40|3536.13|-3.96|-8.77|-16.42|+13.33|-290|1/3|False|
|single|category_history_count|40|3531.69|-8.40|-14.84|+6.01|-16.35|-390|1/3|False|
|group|round2_engineering|31|3529.03|-11.06|-19.34|-12.02|-1.82|-595|0/3|False|
|single|amount_excess_category|40|3527.88|-12.21|+4.05|-40.06|-0.61|-415|1/3|False|
|single|supported_category_amount_deviation|40|3525.64|-14.44|+2.47|-79.72|+33.92|-660|2/3|False|
|single|category_past_share|40|3525.38|-14.70|-15.29|-7.61|-21.20|-610|0/3|False|
|group|both_earlier_rounds|24|3488.60|-51.48|-36.88|-43.67|-73.90|-1975|0/3|False|

## xgboost

完整baseline平均3552.85/万笔，总分143265。

|类型|删除项/组|剩余输入|平均/万笔|增量/万笔|D1变化/万笔|D2变化/万笔|D3变化/万笔|总分增量|提分窗|近似持平|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
|single|category_mean_to_personal_mean|39|3561.48|+8.63|+21.81|+20.43|-16.35|+605|2/3|False|
|single|amount_excess_personal|39|3559.70|+6.85|+8.32|+9.21|+3.03|+325|3/3|False|
|single|amount_to_shrunk_category_mean|39|3559.03|+6.18|+10.34|+8.81|-0.61|+335|2/3|False|
|single|category_mean_to_recent_mean|39|3557.71|+4.86|+11.92|+19.63|-16.96|+370|2/3|False|
|single|category_past_share|39|3557.34|+4.49|-4.27|+3.20|+14.54|+65|2/3|False|
|single|count_1h|39|3556.55|+3.70|+14.84|+12.02|-15.75|+350|2/3|False|
|single|hour_cos|39|3551.20|-1.65|-16.64|+28.04|-16.35|-155|1/3|False|
|single|amount_excess_category|39|3550.15|-2.70|+2.25|+7.21|-17.57|-5|2/3|False|
|single|category_history_count|39|3549.91|-2.94|-9.22|+1.60|-1.21|-195|1/3|True|
|single|hour_sin|39|3547.05|-5.80|-16.19|+0.00|-1.21|-370|0/3|False|
|group|round2_engineering|30|3546.19|-6.66|+11.47|-29.64|-1.82|-130|1/3|False|
|single|amount_to_mean_7d|39|3545.46|-7.39|-22.04|+16.83|-16.96|-420|1/3|False|
|group|round1_behavior|35|3543.10|-9.75|+8.99|+12.02|-50.27|-65|2/3|False|
|single|mean_7d_to_past_mean|39|3540.86|-11.99|+1.35|-5.21|-32.10|-300|1/3|False|
|single|gap_recent_activity_scale|39|3538.75|-14.10|-24.29|-18.03|+0.00|-765|0/3|False|
|single|hour_activity_acceleration|39|3536.24|-16.61|-25.86|-5.21|-18.78|-795|0/3|False|
|group|both_earlier_rounds|25|3535.56|-17.29|-63.19|+22.83|-11.51|-1215|1/3|False|
|single|amount_excess_recent7d|39|3523.96|-28.89|-18.21|+0.00|-68.45|-970|0/3|False|

完整结果/六月复用诊断见results.json。开发排序在六月计算前锁定，未据六月改选。开发/六月反复使用，不能宣称独立泛化或统计显著。官方test未读，无新提交分数。只删除模型输入，其他依赖原始信息的派生项保持不变。原生模型不另存，保留紧凑概率/参数/schema与审计。
