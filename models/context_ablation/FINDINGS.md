# 新增背景输入消融结论

未启用成本权重。固定原参数/26或25项旧输入，对35项新输入进行单删和四组整体删除，78分支/234次拟合。

## catboost

完整baseline平均3511.79/万笔。最高平均候选：catboost__group__global_frequency，剩余41项，平均3540.08，增量+28.30/万笔。

35项单删中：稳定提分1项，近似持平1项。稳定提分要求平均>5且至少2/3窗提高；近似持平要求平均±5且每窗±10内，均为预先固定实践标准，不是显著性或等效性检验。

### 单删平均增益前十

|删除变量|平均增量/万笔|总分增量|提分窗|近似持平|
|---|---:|---:|---:|---|
|global_category_logmean_7d|+11.00|+315|2/3|False|
|personal_sum_24h|+3.61|+525|1/3|False|
|global_category_logcount_7d|+3.00|+195|2/3|True|
|previous_merchant_km|+0.48|+230|2/3|False|
|personal_nmerch_24h|-1.55|+125|1/3|False|
|global_job_share_7d|-1.76|+90|2/3|False|
|global_merchant_share_7d|-3.24|-225|1/3|False|
|personal_max_prior|-4.96|-195|1/3|False|
|global_hour_logcount_1d|-5.28|-330|1/3|False|
|personal_amt_z|-6.96|-185|2/3|False|

稳定提分删除项：global_category_logmean_7d。

近似持平删除项：global_category_logcount_7d。

### 组删

|删除组|删除项数|平均增量/万笔|总分增量|提分窗|近似持平|
|---|---:|---:|---:|---:|---|
|global_frequency|20|+28.30|+1625|3/3|False|
|global_category_amount|2|-1.99|-105|2/3|False|
|geography|3|-11.34|-300|1/3|False|
|personal_history|10|-110.19|-4285|0/3|False|

## xgboost

完整baseline平均3500.76/万笔。最高平均候选：xgboost__group__global_frequency，剩余40项，平均3552.85，增量+52.09/万笔。

35项单删中：稳定提分8项，近似持平12项。稳定提分要求平均>5且至少2/3窗提高；近似持平要求平均±5且每窗±10内，均为预先固定实践标准，不是显著性或等效性检验。

### 单删平均增益前十

|删除变量|平均增量/万笔|总分增量|提分窗|近似持平|
|---|---:|---:|---:|---|
|personal_sum_24h|+30.61|+1420|3/3|False|
|personal_max_prior|+24.45|+725|3/3|False|
|global_category_share_1d|+22.83|+890|3/3|False|
|global_category_logcount_1d|+13.83|+450|1/3|False|
|global_job_share_7d|+13.57|+460|3/3|False|
|merchant_speed_kmh|+12.14|+455|1/3|False|
|home_merchant_km|+10.95|+345|3/3|False|
|global_job_share_1d|+10.12|+375|1/3|False|
|personal_night_share|+10.00|+85|2/3|False|
|global_job_logcount_7d|+9.26|+310|1/3|False|

稳定提分删除项：personal_sum_24h、personal_max_prior、global_category_share_1d、global_job_share_7d、home_merchant_km、personal_night_share、logamt_vs_global_category_7d、global_category_logmean_7d。

近似持平删除项：global_merchant_share_1d、global_hour_logcount_7d、global_state_share_1d、personal_amt_z、personal_std_prior、personal_amt_rank、previous_merchant_km、global_hour_share_1d、global_merchant_share_7d、global_hour_logcount_1d、global_job_logcount_1d、global_state_share_7d。

### 组删

|删除组|删除项数|平均增量/万笔|总分增量|提分窗|近似持平|
|---|---:|---:|---:|---:|---|
|global_frequency|20|+52.09|+2055|3/3|False|
|geography|3|+9.53|+390|2/3|False|
|global_category_amount|2|-1.59|-100|1/3|True|
|personal_history|10|-71.69|-3600|1/3|False|

单删均相对于完整61/60项模型，不能把所有提分/持平删除项直接合并。若多个字段提供相互替代的信息，单删持平不代表一起删仍持平。本轮没有追加条件联合删除或权重/超参数搜索。

六月仅在开发排序锁定后作复用诊断；开发和六月都反复被观察，公开/隐藏榜表现仍未知。未读取官方test、未上传或push、未新增原生模型副本。

QA：234折，49,313,706行校准/开发概率，核对ID、阈值、混淆矩阵、score、非特征参数及样本量；源代码/缓存哈希冻结。完整单项排名见RESULTS.md/ablation_scores.csv；精确候选输入/参数见selected_models.json。
