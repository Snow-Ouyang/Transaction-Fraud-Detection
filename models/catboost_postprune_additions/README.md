# CatBoost精简后独立加回：候选补充

删除循环保持原冻结规则，不改正在训练代码/参数/候选。只有真正达到单删损失>200停止并完成最终独立QA后才开始本阶段。

使用最终精简版selected_model.model为共同基线，复用5成功prefix概率。候选为当前XGB30中缺席输入，与历史XGB单加有正收益但最大历史增益仍<200的特征并集；不把删除收益、组增益或每万笔均值混作总score。单项独立加入同一基线，不机械联合或自动迭代。

历史弱正收益17项。另有18项在某一轮只有小收益、但在另一组合曾>=200，不列入严格“尚未达200”扩展池，来源保留candidate_pool.json避免把条件变化误记为永久低收益；当前XGB已含项仍由原30差集覆盖。旧NF搜索并非全部使用200门槛，因此这里是数值筛选，不声称每项当时都因200规则被拒。

|特征|最高历史增益|原构造规格|来源|
|---|---:|---|---|
|`bc1_peer__rel_category_1d_z10`|+35|{"name": "bc1_peer__rel_category_1d_z10", "op": "z10", "signal": "peer__rel_category_1d"}|xgb29_behavior_campaign|
|`bc2_personal_night_share_stress_current_x5`|+140|{"name": "bc2_personal_night_share_stress_current_x5", "op": "stress_current_x5", "signal": "personal_night_share"}|xgb29_behavior_campaign|
|`n2_person_merchant_weekend_shrunk_z`|+115|{"name": "n2_person_merchant_weekend_shrunk_z", "family": "conditional_new", "keys": ["customer_key", "merchant", "weekend"], "metric": "shrunk_z"}|xgb_overnight_features|
|`n2_sequence_merchant_repeat_run`|+5|{"name": "n2_sequence_merchant_repeat_run", "family": "transition", "metric": "merchant_repeat_run"}|xgb_overnight_features|
|`nf_global_merchant_band_rate7_vs23`|+160|{"name": "nf_global_merchant_band_rate7_vs23", "family": "global", "context": "merchant_band", "metric": "rate7_vs23", "keys": ["merchant", "band"]}|xgb_overnight_features|
|`nf_last20_max_ratio`|+65|{"name": "nf_last20_max_ratio", "family": "last", "k": 20, "metric": "max_ratio"}|xgb_overnight_features|
|`nf_last20_mean_logratio`|+35|{"name": "nf_last20_mean_logratio", "family": "last", "k": 20, "metric": "mean_logratio"}|xgb_overnight_features|
|`nf_person_cat_band_logcount7`|+60|{"name": "nf_person_cat_band_logcount7", "family": "context", "context": "person_cat_band", "metric": "logcount7", "keys": ["customer_key", "category", "band"]}|xgb_overnight_features|
|`nf_person_cell_shrunk_z`|+20|{"name": "nf_person_cell_shrunk_z", "family": "context", "context": "person_cell", "metric": "shrunk_z", "keys": ["customer_key", "cell"]}|xgb_overnight_features|
|`nf_person_merchant_logcount`|+30|{"name": "nf_person_merchant_logcount", "family": "context", "context": "person_merchant", "metric": "logcount", "keys": ["customer_key", "merchant"]}|xgb_overnight_features|
|`nf_person_weekday_logcount7`|+140|{"name": "nf_person_weekday_logcount7", "family": "context", "context": "person_weekday", "metric": "logcount7", "keys": ["customer_key", "weekday"]}|xgb_overnight_features|
|`nf_window_30d_sum_daily_relative`|+30|{"name": "nf_window_30d_sum_daily_relative", "family": "window", "seconds": 2592000, "metric": "sum_daily_relative"}|xgb_overnight_features|
|`nf_window_3d_mean_logratio`|+100|{"name": "nf_window_3d_mean_logratio", "family": "window", "seconds": 259200, "metric": "mean_logratio"}|xgb_overnight_features|
|`nf_window_6h_mean_logratio`|+55|{"name": "nf_window_6h_mean_logratio", "family": "window", "seconds": 21600, "metric": "mean_logratio"}|xgb_overnight_features|
|`pb_demographic_category_diversity5_z`|+185|{"name": "pb_demographic_category_diversity5_z", "peer": "demographic", "target": "category_diversity5", "metric": "z", "window_seconds": 604800, "prior_strength": 20.0, "group_keys": ["demographic", "band"]}|xgb_peer_behavior|
|`pb_occupation_short_amount_regime_delta`|+65|{"name": "pb_occupation_short_amount_regime_delta", "peer": "occupation", "target": "short_amount_regime", "metric": "delta", "window_seconds": 604800, "prior_strength": 20.0, "group_keys": ["occupation", "band"]}|xgb_peer_behavior|
|`sq_category_js5_vs20`|+50|{"name": "sq_category_js5_vs20", "definition": "Jensen-Shannon distance in bits between last5 categories and preceding20 (disjoint), at least5 older rows.", "family": "personal_sequence"}|xgb_sequence_screened|

原CB40起点缺少当前XGB的10项，合并17项后初始27项；最终CB删除后可能增加缺席输入，实际名单必须在删除完成后冻结。

参数固定原CB7/600/LR.05/L2=30，保持前推与前期阈值；不预设XGB小收益一定能转移到CB，也不按200隐藏否决CB加回结果。历史已反复选择，非新盲测。候选构造源码/spec/hash与逐轮原始收益在candidate_pool.json；仅恢复本轮所需列，保留真实源与QA，不重建全PKL。无officialtest/预测/Kaggle/push/新公式/HPO/类别权重/原生封存。


## 最新用户修改：逐步单加门槛200、40分钟检查

此前“仅做一轮独立单加、不设置200门槛”的流程已被本条取代。候选来源17项历史弱增益与当前XGB缺席项不变，删除结束后先冻结实际并集；每轮逐一独立加入所有剩余候选，按相对当前基线的pooled官方score增量排序，只接受最高且gain>=200的一项（恰好200也接受）。接受后以实际重拟合的赢家为新基线，再测试全部剩余候选，不仅复测上一轮正收益池；直到最高增益<200或候选耗尽才停止，不采纳不完整轮。每步只加一项，不机械联合旧单加收益。同分按冻结候选顺序。保留每轮排名及实际入选路径，复用成功基线5prefix，不重复训练。

检查频率由20分钟改为40分钟，正常无实质变化不通知，不读取未完整轮分数。当前删除代码/参数/200单步损失规则保持不变。最终验收须逐轮重算候选全集、最高项、>=200采纳及<200停止条件和参数/ID/概率/阈值/hash；停止后再清理非赢家逐笔缓存。仍不读官方test或提交/查分，不调参、不增加新公式。
