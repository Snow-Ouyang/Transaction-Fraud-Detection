# XGB33 条件单删

先固定删除personal_amt_rank，复用33项基准255555及五个成功prefix拟合。分别再删peer__lcnt_category_7d、hour_cos、global_state_share_1d、personal_amt_z、personal_night_share、past_count；六个独立32项分支，共30新拟合，不累加。

depth5/800树/LR.05/lambda10/child1、未加权，6进程×4线程；严格前推阈值、相同2024Q4/2025Q1/2025Q2评价，pooled官方score排序，辅助逐期和其他机器学习指标，不机械合并删除。缓存和已通过来源复用，成功折可恢复。所有分支完成QA后统一汇总，不读中间分数。

progress.json/execution_context.json记录运行，最终FINDINGS.md/results.json/selected_model.json/qa/completion.json记录结果。只是局部已测候选，不证明全局最精简；反复选择的开发分数不是独立网站证据。无official test、预测、上传查分、push、调参或额外迭代。
