# XGBoost自主新特征迭代

用户授权8–9小时，本地研究，定期主动跟进。固定当前32项和depth5/800树/LR.05/lambda10/child1、未加权，初始共同未来pooled score255625。首批147项（735拟合）为序列/条件场景/多尺度/地理习惯；第二批47项为稳健分位数和类别转移等，第一批收敛后审计并沿用累计赢家测试。详细公式与去重见FEATURE_AUDIT.md、feature_catalog.json、冻结features.py及独立literal实现。

每轮在同一锁定基准上独立单加全部当前候选。全部完成和QA后，按共同2024Q4/2025Q1/2025Q2 pooled官方score取严格正增益最高一项（同分按名称），加入基准；下一轮仅重测该轮剩余正收益项。没有机械合并，不用逐期指标作隐性否决；逐期、误报漏报、AP/AUC等记录于rounds结果。每配置5个严格前推prefix拟合，每块只由更早prefix预测校准阈值。历史月份/特征反复选择，不是独立盲测。

6进程×每模型4线程，共享列缓存，成功折保留概率/schema/原生参数元数据与哈希，原生权重不保存。有限两批及8.5小时派发预算；最多9小时。停止派发14:43:22 UTC，硬预算15:15:22 UTC，未完成一轮不得参与选优。两批收敛可提前完成，不盲目凑时长。

controller run_campaign.py自动顺序执行，pipeline.lock防重启。session70205；state.json/progress.json/heartbeat.json/execution_context.json记录运行，每30分钟heartbeat xgboost主动检查，正常无变化保持安静。最终FINAL.md/selected_model.json/qa/completion.json记录，完成后删除跟进。无official test读取、新预测、Kaggle上传查分或Git push。

