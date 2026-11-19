# 六块OOF轻量化参数搜索

旧变量消融由用户明确暂停，已完成6折保留且不自动恢复。本轮固定当前CatBoost40/XGBoost40输入、六个三月OOF块与合并OOF选阈值规则。

CatBoost：depth6/8 × iterations400/800；XGBoost：depth6/8 × n_estimators800/1200。共8新配置/48拟合；原depth10基线12折复用。学习率/L2/has_time/seed/类别适配等保持原样，未启用权重或early stopping，不引入队友变量。6进程×每模型4线程，按配置顺序安排每组6折，避免不同候选混合负载。

每折记录：数据适配时间、纯model.fit时间、predict_proba时间、整折时间、实际参数、schema、紧凑概率和来源哈希。每配置报告六折训练总时间/均值/范围、实际开始至结束跨度、pooled score和逐块增益。并行训练时间不是独占机器基准；原基线历史fit_seconds还含预测/保存，不伪装成纯训练时间。

主排序pooled官方score；耗时单独呈现，并报告分数/耗时非劣候选。无自动恢复消融、提交、查分、官方test、push或原生权重。全量完成QA后统一汇总FINDINGS.md/results.json/timings.csv。OOF选择分数不是独立泛化评估。


## Lightweight search directory recovery

原轻量化session20853在17/48折后因child mkdir WinError5中断；原failure.json/execution.log/冻结run_lightweight.py和protocol不改。resume_directories.py在主进程顺序预建并写入探测全部48输出目录，逐折复核17成功折/参数/schema/概率hash，保留全部成功折，不重训。qa/directory_recovery.json记录成功折来源/冻结脚本与协议/hash；最新session42489，resume_execution.log，从剩余31折继续同8配置。失败原因的底层来源未证实，不断言必然是并发目录竞争。没有改模型/参数/特征/OOF或线程，也不恢复旧变量消融。

恢复时catboost d8/n400只剩1折，该折并发负载与原5折不同；该候选六折开始至结束跨度包含中断停机，不能当连续训练时长。逐折纯fit计时仍真实，比较速度要说明负载/恢复差异，不据此宣称严格加速倍数。旧运行已退出；不要启动旧入口或重复训练。
