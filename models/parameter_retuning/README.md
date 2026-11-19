# Parameter retuning on fixed CatBoost16 / XGBoost15

本轮只调整超参数，不增删输入。候选在训练前冻结于 `protocol.json`：12 个 CatBoost、16 个 XGBoost 配置，包含两套复用基线，共 26 个新配置 / 78 次拟合。以当前及更深树和更多树为主，每个算法保留两个深度8的对照；更大的 L2/min_child_weight 代表更强约束，并不等于更高复杂度。

主排名为三个既定开发时间窗口的等权平均绝对 score/10000；同时锁定 pooled total score 最优者，逐窗口报告改变量。原始输入、种子、类别权重、自然比例、编码与时间划分不变；每候选仅在此前校准期选阈值。两模型选择都锁定后才为获选方案生成六月复用诊断，无后续追加搜索。

```bash
python models/parameter_retuning/run_retuning.py --stage prepare
python models/parameter_retuning/run_retuning.py --stage train
python models/parameter_retuning/run_retuning.py --stage select
python models/parameter_retuning/run_retuning.py --stage finalize
python models/parameter_retuning/verify_retuning.py
python models/parameter_retuning/run_retuning.py --stage refresh
```

该历史式 runner 依赖本地原有缓存和两个基线的模型/预测文件，支持精确签名恢复，不是精简 GitHub clone 的独立入口。协议、源码、缓存、原始训练 CSV 及基线散列被冻结。保留当前 canonical 配置及全部旧实验文件；本轮不推送 GitHub，不测试第三档变量，也不复测旧删除项。

结果为 `RESULTS.md` 和机器可读 JSON；大型模型、缓存、逐笔预测只留本地。开发窗口和六月均已多轮观察，不能称独立盲测。
