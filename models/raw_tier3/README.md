# Raw third-tier screening at the selected retuned parameters

固定参数：CatBoost CBT01（depth10、800树、LR0.05、L2=30）与 XGBoost XGT02（depth10、1200树、LR0.03、lambda30、child5）。使用平均分最优配置，不改用上一轮 pooled-score 次级候选。

保留现有 CB16 / XGB15 输入，新增原始 `gender`、`state`、`city_pop`、`lat`、`long`、`merch_lat`、`merch_long`。五个自然组为性别、州、人口、客户经纬度、商户经纬度；另测试四个坐标一起加入和七项全部加入。每算法七个初始分支，共42次拟合；根据预先声明的规则最多新增两个去重后的正向组联合分支，共至多48次拟合。

不增加距离、对数、分箱、归一化、手工交叉、新历史或标签编码。模型内部原生分类适配不变。原始字段按同一训练 CSV 的唯一 ID 对齐，同时完整核对时间、标签和原始值；所有已有特征逐值保持不变。

按既定三个时间窗口、校准期阈值和主 score 排名，报告全部候选、窗口增益、总分和预声明的联合结果。只有五个自然组中平均提分的组进入条件联合，>=2组才考虑新拟合，已有同集合分支直接复用；不迭代挑子集。六月在全部选择锁定后诊断，不参与选择。

```bash
python models/raw_tier3/run_raw.py --stage prepare
python models/raw_tier3/run_raw.py --stage train
python models/raw_tier3/run_raw.py --stage select
python models/raw_tier3/run_raw.py --stage finalize
python models/raw_tier3/verify_raw.py
python models/raw_tier3/run_raw.py --stage refresh
```

依赖原本地模型/预测及严格历史缓存；历史来源冻结，支持精确签名恢复。结果仅 Markdown/JSON 和必要本地模型/预测。旧默认配置、旧模型及原始数据不覆盖，无官方测试预测或 GitHub 推送。其他高基数身份、原始类别、已删第二层字段不在本轮范围。
