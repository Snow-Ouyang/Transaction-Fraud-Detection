# 成本加权与不平衡设置：结论

已审计当前61/60项模型的实际训练入口和参数，并完成成本加权6次拟合。

| 设置 | 此前CatBoost | 此前XGBoost |
|---|---|---|
| 训练损失 | 普通Logloss | binary:logistic |
| 类别权重 | 未设置class_weights/auto_class_weights，有效1:1 | scale_pos_weight=1 |
| 类别重采样/SMOTE | 无 | 无 |
| fit传入sample_weight | 无 | 无 |
| score成本体现位置 | 前期校准阈值和开发候选选择 | 前期校准阈值和开发候选选择 |

这不意味着普通Logloss在不平衡数据上必然无效；此前训练概率模型、再按score选择阈值。本轮补上训练阶段的成本敏感对照。普通bootstrap、时间顺序设置或树正则化不等于自动类别平衡。

三个fit窗口正例占比0.7795%/0.7372%/0.7778%，负例/正例数量比127.29/134.66/127.57。成本比例不同：score=50P−150FN−5FP，所以最小化30FN+FP。采用CatBoost class_weights=[1,30]、XGBoost scale_pos_weight=30，不额外乘以数量比，不启用自动Balanced。其余参数、61/60项输入、种子、窗口、行顺序及阈值规则不变。

| 模型 | 原平均score/万笔 | 成本30倍 | 增量 | 提分窗 | 开发总分变化 |
|---|---:|---:|---:|---:|---:|
| CatBoost61 | 3511.79 | 3504.94 | −6.85 | 2/3 | −255 |
| XGBoost60 | 3500.76 | 3496.31 | −4.45 | 2/3 | −605 |

目前基本持平、略降，未证明成本30倍有稳定增量。继续保留未加权baseline，见selection_lock.json和selected_models.json。没有据六月更换选择，也没有搜索其他权重，不能据本轮断言所有成本敏感训练都无效。

开发期合计：CatBoost FN33→35、FP326→317，额外2笔漏报损失300、减少9笔误报收益45，净−255；XGBoost FN34→40、FP318→259，额外6笔漏报损失900、减少59笔误报收益295，净−605。训练给正例更高权重不保证重新校准阈值后的跨期漏报一定减少。

六月复用诊断在开发决策锁定后计算：CatBoost23395→23675（FP5/FN0），XGBoost23690→23695（FP1/FN0）。六月提升没有稳定传递到三窗开发均值，且六月反复观察，不当作独立盲测。

加权改变的是Logloss中的样本权重，仍是离散score的平滑替代。所有校准、开发和六月指标按原始score计算，未重复加权；阈值重新在此前校准期选择，不沿用旧数值或固定0.5/1/31。加权输出不可直接解释成原始欺诈概率。

QA通过：6折1264454行校准/开发概率，核对ID、精确校准阈值、混淆矩阵、utility、fit样本量和全部非权重参数；源文件/缓存哈希保持不变。复用此前已审计的特征缓存，没有重建大缓存或新增原生模型副本，也没有读取官方test、上传或push。

参数语义来源：[CatBoost官方参数](https://catboost.ai/docs/en/references/training-parameters/common)、[XGBoost官方参数](https://xgboost.readthedocs.io/en/release_3.2.0/parameter.html)。当前配置证据见imbalance_audit.json、protocol.json、各折记录；详表见RESULTS.md。
