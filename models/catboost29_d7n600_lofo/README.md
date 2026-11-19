# CatBoost29：指定d7/600与去merchant后的全单删

用户指定depth7/600树，先从当前30项删除merchant，得到29项基线。固定其余LR.05/L2=30/has_time=True/Plain/SkipTest/seed7406/普通Logloss；对剩余29项各自独立再删1项成28项，5prefix基线+29x5=150新fit，6进程x4线程。

输入从清理后configs/current30_inputs.json逐列核对SHA256，原路径mmap复用，不恢复旧被删变量/缓存，不调用历史依赖已清除缓存的全量检查。模型列顺序除merchant及指定单删外完全不变，其他历史特征数值不重算。分类词表只记录fit行，保留CatBoost字符串和原生未知处理。

前缀k1..5仅fit fold<k；共同2024Q4/2025Q1/2025Q2以本候选更早prefix1..k−1概率选tie-safe官方score阈值。pooled总score排序，基线score−删后score升序，负数提分。逐期/FP/FN/AP/AUC等辅助，不隐性否决。同29输入旧d8/800 score258130仅参数对照，不把旧XGB30 score260755当同29输入对照。

每fit记录纯fit耗时/prob/ID/native/schema/constructor参数hash，成功折复用，锁防重复；所有150完成再统一读分数，随后独立重算30候选全部阈值与指标。独立QA后遵循清理偏好，只留基线与最佳候选紧凑预测，探索结果留MD/JSON与源码，不保存无效列/原生权重。清理若实施另留日志，不改旧manifest。

不自动联合删、后续迭代、HPO/权重/新特征/官方test/预测/Kaggle/push/封存。开发窗口反复使用，并非新盲测或网站保证。
