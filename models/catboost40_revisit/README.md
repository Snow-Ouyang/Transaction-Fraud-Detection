# CatBoost原40项组合复访

用户要求从CatBoost自身旧40项最佳阶段组合出发精简，再尝试XGBoost有而CatBoost没有的输入。来源block_positive_iteration3.selected_models.catboost，旧六块OOF483335、用户public141160；depth7/600/LR.05/L2=30/has_timeTrue/Plain/SkipTest/seed7406/普通Logloss。

阶段1：新40项严格向前基线+40独立单删，5prefix每配置。原OOF最后一块与prefix5训练/评分分区完全相同，40特征原NPY字节/类别词表/参数/ID/schema逐值核对后复用该基线折；204新fit+1复用。按共同2024Q4/2025Q1/2025Q2 pooledscore选包括基线在内的最高已测组合，最多删1项，不机械合并。

阶段2：锁定实际测过的阶段1赢家，以其为同一个基线，独立加入当前XGB30中缺席的每项。初始10项past_count/merchant/category_past_share/hour_activity_acceleration/global_state_share_1d/peer__rel_category_1d及3项nf序列和bc3背景；若阶段1删掉XGB已包含列，也纳入单加候选，最多11项55fit，总新fit<=259。只做两阶段，不自动累计或继续无限迭代。

使用现在严格forward prefix1..5与每outer只从更早prefix1..k-1标签选阈值，不恢复双向六块训练；旧483335与新前推score不能直接比。各配置重新前期校准，同外层ID，score主、逐期FPFN/AP/AUC等辅助。6进程×4线程，成功折复用及锁防重复，完成后独立audit_results重算所有指标/阈值/选择顺序。

重建缺失14列仅从训练CSV按原历史构造，原NPY SHA256全部一致；17个真实点含同秒及5000前缀/标签拒绝QA，保留现有6列引用而不制造重复大缓存。临时全35上下文只在内存计算，磁盘只存本轮需要的14列。自有历史严格整秒排除，2列peer频率保留历史行顺序同秒规则。所有现有XGB30共享列直接引用，未读官方test、未写原冻结代码/manifest。

本轮输入/候选/参数不再调；不自动联合删/加，原生产XGB30/public150945不变。无HPO、加权、预测、Kaggle上传查分、push、原生封存。独立最终QA后按用户偏好只留各阶段赢家及必要对照的紧凑概率/输入列，其他逐笔探索中间件清理并记录原hash，保留源码/MD/小JSON与历史QA，不改原manifest。

预检复用分支的split变量初始化错误在0新拟合时修正，旧源码/manifest/protocol记录在qa/preflight_reuse_recovery；无成功训练被重跑。元数据校验直接覆盖纯数值模型省略has_time/counter_calc_method的已知行为，仅在无类别且constructor明确传值时接受省略。
