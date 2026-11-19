# Score and validation contract

## Official objective

`score = 50*TP - 100*FN - 5*FP`，越高越好，TN 不计分；金额仅作特征，不改变每笔交易的固定成本。纠正一笔漏报的净收益为 150，增加一笔误报的成本为 5。

历史基线及new_context阶段拟合普通、未加权Logloss；阈值及变量选择使用score。FPR、recall、AP、AUC、precision为辅助信息。保留全部训练行和自然正例比例，没有类别重采样。

之后用户授权`models/cost_sensitive/`作为独立对照，按score成本比30:1启用加权Logloss（CatBoost class_weights=[1,30]，XGBoost scale_pos_weight=30），其余输入/参数与验证规则不变。成本来自score=50P−150FN−5FP，不是正常/欺诈数量比；不叠加自动类别平衡。校准阈值和所有开发/六月指标仍按原始、未加权score计算，不使用训练权重重新定义比赛分数。加权输出不再直接解释为原始欺诈概率，阈值在此前校准期重新选择。

## Temporal windows

所有边界采用由 Unix 秒解码的记录时间，下表右边界不含该时刻。

| Fold | Fit | Threshold/calibration | Development | Development n / fraud |
|---|---|---|---|---:|
| D1 | <2024-10-01 | 2024-10-01–2024-11-01 | 2024-11-01–2025-01-01 | 222355 / 1221 |
| D2 | <2025-01-01 | 2025-01-01–2025-02-01 | 2025-02-01–2025-04-01 | 124812 / 1110 |
| D3 | <2025-04-01 | 2025-04-01–2025-05-01 | 2025-05-01–2025-06-01 | 82548 / 627 |

六月诊断区间为 `[2025-06-01,2025-07-01)`：87778 行、474 正例、87304 正常交易，使用 D3 拟合模型与四月选定阈值。

## Selection and feature boundaries

- 阈值在各自校准期精确最大化 score，同分概率成组处理，效用相同优先更少拦截；不能在开发期或六月重新选阈值。
- 开发期主排序为三个窗口**等权平均绝对 score/10000**。同时报告 pooled total score；窗口行数不同，两种权重不同，不得混用。历史早期使用相对全部放行的效用增量，跨旧表对比前先检查列名。
- 最新 leave-one-out 单项结果全部报告。稳定提分标记要求平均改善且至少 2/3 窗口改善；最高平均分与稳定候选分别记录，不以辅助指标另设隐性门槛。
- 34 个单项删除完成后，按预设规则测试平均提分集合及稳定提分集合的联合删除，重复集合去重；本轮只有一个新联合分支，共 105 次拟合。没有穷举子集或迭代式逐步删除。
- 删除的是模型输入列；其他派生变量保持不变。删除原始金额列不等于移除所有金额信息。
- 分类词表只用 fit 行建立；XGBoost 未来未见水平映射为缺失。CatBoost 使用原固定字符串适配。
- 历史特征只允许严格早于当前 Unix 秒的无标签交易，同秒互相排除；开发/校准期间允许此前已发生的无标签交易更新历史。所有历史函数都拒收标签列。
- 姓名、生日、地址、补齐的五位邮编仅用于内部静态客户匹配；客户键和这些原始身份字段不直接输入当前模型。原始 `category` 已移除，但允许经独立测试的无标签类别背景交叉。

## Evidence limits

EDA 已查看训练全部月份，也检查了测试的无标签结构。开发窗口反复用于参数和特征选择，六月也反复被诊断，因此均存在选择和观察影响，不能声称独立盲测或统计显著领先。

官方测试无标签。后续按用户授权生成四份预测，用户提供三份公开榜截图及XGBoost15后续分数消息：CatBoost16 −60,685、CatBoost26 −40,120、XGBoost25 22,420、XGBoost15 26,550。见[榜单记录](LEADERBOARD.md)。公开榜与隐藏榜不同，不能由公开总分反推出FPR、recall或混淆矩阵。本地与公开榜排序差异待当前消融完成后统一分析，不修改正在运行的固定实验。

四个最终预测模型采用截至5月底训练、6月仅校准阈值、不回填重训；因此这些模型的6月结果是校准内结果，不是新独立验证。它们与历史D3模型在六月的诊断属于不同训练条件。

工作区整理清理了历史逐笔预测和部分缓存，保留原权重、参数、阈值和汇总数据；旧QA通过记录不代表整理后重新执行过相同验证。用户取消封存后，没有再运行训练、预测或模型重放。


## Fixed pruned34 training/policy search authorized;41 assumption explicitly corrected

用户先要求固定XGB输入调整训练设置/参数，随后明确“不要用最佳的，用精简的；也不要假定六块OOF最佳”。此前41项只被读取讨论，未创建/启动41搜索。新models/xgb34_training_search/run_search.py严格固定精简34项（public145080、原18月6块OOF485910），configs/xgb34_fixed_inputs.json记录输入约束。所有单删保持暂停，不做CatBoost/新变量。

先base参数depth5/1200/LR.03/lambda10/child1对比5流程：最近1月阈值+校准月留出、同阈值纳入校准月refit、blocked OOF阈值+全可用历史fit、strict forward OOF阈值+全历史fit、6折分层随机OOF阈值+全历史fit。不把OOF当最终模型融合；三种OOF只改变阈值来源，外层final预测共享，另两流程隔离实际训练范围影响。

共同后续外层是2024Q4/2025Q1/2025Q2，每次仅其之前标签可fit和校准，全部方法同outer ID，pooled官方score主排序。历史可用过去只有3/4/5个3月块，blocked实际内层3/4/5，不冒称每次六块；完整18月才六块。forward只在已有历史的block1起校准，最早block0无前推预测；随机分层6fold仅在可用past中做，不能混入该outer及之后行。原固定34特征/历史不动、fit-only词表，不读official test。月份过去已多次查看、特征曾按这些数据筛过，且本轮outer用于流程/参数选择，不能称无偏嵌套CV或新盲测。

首阶段35唯一模型，其中prefix5精确复用原pruned6块最后一折，其余34新fit；多策略相同fit/score ID集合自动去重。共同outer结果QA后按pooledscore锁定流程，然后8个预声明参数对照：depth4、depth6、lambda30、child5、subsample/colsample各.8、LR.05/800树、正类权重3和10。每个配置独立用更早概率重新选阈值，原cost score不再次加权，基准包含在选择中，辅助指标不做隐性否决。不预设6block或任何流程胜出，也不全量交叉所有流程×参数。

阶段2根据获胜流程每配置3（留出）/6（refit）/13（blocked）/5（forward）/21（stratified）唯一fit，8配置最多168新fit，整个campaign最多202，6进程×4线程。阶段2计划在parameter_lock.json冻结，不无限扩量；当前全部源/索引/34列cache哈希、fold/无outer label设计预检通过。小月份与随机fold映射新增约7MB，旧大缓存不复制。原生每参数/fit样本/score ID/schema/nativehash与timing验证、断点成功模型复用，不存原生weights。正常不看中间score；policy阶段全部QA后汇总再接参数阶段。最终以qa/completion.json为准，FINDINGS/policy_results/parameter_results/selected_model/timings。

无official test读取/新预测生成、Kaggle上传查分、push、额外HPO/weight grid/重采样/新特征或恢复已停单删。2026-10-24 America/New_York记录，source资料当前真实本地，不把旧public绑定新候选。


## XGB34 training/policy result review (2026-10-25)

74新拟合全部完成，最终QA通过：34流程阶段+40参数阶段（strict forward获选后每配置5模型）。固定34项无变化。共同2024Q4/2025Q1/2025Q2上的pooled score：forward254795，stratified254685，blocked254590，lastmonth refit254555，lastmonth leaveout253175。前三仅差110/205，不能宣称前推普遍最优；外层月份/特征曾被反复查看，方法/参数也依此选择，仍非新盲测。各OOF方案的full-prefix最终模型共享，主要隔离阈值来源；留出月/refit才改变训练范围。

在选中forward流程下，LR.05/800树（depth5/lambda10/child1，权重1）最好255225，较同流程基准+430、三个块均增[160,105,165]；depth6为+365但[-180,520,25]。权重3/10分别-1505/-4280且三块均降，不启用。其他参数对照也未胜LR.05/800。相同prefix1..5规模纯fit均值从76.62秒到58.21秒（约-24%），含1历史复用基准折且负载不同，不能声称严格加速基准。所选候选源models/xgb34_training_search/selected_model.json，完整FINDINGS/policy_results/parameter_results/timings。共同外层255225不与原18月六块OOF485910直接比较。

没有生成新的official-test预测/上传/查分/push，当前公开最佳仍XGB41=145385；固定本实验34项已报public145080。新的训练候选网站表现未知，全单删保持暂停，不自动扩大搜索。后续预测如用户要求，应按forward OOF阈值来源和对应拟合范围构造，不能回退六块阈值。


## Current30 temporal training/threshold experiment COMPLETE

models/xgb30_temporal_policy/FINDINGS.md:9new fits/11 exact policy-prefix reuses,4trainingx2threshold rules=8comparisons. Both QA/completion and independent post_run_audit passed;controller90801exit0/lockreleased,no failures or retraining. recent12+exact260760(+5,FP-1,onlyQ2 actually restricted),all+exact260755 baseline,all+plateau150260745(-10),recent6+exact260610(-145,period[-135,140,-150],FP-1/FN+1),decay6+exact260595(-160,all3negative,FP+32/FNsame). Fixed connected max-150 calibration platform did not improve any policy vs exact;current exact threshold .020733166486024857 all3periods,platform .020447-.020510 only2extraFP. Source/native/schema/ID/prob/hash and all12calibration curves independently revalidated,normalized half-life weights checked. Numerical research winner recent12+exact retained in registry,production30/public150945 unchanged;not independent holdout or website evidence. No additional HPO/features/test/predictions/Kaggle/push/weights sealing;no pending controller or follow-up.
