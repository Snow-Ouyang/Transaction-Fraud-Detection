# 实验阶段导航

原有目录和训练权重保留，不再建立额外封存副本。`.cbm`、`.ubj`、`.joblib`为已训练模型；相邻schema、阈值、protocol和result记录输入与条件。历史逐笔预测和部分缓存已清理，旧QA仅代表当时运行。

| 顺序 | 目录 | 阶段与结论 |
|---:|---|---|
| 1 | [core_baseline](core_baseline/) | 核心Logistic/CatBoost基线 |
| 2 | [catboost_progression](catboost_progression/) | 核心调参与第二层分组扩展 |
| 3 | [capacity_comparison](capacity_comparison/) | 扩大容量并引入XGBoost |
| 4 | [category_ablation](category_ablation/) | 删除原始category，排查跨期误报 |
| 5 | [behavior_context](behavior_context/) | 首轮历史行为和类别背景工程 |
| 6 | [leave_one_out](leave_one_out/) | 首轮精简，保留16/15项 |
| 7 | [parameter_retuning](parameter_retuning/) | 旧16/15项调参，最终提交用CBT01/XGT02 |
| 8 | [raw_tier3](raw_tier3/) | 第三层原始分组未提开发均值 |
| 9 | [selected_feature_engineering](selected_feature_engineering/) | 新增11项工程，得到27/26项 |
| 10 | [engineered_retuning](engineered_retuning/) | 27/26项容量复调 |
| 11 | [new_feature_ablation](new_feature_ablation/) | 新增项消融，保留26/25项 |
| 12 | [fine_grid_26_25](fine_grid_26_25/) | 固定26/25项的局部网格 |
| 13 | [new_context](new_context/FINDINGS.md) | 固定参数新增35项全局/个人/地理背景；联合CB61/XGB60均3/3窗提分，尚无新公开榜结果 |
| 14 | [cost_sensitive](cost_sensitive/FINDINGS.md) | 审计不平衡设置，测试score成本30:1加权；均值略降，保留未加权61/60项候选 |
| 15 | [context_ablation](context_ablation/FINDINGS.md) | 234次拟合完成；整组删20项全局频率为最佳已测试候选，CB41/XGB40均3/3窗口提高；近似持平/单删名单见结果 |

四份最终预测及原始权重位置见[outputs导航](../outputs/README.md)。公开榜与开发期结果须分开阅读，见[榜单记录](../docs/LEADERBOARD.md)。


## Earlier engineering ablation authorized (2026-10-23)

用户要求保留当前改动，回测此前两轮工程输入的冗余。`models/earlier_engineering_ablation/`固定当前CB41/XGB40、全部模型参数及原验证；第一轮现存7/5项、第二轮各10项，逐项/两轮各组/两轮联合删除，共38分支114拟合，6个并行进程、每模型4线程。保留最新15项背景，不恢复已删除输入，不改历史文件。完成后统一读取分数，避免频繁轮询。协议/预检/执行信息在该目录；不上传、不push、不调参、不机械合并单删。


## Conditional add-back authorized (2026-10-23)

用户授权当前消融完成后自动顺序执行`models/context_addback/`。先锁定本轮最佳精简模型，仅将前一轮context_ablation与本轮earlier_engineering_ablation单删近似持平、且实际已不在锁定模型中的变量列为候选。逐项、按来源轮次联合、两轮全部联合加回；相同集合去重。沿用均值±5且每窗±10的持平标准，稳定增量均值>5且至少2/3窗提高；6进程、固定参数和验证。不机械合并单项增益；候选/数量等上轮QA完成才冻结。earlier_engineering_ablation/summarize_findings.py已设置顺序调用run_addback.py，当前训练冻结文件未改，不另起重复训练。设计与筛选合成检查见该目录，不频繁读取中间分数，无上传/push/调参/封存。


## Current40/40 capacity search (2026-10-23)

前两阶段完成：早期工程消融114拟合，CB41→40删amount_excess_personal，平均+17.67至3557.75；XGB40→39删category_mean_to_personal_mean，+8.63至3561.48。随后近似持平变量加回30拟合：CB无增益保留40，XGB加回global_state_share_1d，+5.97至3567.45、2/3窗、总分仅+50，成为40项候选；8项联合加回−50.00/万笔。两阶段QA通过，均为本地开发结果，无新公开分数。

用户现授权`models/context_retuning/`，固定两模型各40项输入（比前次调参26/25净增14/15）。CB深度10/11/12×1000/1400树×L2 10/30/60；XGB深度10/11/12×1600/2200树×lambda10/30×child1/5。42配置含2复用基线，新增40配置120拟合，6进程、每模型4线程。学习率.05/.03和其他训练/验证/前期校准规则不变。完成后统一汇总，开发均值为主、另记pooled leader、六月锁定后诊断不重选。不重复训练、不频繁读取中间score、不新增特征/权重/官方test/提交/push/模型封存。


## Context40/40 search complete (2026-10-23)

`models/context_retuning/`120/120拟合完成，QA120折25,289,080行通过。所有40组新参数均未胜原基线：CB40保留depth10/1000/LR.05/L2=30，均值3557.75、pooled143510；XGB40保留depth10/1600/LR.03/lambda10/child1，均值3567.45、pooled143920。最佳新配置相对均值分别−1.44/−0.76。本轮不支持因输入增多继续加深/加树；未检验更小模型或其他学习率，不能称全局最优。

原最终QA浮点精确等号因运算顺序最大差9.1e-13失败；冻结run_search.py/manifest未改，独立finalize_results.py仅用绝对1e-9容差修复此项，所有整数score/阈值/参数和哈希仍精确复核；没有重训。FINDINGS.md/qa/float_precision_audit.json记录。状态complete，不重复运行训练；需要重做最终QA则用finalize_results.py。未提交/读取官方test/push/封存。


## Training/threshold policy screening authorized (2026-10-23)

用户要求筛选训练方式，参考更多月份阈值并训练全部标签。`models/training_policy/`固定CB40/XGB40及当前超参数，按原3个开发窗口比较最近1月/3月前推OOF阈值×留出校准月/冻结阈值后纳入校准月重训，共四流程/每模型。复用旧概率与11月/2月重训点，新增14次历史拟合，6进程，每模型4线程。预检6个原阈值精确复现；不使用训练内预测选阈值，不用未来月标签验证较早月。全部完成后读取score，锁定总体最优与refit条件下最佳阈值。随后按用户要求两个模型各用全部1,402,996笔标签最终拟合，阈值来自此前6月或4–6月前推OOF，不能在重训后用训练内标签调阈值。若总体最佳仍留出校准月，应明确报告全标签只是候选。保留当前正在生成的旧方案两CSV；不改变旧预测脚本/冻结源码。共14+2次拟合，无新HPO、特征变动、类别权重、双向CV、Kaggle上传、push或封存。outputs/submission_training_policy_20261023/保存新CSV；原方案执行session45675仍继续，勿重复启动。


## Training policy screen complete (2026-10-23)

14/14历史拟合、24策略窗口QA通过。原单月留出流程CB3557.75/XGB3567.45每万笔；单月阈值+纳入校准月重训3557.52/3562.56（−0.23/−4.90）；3月前推OOF+留出3548.45/3561.27（−9.30/−6.18）；3月OOF+重训3525.67/3562.11（−32.08/−5.34）。总体最优两模型仍原流程。全标签候选按refit下更好的单月阈值生成，不代表局部证据支持全量优于留出。CB单月refit总分+135但平均−0.23，不能混用口径声称提分。本轮未测队友双向6块OOF，不应把结论扩大为所有多月阈值无效。models/training_policy/FINDINGS.md记录；final两份完成以outputs/submission_training_policy_20261023/results.json为准。无上传/push。


## 2026-10-23 current public results and final outputs

用户截图报告旧方案CatBoost40=135310、XGBoost40=133025，距队友149210分别13900/16185，CatBoost为目前自身公开最佳。对应outputs/submission_context40_20261023/，preJune拟合/June阈值，不是全标签文件。精确提交时间/上传字节未独立核实，无Kaggle调用；记录data/leaderboard_results.json、docs/LEADERBOARD.md及archive截图。原25/26到40的跨阶段公开提升说明新增背景方向整体有效，不能归因到单独某组；本地/公开排序仍存在反转，不能仅凭本地单删就断定公开无用。深度8、raw category在新背景下、队友六块OOF尚未在当前40项条件下隔离测试，3月严格前推阈值阴性不等同否定队友方法。

training_policy全部完成：14历史+2全标签拟合，QA通过。全标签输出outputs/submission_training_policy_20261023/{catboost,xgboost}/submission_{catboost,xgboost}40_full_labels_ready.csv。CB标记19808（4.22%），XGB23076（4.91%），都不是FPR；真实public未知。原阈值与总体筛选结论保持，不用test标记率选择方案。当前不启动额外训练/提交/push。


## CatBoost factorial interaction authorized (2026-10-23)

用户选择此前建议的2×2×2实验：`models/category_frequency_depth/`固定当前CatBoost40，深度8/10×raw category开关×20全局频率整组开关。8配置含1复用baseline，新增7配置/21拟合，6进程×每模型4线程。1000树/LR.05/L2=30/seed7406、未加权loss、fit-only分类适配、原前推窗口与阈值规则不变。category开启为分类输入，频率复用严格过去float32缓存；当前40列及其他派生项保留。完整设计/冻结哈希/预检通过，不改XGBoost/旧文件。不启动融合、更多HPO、训练策略改变、官方test或提交/push/封存。全部完成后统一读取score，锁定后六月诊断不重选；报告条件增量和差异中的差异但不称统计显著。成功折复用，不重复训练。


## Autonomous feature campaign authorized (2026-10-23)

用户离开期间明确授权自主本地迭代、有含义的未用变量交叉、定期完成检查与汇总。旧“当前不启动额外训练”由本授权在新实验范围内取代；Kaggle上传/读取仍须明确要求，4/2h门槛不变，不push、不发外部消息、不封存。models/autonomous_iteration/plan.json与README.md给出阶段、恢复和停止规则。当前因子21拟合不重启；run_pipeline.py先构造审计models/unused_cross/24个交叉，等待因子QA/汇总后用CB最高均值候选+XGB当前40做6组各自/全部联合共42拟合，6进程。仅有稳定局部winner再做自然新增组条件删除，最多36追加拟合，不机械合并。每小时同线程跟进，正常保持安静/不读中间score，失败保留成功折修复恢复；各阶段完成更新MD，再执行已授权下一阶段。限定两轮完成后总结并关闭跟进。原始category/频率效果取决于组合，不把full-label阴性当所有验证方法无效，不承诺公开提分，不用test预测率调阈值。


## CatBoost因子实验完成（2026-10-23）

models/category_frequency_depth/已完成21拟合，QA复核4,425,589行。8组设计的均值/pooled赢家均为当前深度10、category关闭、20全局频率关闭的40项baseline：3557.75/万笔。深度8只改深度为−48.39，3窗全降；depth10只加频率−46.03，3窗全降；depth10同时加category和频率为−89.98，3窗全降。category无全局频率时在两个深度都严重恶化（均值分别−11196.53/−12196.67）；频率显著缓解其负效应，但联合仍未胜原baseline。差异中的差异描述强条件依赖，不是独立统计证据，不能说category无论如何永久无效，也不能据此解释队友149210的全部来源。完整条件效应见interaction_effects.json/FINDINGS.md。

原CB40参数与输入保留，不改XGBoost。自动控制器已按计划接续models/unused_cross/42拟合，使用同一CB40与XGB40基线；未读取该轮中间score。继续每小时安静检查直至完整QA后决定是否组消融。无test访问、提交、push或权重封存。


## Autonomous campaign COMPLETE / NO_STABLE_INCREMENT (2026-10-23)

已完成63新增拟合（category_frequency_depth21 + unused_cross42），两阶段QA13,276,767校准/开发行，完成审计models/autonomous_iteration/completion_audit.json通过。CatBoost因子7个新组合均不及原40项；6组24个未用变量交叉（人口年龄/性别/职业/州/人口规模/时段×类别及地理习惯）单组与全部联合在两模型全部低于baseline。全部联合CB−20.40、XGB−45.34/万笔，均0/3窗提高；最好新增CB地理习惯−15.89（2/3窗但D2−52.88）、XGB人口背景−33.23（0/3）。两模型继续保留CB40 mean3557.75/pooled143510、XGB40 mean3567.45/pooled143920。没有合格winner，按预设跳过条件组消融（0追加拟合），不盲目扩量。models/autonomous_iteration/FINAL.md是完整阶段总结。

本次NO_STABLE_INCREMENT仅限声明设计，不证明所有交叉/训练验证方式无效；未作公开提交，public champion仍CatBoost40=135310。冻结源码/协议/metrics未改，无新test预测/上传/push/封存。自动跟进automation-2已删除；controller完成且pipeline.lock已释放，勿重启。后续需要新的研究范围，不能反复通知同一结果。


## Teammate exact replay and reciprocal comparison authorized (2026-10-23)

用户明确要求原样跑队友模型并详细比较，取代此前不复刻限制，仅本实验。models/teammate_comparison/冻结ziang当前最终Notebook精确blob dfa5b7e27e637c13fbdb6404ffba0d0f5499795e（同已审阅提交），全部代码单元字节不改；数据原路径用native/工作目录只读硬链接适配。50输入、800树/depth8/LR.05/seed42/thread-1、6块OOF/原阈值/全标签最终拟合均保留；同秒和阈值问题只审计不暗改。记录本地依赖与原Python3.10/未锁依赖差异，不保证原OOF492410或public149210字节重现。

共22新增拟合：队友原样7；队友原特征/模型在我们原fit/cal/dev上3；我们的固定CB40/XGB40在同一6块OOF上各6，共12。现有我们的6个向前拟合概率复用不重训。队友-1线程顺序执行，自有OOF6进程×4线程随后执行。报告原样与互换验证口径分别的score/TP/FP/FN/precision/recall/F1/FPR/AP/ROC-AUC/logloss/Brier，每折与pooled分开，未知test真实指标不推断。所有原向前ID/阈值复核，完整QA后统一读分数。原样CSV可以生成但不上传；仍须用户明确上传并读取授权、4/2h额度检查。不push、不封存，不覆盖旧记录和模型。控制状态models/teammate_comparison/execution_context.json，勿重复启动。


## Teammate replay/comparison COMPLETE (2026-10-23 America/New_York)

22/22新增拟合与最终QA完成（UTC2026-10-24 01:15=纽约10月23日21:15），原始Notebook算法单元不改，仅数据/输出路径适配，原同秒/阈值语义保留。队友原样OOF492070，比保存492410低340；原阈值实际score与扫描声称一致，本次无tie虚高。

同六块OOF：队友492070，CB40=460220，XGB40=471080，队友6块全胜；分差31850/20990，约70%集中2024上半年。队友相对CB多TP166、少FP1390；相对XGB多TP130、少FP298，分差主要由漏报成本贡献。相同向前验证：队友平均3514.01/万笔、pooled141300；我们CB3557.75/143510、XGB3567.45/143920，三个窗口均我们胜。验证排名反转说明不能继续默认原三窗完全代表竞赛，也不证明六块双向CV无偏；我们三窗反复调参/筛特征、OOF阈值复用标签均须说明。

实际队友CatBoost L2=3/has_time=False，自己L2=30/has_time=True，双方Plain/MVS/SkipTest相同。此前仅depth8/10×category/frequency的21拟合没有覆盖队友这组参数。详细报告models/teammate_comparison/FINDINGS.md、REPORT.md、PARAMETER_COMPARISON.md，机器指标comparison_results.json。public149210/135310/133025均用户旧报告，本次无新上传/publicscore，不给复现CSV自动赋149210。原样7拟合元数据规范化和Windows spawn导入冲突已用独立恢复入口处理，保留失败日志/来源、成功10拟合未重训。当前任务complete，无后台对照拟合，勿重复启动；没有新HPO/push/原生封存。


六块OOF变量选择已启动：当前CB40/XGB40各40项单删（480拟合），随后自动锁定精简候选逐项添加队友/历史中性变量。6进程、固定参数，无提交；见[冻结设计与状态](block_feature_selection/README.md)。


最新：用户暂停大规模OOF变量消融，保留6个成功折；改为当前40项轻量化参数搜索（8配置48折），逐折记录纯训练时间。见[轻量化实验](block_lightweight/README.md)。旧消融不自动恢复。


最新：[轻量化精细搜索](block_lightweight_fine/README.md)，10配置60拟合；以前轮最佳OOF不降为门槛筛选更快模型，旧变量消融仍暂停。


最新（10月24日）：用户批准用CB7/600、XGB5/1000重启六块OOF变量单删/逐项加回，480折单删＋约630折加回，重要最终候选条件高分复核最多12折。见[速度优先变量实验](block_feature_selection_fast/README.md)；旧depth10记录不混用。


最新：[上一轮正增益变量的条件第二步](block_positive_followup/README.md)，仅15删除+64添加候选，79配置474核心拟合，固定当前40项速度基线。原全量不重复，预计4.5–6小时，无提交。


最新：[条件第三步迭代](block_positive_iteration3/README.md)，仅XGB2项独立删除，随后CB29/XGB2项正增益添加，共198核心拟合；固定最新轻量基线483335/494070，最多12折条件高分复核，无提交。


最新：[当前提交模型的EDA与全单删](current_feature_audit/README.md)。EDA完成，固定CB40/7/600和XGB41/5/1200，81配置486折评估，其中12折删除分支复用，新增474拟合；不加变量，不提交。


最新：用户中断全部单删（42成功折保留），改为[高相关/近常数联合精简](correlation_joint_prune/README.md)，CB40→34、XGB41→34，仅12新拟合；原参数和六块OOF保持，无自动恢复单删。


最新：[固定精简XGB34的训练流程/参数比较](xgb34_training_search/README.md)，不预设六块OOF最佳；5流程在共同后续时间块比较，再选中流程8参数对照。首阶段34新fit，全实验<=202，所有单删保持暂停，无提交。


## Overnight XGB feature campaign complete

models/xgb_overnight_features/FINAL.md; stop=BATCHES_EXHAUSTED; completed rounds=6; accepted=['nf_seq_last5_category_diversity', 'nf_last5_mean_regime', 'nf_seq_previous_amount_z', 'n2_person_merchant_weekend_shrunk_z']; final inputs=36; local common-future score=260310. QA passed, no official-test inference/upload/read/push/native weights. Do not restart completed controller.


## Overnight final acceptance

194 unique candidates,6 complete rounds/1410 fits; independent1410-fit post-run audit passed.32→36 inputs; local255625→260310(+4685,1.83%), block gains[1685,2780,220],FN36→11/FP485→298. See models/xgb_overnight_features/FINAL.md and completion_summary.json. Converged early after4.5h, no extra training/prediction/submission/public score. Heartbeat to be deleted after final report.

## Peer-behavior engineered additions authorized (2026-10-25 America/New_York)

User requests another meaningful feature-engineering/iteration round using previously weak raw/engineered third-tier variables combined with current inputs. models/xgb_peer_behavior/ DESIGN.md freezes40 peer-conditional behavior delta/z candidates on current public-champion35 inputs.4 peers(agebandgender/job/state/population)×5 existing behavior targets(amount logratio/last5 mean regime/last5 category diversity/cadence scale/log distance)×2 metrics,grouped by6h band,strict-past7day valid moments with20 global-band pseudo observations. Raw peer IDs/category not added as model inputs.40-feature QA passed32 real/7 same-second,20 synthetic,3 mature exact prefixes and label rejection;35 baseline260195 exactly reproduced from5 cachedprefix fits. Fixeddepth5/800/LR.05/lambda10/child1/unweighted/seed7406;pooled same future blocks primary;6process×4threads. First200fits,then only highest positive addition and remaining positive candidates retested per complete round; no automatic merging or extra batches. Session4842 active, automation xgboost every30min, do not duplicate. Plan4h SOFT dispatch budget (not hardkill guarantee), incomplete round never promoted. sources/folds/probabilities/schema/nativehash/time checkpointed; no model weights/test/prediction/Kaggle/push/HPO/weights/CatBoost. Current user-reportedpublic35=150005 unchanged; new local candidates have no public score. Delete follow-up after final QA/report. Old paused controllers stay paused.


## Peer-behavior iteration complete

models/xgb_peer_behavior/FINAL.md;2 rounds/210 fits; additions=['pb_demographic_recent_cadence_scale_delta'];final inputs=36,local score=260395,gain=+200. QA passed. No new prediction/public score,upload/readscore,push or weights. Do not restart completed controller.


## Peer-behavior final acceptance

40 unique candidates/2 rounds/210 fits converged; all210 post-run native/probability/ID/schema/source hashes and winner thresholds QA passed. One new peer36=public35+pb_demographic_recent_cadence_scale_delta; local260195→260395(+200), blocks[110,45,45],TP/FN unchanged,FP321→281. Other2 initially positive candidates became negative on winner. Newpeer36 differs from earlierovernight36(260310). Scope is current positive-only path, not global optimum. Public35=150005 remains champion; no newprediction/submission/readscore/push. Summary models/xgb_peer_behavior/FINAL.md and completion_summary.json. Follow-up to be deleted.

## Screened personal-sequence feature campaign authorized (2026-10-25 America/New_York)

User requests new personal-sequence hypotheses and explicitly excludes candidates highly correlated to existing35 inputs from addition validation. models/xgb_sequence_screened/ freezes16 order/distribution/change/cadence/repetition/path candidates; fulltrain absPearson or absSpearman>=.95 against any current numeric column OR eta>=.95 against original categorical hour/weekday/merchant => exclusion, no model fit. Pairwise min10000; no labels/test in gate. Keep original35 public150005/local260195,depth5/800/LR.05/lambda10/child1/unweighted/seed7406. Existing5prefix baseline must exactly reproduce. Retained-only single-add,max80firstfits,6process×4threads,then highest positive winner and only remaining positive candidates,until local convergence. No extra batch/HPO/weights/CatBoost/test/prediction/Kaggle/push/nativeweights. feature prep session56538 active, pipeline session18290 waitsfeature_manifest then automaticallytrain+postrun QA. Do not duplicate either. No state.json yet means still feature prep. DetailsDESIGN.md; successful fits resumable,do not read intermediate scores. Old experiments/pausedcontrollers unchanged. Need30minactivefollowup silent unchanged,meaningful stage/complete/failure only,delete when final QA/report done.


## Screened-sequence iteration complete

models/xgb_sequence_screened/FINAL.md;2 rounds/85 fits; additions=['sq_amount_order_corr10'];final inputs=36,local score=260420,gain=+225. QA passed. No new prediction/public score,upload/readscore,push or weights. Do not restart completed controller.


## Screened sequence final acceptance

models/xgb_sequence_screened/FINAL.md:16/16 passed prespecified.95 correlation gate on1402996 rows(maxall.8672,winner.4655);retained-only compliance verified.2 rounds/85fits/post-run QA passed. One new36=public35+sq_amount_order_corr10;local260195→260420(+225),blocks[40,110,75],FP321→246,FN11→12;AP/AUC/logloss slightly worse. Newlocal candidate only,publicchampion35=150005 unchanged,no newprediction/Kaggle/push. Different from previous two36 variants. Locally converged,no extra batch;follow-up to delete.

## Full public35 LOFO authorization supersedes2-feature focus (2026-10-25 America/New_York)

Latest user requests all35 independent deletions ranked by increasing score loss for noise clues. models/xgb35_full_lofo/run_lofo.py session37541 active. Baseline35=public150005/local260195 fixeddepth5/800/LR.05/lambda10/child1/unweighted/seed7406 and strict-prefix thresholds/common future3blocks.35x5=175 candidate fits,10 exact ordered-feature+params+split cachedsource fits reused,165new;5baseline reused/reproduced.6process×4threads,successfoldcheckpoint/locks,no duplicate. Ranking loss=260195-drop_score ascending,negative improves;FP/FN/blockloss andauxmetrics recorded,not hidden vetoes/no auto deletion. Source schema/prob/native/IDhashes verified,aftercomplete run audit_completion.py(readonly175fit+35metric/threshold verification). Old3prediction session41229 CtrlC exitedcode1 before any finalfit;execution_context/pause_record records scopepause,localcachedresults retained,no autorestart. No newprediction/Kaggleupload/readscore/push/HPO/weightsealing. Old priorcampaigns remaincomplete/paused. Need30minactivefollowup quiet unchanged,finalreport/delete.


## Public35 full LOFO final acceptance

models/xgb35_full_lofo/FINDINGS.md and ranking.csv sort all35 single deletions by ascending loss.165new+10reused candidate fits;postrun rechecked175fits/35thresholds+metrics/hashes,allpassed. Only drop amount_to_past_mean gains5;next losses75/90/105/120/135. Previousamount_z loss435(rank22),last5regime loss505(rank24);strongest peer_category_share6090/categorydiversity5 3905. Conditional noise/redundancy clues only,no automatic deletion/newpubliccandidate/prediction/submission. Public35=150005 unchanged;old3predictions remainpaused. Follow-up to delete.

## Nine conditional drops after amount ratio removed authorized (2026-10-25 America/New_York)

User annotation specifiesONLY9 variables:hour_sin,gap_recent_activity_scale,global_state_share_1d,weekday,merchant_speed_kmh,personal_amt_z,logamt_vs_global_category_7d,count_1h,home_merchant_km. Fixed amount_to_past_mean removed;baseline34 local260200 exactly reproduced from5 earlier full35LOFO prefix fits;each independently deleted to33inputs. models/xgb34_nine_conditional_drop/run_drop.py session82403 active,45newfits,6process×4threads;fixeddepth5/800/LR.05/lambda10/child1/seed7406/unweighted,strictpastcalibration/common3futureblocks unchanged. Rankascending loss=260200-drop_score,negative improves. No othercolumns/auto merges/extraiterations/prediction/Kaggle/push/HPO/weights. Successfits resumable;read scores afterall45/QA. Aftercompletion audit_completion.py readonlyrevalidates45fits/9thresholds+metrics. Currentpublic35=150005 unchanged;old3predictions remainpaused. Need15minquietfollowup,meaningfulcompletion/failure only,finalreport/delete.


## Nine conditional drop final acceptance

models/xgb34_nine_conditional_drop/FINDINGS.md:45fits/9thresholds+metrics/postrun source/probability/ID/schema/nativehash verified. amount_to_past_mean fixedremoved baseline34=260200. Independent dropweekday+215 to260415(3/3wins),dropspeed+70 to260270(3/3wins),othersnegative. Bestlocal33 removesamount_ratio+weekday,vsoriginal35+220;no joint weekday+speed test. Only local conditional clues,public35=150005 unchanged. No autoextra deletion/iteration/prediction/submission/push. Follow-up to delete.

## Six user-selected conditional drops authorized

Latest user annotation selectsONLYhome_merchant_km,count_1h,personal_amt_z,global_state_share_1d,gap_recent_activity_scale,hour_sin at best33baseline260415,which fixes removal amount_to_past_mean+weekday. models/xgb33_six_conditional_drop/run_drop.py session44320 active.33-input baseline5prefix fits reused andexactly reproduced;6 independent furtherdrops to32inputs/30newfits,6process×4threads,depth5/800/LR.05/lambda10/child1/seed7406/unweighted andstrictprefix/commonfuture3blocks unchanged. No testing speed orothercols,no cumulative/automaticjoint/extraiterations/prediction/Kaggle/push/HPO/weights. Rankloss=260415-drop_score ascending,FP/FN/periodloss auxiliary notveto. Inputorderedprotocol.features33 authoritative;inheritedevaluationdescription mentions original35 source only,notactualinputcount. Cachecolumns shared/successfolds resumable/lock no duplicates. Postcomplete audit_completion.py recomputes6thresholds/metrics and30fit/sourcehashes. Currentpublic35=150005 unchanged,old3predictions remainpaused. Need15minquietfollowup,finalQA/report/delete.


## Six conditional drop final acceptance

models/xgb33_six_conditional_drop/FINDINGS.md:6drops/30fit pluspostrun QA passed. Fixedamount_to_past_mean+weekday removed,baseline33=260415. Droppingcount_1h yields32 score260415,all3outer probabilities bitwise equal(maxdiff0/decisionflips0),recordedseparatelyscore_tie_candidate.json;strict-positive bestfile retains33. Otherlosses95/140/195/500/710,no positive deletion. Onlylocal candidate,not generalpredictionequivalence/public improvement;public35=150005 unchanged. No extraexperiment/prediction/submission/push. Follow-up to delete.

## Full32 LOFO supersedes unstarted3-variable trial (2026-10-26 America/New_York)

Latest user requests ALL32 single deletions and score-change ranking. models/xgb32_full_lofo/run_lofo.py session62740 active. Baseline32 removesamount_to_past_mean/weekday/count_1h,local260415 exactly reproduced from5cachedprefix fits.32independent drops to31inputs/160newfits,6process×4threads;fixeddepth5/800/LR.05/lambda10/child1/seed7406/unweighted,strictpastcalibration/common3futureblocks unchanged. Sortloss=260415-drop_score ascending;negative improves,FP/FN/periodloss auxiliary. No cumulativejoint/extraiterations/HPO/weights/officialtest/prediction/Kaggle/push/nativeweights. Three-variable trial neverstarted(no process),old3predictions staypaused. Userrequested waitforcompletionthisturn beforefinalsummary;no newheartbeat. Preserve/checkpoint successfulfits,noduplicates. Aftercomplete audit_completion.py revalidates160fits/32thresholds+metrics,then report fullranking. Currentpublic35=150005 unchanged.


Full32 LOFO final acceptance:160/160fits and independent post-run audit passed;32 thresholds/metrics,source/ID/probability/schema/parameter hashes and ranking cost decomposition rechecked. Baseline260415 retained:all32 single removals reduce score. Smallest losses category_mean_to_recent_mean5,personal_amt_z95,hour_activity_acceleration125,gap_recent_activity_scale140,hour_cos150. Largest peer__rel_category_1d6145,nf_seq_last5_category_diversity3595,amt1185. Complete ranking models/xgb32_full_lofo/FINDINGS.md and ranking.csv. Local repeatedly selected development evidence only;no automatic further deletion/prediction/submission.


Nine conditional drop final acceptance:45/45fits and independent post-run audit passed in models/xgb31_nine_conditional_drop. Fixed31baseline260410 excludes amount_to_past_mean/weekday/count_1h/category_mean_to_recent_mean. Only past_mean_amt deletion improves +5 to260415 (FP-1/FN unchanged;period gains[-25,0,30]),30inputs;remaining losses gap_recent_activity_scale55,merchant280,personal_sum_24h280,personal_amt_z330,gap_seconds430,hour_cos520,hour_activity_acceleration670,hour_sin695. Best30ties original32 score,not proven superior. No automatic combined deletion/furtheriteration/prediction/publicsubmission;publicchampion35=150005 unchanged. Source/parameters/probability/ID/schema/threshold metrics rechecked.


## 29-input full LOFO final acceptance

models/xgb30_gap_drop and models/xgb29_full_lofo completed150fits(5+145),both independent post-run audits passed. From selected30=260415,removing gap_recent_activity_scale costs215 to29baseline260200(FP+13/FN+1).29 independent further drops:gap_seconds+80 to260280,home_merchant_km+50,past_count+45,personal_std_prior+25,personal_sum_24h+20;hour_activity_acceleration-5 nearflat. Best28 remains135 below30. home distance deletion gains[35,10,5] all3periods;gap_seconds gains[45,100,-65],FP+44/FN-2. No automatic joint deletion or extraiteration;public35=150005 unchanged. Full loss-sorted ranking and QA models/xgb29_full_lofo/FINDINGS.md/results.json/qa/post_run_audit.json. Fixed parameters,strictprefix,allIDs/hashes/schema/nativeparams/thresholds/score decomposition verified. No officialtest/prediction/Kaggle/push/HPO/nativeweights. Controller session15972 exited0;do not restart.


## Full30 LOFO final acceptance

models/xgb30_full_lofo complete145new+5reused candidatefits,30 independent drops,post-run audit passed all150fits and thresholds/metrics/hashes/IDs/schema/nativeparams.30baseline260415 retained: no positive deletion. Lowest losses personal_amt_z30,past_count105,amount_to_mean_7d190,personal_ncat_24h210,gap_recent_activity_scale215,merchant225. Highest peer__rel_category_1d4615,categorydiversity3700,amt1210,previousamountz1210. Full ranking FINDINGS.md/results.json/ranking.csv;strict30baseline distinct from29conditional experiments. No further automatic deletion/iteration/prediction/submission;public35=150005 unchanged. Session36427 completed;no restart.


## XGB29 behavior campaign complete

models/xgb29_behavior_campaign/FINAL.md;stop=ALL_DECLARED_BATCHES_EXHAUSTED;7 complete rounds/1045 successfulfits. Initial29=260385 after personal_amt_z removal;accepted=['bc3_category_past_share_transition_context_z'];final30 inputs/local260755. Independent final audit passed,all gains>=200/causal/fit-only vocabulary/correlation gates verified. Historical repeated selection only,public35=150005 unchanged. No test/prediction/Kaggle/push/HPO/weights/native sealing. Do not restart completed controller.


## Behavior campaign six batches accepted; separate continuation

First6 batches208declared/189screenpassed +20conditionalretests=1045fits/7rounds,independentpostrunauditpassed. Final30local260755(+370from29),one selectedconditionalcategorybackground. Lastbatch32best0,noaddition. Session39586confirmedexit0/lockreleased. Originalclock06:31:28Z retained,~4h dispatch budget remains. Userauthorizesnewbatch:models/xgb_transition_continuation/run_pipeline.py now source-selected30 exact5prefixverified,66newfeatures in2batches42conditionalcategoryprobability/support/recency+24conditional-logamount anomalies across6origins(one/two-ordercategory,band,gap,amountdirection,previousmerchant). Noveltemporal/context/lift extensions beyondprior allhistoryMarkov. Allsynthetic/orderQApassed;fullreal/matureprefix/correlationQA gatesbeforetraining;same>=200/allremainingretest/.95/6x4/parameters. No overlap witholdprocess,old6sourcesfrozen. Initial newpreflightwrongaggregatepath fixed beforemanifest/fits,oldattemptsrc/protocol preservedqa/preflight_path_recovery. Same14:46:28Zdispatch/15:26:28Zhardlimits. Heartbeat xgb29-8 must now follownewdir,notrestartcompletedold. No test/predict/submission/HPO/push.


## XGB transition continuation complete

models/xgb_transition_continuation/FINAL.md;stop=ALL_DECLARED_BATCHES_EXHAUSTED;2 complete rounds/230 successfulfits. Initial30=260755 from first campaign winner;accepted=[];final30 inputs/local260755. Independent final audit passed,all gains>=200/causal/fit-only vocabulary/correlation gates verified. Historical repeated selection only,public35=150005 unchanged. No test/prediction/Kaggle/push/HPO/weights/native sealing. Do not restart completed controller.


## Transition continuation complete; fresh cyclic timing batch

models/xgb_transition_continuation finished42probability candidates210fits plus4of24conditionalamount retained20fits(allothers20highcorrelationexcluded). Both complete rounds allnegative best-265/-390;230fits finalindependentQApassed;30local260755 unchanged. Session72721confirmedexit0/noactive lock. Originaldispatch budget still~3h. New meaningful direction models/xgb_cyclic_continuation:48day/week timing-distribution features across person/personcategory/personmerchant,7/30days;phase mismatch,kernel surprise,concentration andcenter/concentration drift;fills gap beyondcurrenthourcoding/nightshare/amountconditionalcounts.30baseline2607555prefix exactverified frombehaviorselectedsource;new synthetic/orderQApassed,fullreal/prefix/correlations before fits. Same>=200/allremainingretest/.95/6x4/parameters,original14:46:28Zdispatch/15:26:28Zhardlimits. Newcontroller started afterprevious exited;heartbeat xgb29-8 now followcyclicdir. No source overwrite/retrain/test/predict/Kaggle/push/HPO.


## XGB cyclic continuation complete

models/xgb_cyclic_continuation/FINAL.md;stop=ALL_DECLARED_BATCHES_EXHAUSTED;1 complete rounds/240 successfulfits. Initial30=260755 from first campaign winner;accepted=[];final30 inputs/local260755. Independent final audit passed,all gains>=200/causal/fit-only vocabulary/correlation gates verified. Historical repeated selection only,public35=150005 unchanged. No test/prediction/Kaggle/push/HPO/weights/native sealing. Do not restart completed controller.


## Cyclic timing complete; final familiar-area batch

models/xgb_cyclic_continuation finished48retained/240fits allnegative(best-225),finalindependentQApassed;30score260755 remains.87969confirmedexit0/lockabsent. Originalbudget~2hremaining;new directorymodels/xgb_spatial_continuation/run_pipeline.py uses exactsame30baseline,36newfamiliar-area density features(previous20/100/7d/30d andsamecategory/merchant),kernel-density/withinradius/recencyweight/contrasts. Extends singlehome/previouspoint/centroid/oldnearest10 to multimodal familiarareas,notrawID/location input. Synthetic/orderQApassed;fullreal/prefix/correlationgate beforefits;fixedparameters/6x4/>=200/allremainingretest/original14:46:28Zdispatch15:26:28Zhard. No duplicates/oldsourcechanges/test/prediction/submission/HPO. Heartbeat xgb29-8 follownewspatialdir.


## XGB spatial continuation complete

models/xgb_spatial_continuation/FINAL.md;stop=ALL_DECLARED_BATCHES_EXHAUSTED;1 complete rounds/180 successfulfits. Initial30=260755 from first campaign winner;accepted=[];final30 inputs/local260755. Independent final audit passed,all gains>=200/causal/fit-only vocabulary/correlation gates verified. Historical repeated selection only,public35=150005 unchanged. No test/prediction/Kaggle/push/HPO/weights/native sealing. Do not restart completed controller.


## Autonomous feature campaign final acceptance (2026-10-26)

统一结论：[CAMPAIGN_FINAL.md](models/xgb29_behavior_campaign/CAMPAIGN_FINAL.md)（models/及docs/内链接请按根路径定位）。10批358项设计、39初筛排除、319项首次单加及20条件复测，1695拟合/11完整轮；4目录最终独立审计通过，统一验收重新核对731个冻结来源/缓存哈希。唯一新增bc3_category_past_share_transition_context_z，29项260385→30项260755（+370，逐期140/180/50，FP−14/FN−2）。后三类延续无≥200增益。训练约7小时提前耗尽已设计批次，剩余派发时间不足90分钟，不凑时长盲训；原8–9小时预算未重置。所有session39586/72721/87969/71495已确认exit0、锁释放；不要重启或再派发。公开35项150005保持，最终新30项仅本地候选，无新预测/officialtest/Kaggle/push/HPO/权重封存。完整来源/失败前训练修复/敏感性局限见统一MD与CAMPAIGN_SUMMARY.json。跟进即将删除，不再重复通知。


## Current30 bounded retuning COMPLETE

models/xgb30_small_retune/FINDINGS.md/results.json/selected_model.json:13configs,60new+5reusedfits,independent final audit passed65fits/13thresholdmetric recomputations/fixedordered30/nativeparameters/IDs/schema/probability/source hashes. All12new configs below260755 baseline(depth5/800/LR.05/lambda10/child1/unweighted/seed7406/originalforward calibration). Bestnew depth6lambda20=260565(-190;period[-165,-10,-15]);depth4lambda10-550;n1000LR.04-555;child3-1125;n600LR.06-1595. Baseline retained,no broader automatic search. Purefit timing recorded,baseline reusedfromolderload/notisolatedspeedbenchmark. Report-only CSV constructor duplicateid error occurredAFTERall60fits;independent finalize_results.py repairedruntime report field candidate_id,keptfrozen run_search.py/oldfailurelogs,all60result hashes unchanged andfinal auditpassed,no fitsrerun. pipeline56058exit1(reporterror),finalizer20470exit0,lockreleased,noactivetraining. Usefinalize_results.py ifreportrebuildneeded,notpipeline restart. Local repetitive-development evidence only;notglobaloptimal/public. No newfeatures/test/prediction/Kaggle/push/weights/native sealing.


## Current30 submission ready (2026-10-26)

outputs/submission_xgb30_context_forward_20261026/xgboost/submission_xgboost30_context_forward_ready.csv:469843rows/4587333bytes/DummyIDorder/ID,is_fraudbinaryinteger QApassed. Fixed30/d5/800/LR.05/lambda10/child1,unweighted;all1402996labels onefinalfit45.67s,strictfiveprefixcalibration threshold.020733166486024857(calibration425190 distinctlocalouter260755).12629flags(2.688%,NOTFPR),publicunknown. Exacttrainingprefix selected3+conditionalcontext,42independentcontextspots12same-second/3maturefuturecuts/80toy/order/labelrejectQApassed. Extra float32inputcast stopped firstattempt BEFOREfit;original category_past_share float64 restored via independent recoveryentry,source/log kept,tolerancesnotrelaxed,0successfulfitsrerun. Originalowncontextprefix audit explicitlyreusedafter exactsourcehashchecks. Recovery22668exit0;finalCSVhasha1b561e11cdcf0567e7b5699c9b4c154fd6ebb722b7a24de4f4c52f4ff359858. No nativeweights/Kaggleupload/read/push. Existingpublic35=150005 unchanged. Both scripts andQA trace retained;do not restart completedprediction.


## Public-champion30 full LOFO COMPLETE

models/xgb30_context_full_lofo/FINDINGS.md/results/ranking.csv andqa/post_run_audit.json:30independent drops,145new+5exactreusedcandidatefits,all150candidatefolds/30thresholdmetrics/fixedfeatures/parameters/native/ID/probability/schema/hash finalQApassed. Baseline260755 retained;all30dropsnegative gains. Smallestloss personal_std_prior340(score260415),bc3context370,hour_activity_acceleration385;speedloss930(score259825),3periodloss[660,215,55],deleteFP+156/FN+1(addback reverses). Largestpeerrelcat5225/diversity3155. No automaticextra deletion/joint/HPO/prediction/Kaggle/push. Public30=150945,userreportedleader156465/gap5520,sourceusernotindependentquery;actualuploadtime/bytesunknown. Prior speedpreflight superseded withouttraining,coveredbycurrentfullbranch andcoverage.json. Session38190exit0/lockreleased,do not restart. Currentbestproduction30unchanged;this islocaladaptive selection evidence.


## XGB population/network campaign complete

models/xgb_population_network/FINAL.md;stop=ALL_DECLARED_BATCHES_EXHAUSTED;2 complete rounds/330 successfulfits. Initial30=260755 from first campaign winner;accepted=[];final30 inputs/local260755. Independent final audit passed,all gains>=200/causal/fit-only vocabulary/correlation gates verified. Historical repeated selection only,public30=150945 userreported unchanged. No test/prediction/Kaggle/push/HPO/weights/native sealing. Do not restart completed controller.


## Population/network campaign final acceptance COMPLETE

models/xgb_population_network/FINAL.md/completion_summary.json/qa/post_run_audit.json:66declared/all66passed correlation+causalQA,330fits/2complete rounds,all66singleadds negative. Composition48bestmerchant1dHHI-190,network18best30d supportedneighborfraction-495(3period[-370,-130,5]). No additions;current30local260755/public150945 userreported remains. All330fit probabilities/IDs/schema/native params/hashes and66candidate threshold/metric recomputations QApassed. Sourcefeatures/config/pooled baseline unchanged. Session6665confirmedexit0,lockreleased,normalcompletion~1h51 afternewbudgetstart;two finitebatchesexhausted,no needfill6hlimit. No errors/retraining/test/predictions/Kaggle/push/HPO/weights/native sealing. Follow-up automation-2 todeleteafterfinalreport;do not restartcompleted controller.


## Current30 error distribution analysis COMPLETE (read-only)

models/xgb30_error_analysis/FINDINGS.md and INTERPRETATION.md:720005outerrows exactscore260755/TP5259/TN714497/FP239/FN10. All30inputs profiled,249errors matched to sameclass/fold then category/band/amount controls(exclude samecustomer;236level1/5level2/8level3),raw/matched rank effects/missingness/context denominators/output margins.9of10FN amount18.86-23.17,9outputs<.1threshold,noFN within.5-1threshold;allFN personalhistory378-2482/0unknownmerchant. FP recentmeanregime/categorydiversity elevated aftermatching;86FP at1-2threshold/22p>=.5/5p>=.9. Criticalsupportaudit:6categories onlyfraud inouter3blocks(3803/5269=72.18%),10FN allmixed8categories. RawCSV all1402996 ID/label/category/time matchescache;normalclassstructure trulychanges fromJan-Jul2024(allnormalin6cats) toOct2024-Jun2025(nonein6),Aug-Septransition. No labelmisalignment;notproofsourcefraudmechanism/publicgap. Read-onlymapsidentify small-amount andlegitspendingshift hypotheses;no newtrain/thresholdsearch/featurechanges/test/predictions/Kaggle/push. FPRunknownmerchant.0634%vsseen.0321%,19FPonly;notdominantcause. InitialreportformatNone-denominator errorrepaired toNA,oldsource/log archived,no model execution. Histories/reuseddev selection andFNn10 limitations explicit.


## Error-driven independent single-add complete

models/xgb_error_driven_single_add/FINAL.md;stop=SINGLE_ADD_COMPLETE_NO_AUTOMATIC_ITERATION;1 complete rounds/120 successfulfits. Initial30=260755 from first campaign winner;accepted=[];final30 inputs/local260755. Independent final audit passed,all gains>=200/causal/fit-only vocabulary/correlation gates verified. Historical repeated selection only,public30=150945 userreported unchanged. No test/prediction/Kaggle/push/HPO/weights/native sealing. Do not restart completed controller.


## Error-informed single-add final acceptance

models/xgb_error_driven_single_add/FINDINGS.md and ranking.csv:24 declared/all24 QA+correlation passed,120/120 fits and independent post-run audit passed. All24 gains negative(range -175 to -1060);best ef_small30_24h_small_samecategory_share=260580(-175),period[-120,-25,-30],FN unchanged10,FP239->274. No additions;original30/local260755/public150945 userreported retained. Controller72194 exited0/lockreleased;one-round scope complete,no automatic iteration/joint/prediction/test/Kaggle/HPO/push.


## Current30 temporal training/threshold experiment COMPLETE

models/xgb30_temporal_policy/FINDINGS.md:9new fits/11 exact policy-prefix reuses,4trainingx2threshold rules=8comparisons. Both QA/completion and independent post_run_audit passed;controller90801exit0/lockreleased,no failures or retraining. recent12+exact260760(+5,FP-1,onlyQ2 actually restricted),all+exact260755 baseline,all+plateau150260745(-10),recent6+exact260610(-145,period[-135,140,-150],FP-1/FN+1),decay6+exact260595(-160,all3negative,FP+32/FNsame). Fixed connected max-150 calibration platform did not improve any policy vs exact;current exact threshold .020733166486024857 all3periods,platform .020447-.020510 only2extraFP. Source/native/schema/ID/prob/hash and all12calibration curves independently revalidated,normalized half-life weights checked. Numerical research winner recent12+exact retained in registry,production30/public150945 unchanged;not independent holdout or website evidence. No additional HPO/features/test/predictions/Kaggle/push/weights sealing;no pending controller or follow-up.


## Latest disk cleanup supersedes historical cache/weight retention

User explicitly requests per-stage best only,MD exploration/formula records,and no discarded-variable values. outputs/workspace_cleanup_20261026/README.md and deleted_files.jsonl:9181 files/26956918662 bytes removed,free10099060736->37072420864;285 raw/protected SHA256 unchanged. Native nonwinner search weights,nonwinner per-row predictions,unused NPY and all unprotected PKL feature caches removed. Best original run folders retained per docs/STAGE_BEST_MODELS.md;candidate feature formulas/operations catalog in docs/FEATURE_EXPLORATION_ARCHIVE.md;allsource/MD/smallJSONmetrics/locks/QA preserved. Canonical current30 numeric/categorical arrays +ID/y/fold/month retained at original paths,configs/current30_inputs.json indexes precise hashes. No model execution/copies/newsealing. Historical full manifests intentionally not rewritten;old QA success is historical,full old verifiers/replay may need regenerated removed intermediates. Do not auto restore/retrain old campaigns or claim weights exist for stages that never stored them. Read per-directory CLEANUP_20261026.md before reuse. CurrentCB complete prior to cleanup,155fits/31recomputedmetrics independentQApassed,session22941exit0/lockreleased/followupcatboost30deleted;baseline andbestdrop five-prefix probabilities retained,nonwinner prediction binaries removed afterQA. CB30baseline256715(FP87/FN42),dropmerchant258130(+1415),drophour257535(+820),droppersonal_sum_24h257465(+750);allotherdropsnegative. XGB30/local260755/public150945 unchanged,no auto combineddeletion/test/prediction/Kaggle/push.


## CatBoost29 d7/600 full LOFO COMPLETE

models/catboost29_d7n600_lofo/FINDINGS.md/results.json/ranking.csv:150fits and independent30candidate QApassed. Fixed29nomerchant baseline258010(FP218/FN29),old same29d8/800258130(-120).16positive singledrops;bestpersonal_std_prior->28score259480(+1470,period[330,975,165],FP254/FN18);hour+1285,amount_to_mean_7d+985,hour_sin+945,global_state_share_1d+895. No joint deletion. Baselinepurefit observed88.91s vsold236.29s (~62.4% reduction;differentbatchload notisolatedbenchmark). All150fits finished beforevalidationfailure:allnumeric hourdrop nativeomits has_time/counter_calc_method butconstructorTrue/SkipTest recorded. Frozen source/oldfailures kept;independentmetadata recovery onlyhandles these omittedkeys whennocategorical,allother checks unchanged,150result hashesunchanged,0retraining. Initialmetadataattempt/logarchived qa/metadata_recovery_initial;finalrecovery29400exit0,original26110exit1metadata,lockreleased. PostQA cleanup140nonwinner scoreNPZ,keepbaseline+best10compactprob,allMD/code/smallJSON/schema/native/oldmanifest/QA retained,qa/post_cleanup passed. Wholeoldverification needsremovedintermediates,notfreshreplayaftercleanup. OriginalXGB30/local260755/public150945userreported remains,noextraHPO/features/weights/test/predictions/Kaggle/push/nativeweightsealing. Follow-upcatboost29todeleteafterfinalreport.


## XGB30 historical7 add-back COMPLETE

models/xgb30_pruned_addback/FINDINGS.md/ranking.csv:35newfits+5baseline reuse and8metric/threshold/native/ID/schema/fit-onlyvocab/hash independentauditpassed,session79591exit0/lockreleased. Baseline260755 retained:has_customer_history0(all5prefixprobabilitybitwiseidentical,maxdiff0),amount_excess_personal-155,peer__rel_state_1d-305,amount_excess_category-595,personal_nmerch_24h-605,seconds_same_category-730,amount_to_shrunk_category_mean-765. No positives/union/productionchange,public150945userreported unchanged,adaptive-localonly. AfterQA35ownnonwinnerNPZ+2unselectedownNPYdeleted withhash/byte/log,externalbaseline5hashesunchanged/CBshared5columnsuntouched,codeMDsmallJSONnativeparametersschemahistoricalQA/manifest preserved,oldfullreplayneedsregenerationnotfreshvalidationaftercleanup. No modelweights/retraining/test/prediction/Kaggle/push/HPO. CB40backwardongoinguninterrupted,do not deleteitsfollowup. XGBfollowupxgb30todeleteafterfinalreport.


## Latest post-prune add-list extension authorized (does not alter active deletion)

User explicitly authorizes afterCBpruningfinished:missingcurrentXGB30features union historical XGB engineered positive-but<200features independentadd. models/catboost_postprune_additions/candidate_pool.json/README/plan/execution_context andmodels/catboost40_backward/continuation_authorization.json freeze sources. Audited9completed strictforwardfeaturecampaigns:17features maxhistoricalsingle-addpooledgain in(0,200),exactly200excluded;18features hadsomeweakroundbutelsewhere>=200 documentedexcludedfromstrictweakpool (XGBcurrentinputs stillcoveredbyoriginaldifference).No mixingdrop/group/meanper10000gains. PriorNFcampaignnotallused200rule,so do not claimallwerepreviouslyrejectedby200. CurrentCB40missing10XGBvariables plus17=>initial27union;finalactualpool dependsfinalslim afterbackwardloss>200andfullQA. SameCBparams/priorcal/commonouter/finalslim5prefixreuse;one independentaddroundonly,notiterativebest-add ormechanicalunion;200nothiddenCBaddveto. No runtimeprune/source/params/next-roundchanges,no extratrainingnow. Autoheartbeatcatboost40-200updatedsame20min ACTIVE tofinishbackward,fullaudit+summarize,THENimplement selected-onlycached originalformulaQAandrunnewfiniteadditionstage,newsessionrecordandpromptupdate,deletefollowuponlyafterbothstagesfinished. Oldonce-dropaddcontrollerremainscancelled. Baselinefinalslimnotbestpath,keepbothcomparison. No globalPKLrestore/irrelevantcachedcols/test/predictions/Kaggle/push/HPO/weights/newformula/nativeweights;sourcecode/spec/hash/historyconditionalgainsretained,nomodelresultoverclaim.


## Latest post-prune flow update:greedy add>=200,40minchecks

User overrides one-round add protocol:after backward termination+fullQA,models/catboost_postprune_additions must sequentially single-add highest pooledgain>=200 eachcomplete round(including exactly200),then refit/retest ALL remaining eligible candidates until bestgain<200 orpool exhausted. Gains relative current round baseline,not cumulative-original/website. Only one accepted atatime,no mechanical union,no hidden per-window veto;ties frozen candidate order. Candidate pool strict17historical weakpositives union currentXGB30 missingfinalCB remainsunchanged. Previous plan/README archived qa/pre_start_flow_v1 before anypostprune training;plan/README/continuation authorization updated. Current backwardsource/round/candidates/params untouched;backward step-loss200 stillapplies. Follow-upcatboost40-200 now40minutes(not20),healthyunchanged quiet. Finaladd stageindependentaudit mustreplayallrounds/fullremainingpools/gain>=200andstop,reuseacceptedbaselinefolds,retainwinners andlocalprovenance. No newfeatures/HPO/weights/test/predictions/Kaggle/push/sealing.


2026-10-27: CatBoost40 backward complete: 40->32,253345->256110;9 rounds,324 candidate sets,1625 total fits, independent audit passed. Rejected final deletion home_merchant_km gain -365. Postprune additions running session22155: 31 candidates (14 XGB difference +17 weak-positive), all17 restored NPY hashes exact and causal QA passed. Reuse final32 five prefixes; greedy highest gain>=200 then retest all remaining. No new public score.

2026-10-27 USER FLOW SWITCH: stopped postprune round3 and all6workers; rollback nf_person_cell_shrunk_z to34/259565. Preserve completed round2 all29 scores/145fits. New catboost_peer_expanded71 candidates=29reuse+42teammate;210newfits first round; preparation47562,pipeline24689. Do not resume old controller.


2026-10-27 CatBoost35 validation/parameter screen complete: 5 policies and 6 configurations, 59 new fits/6 reused. Forward OOF d7/600/L2=30 baseline 259850 best, all six alternatives lower; independent audit passed. See models/catboost35_validation_search/FINDINGS_AUDITED.md. Local repeated-selection development scores, not public results.


2026-10-27 XGB30 teammate single-add complete: 48 candidates, 240 new fits,5 reused; independent 49 threshold/metric set audit passed. No positive candidates; seven ties, best score260755. User-reported public XGB30=150945 remains. Original teammate histories use earlier-row same-second semantics. Full ranking models/xgb30_teammate_single_add/FINDINGS.md. Local adaptive score not public/holdout. 240 nonwinner own scores removed after QA; external baseline and teammate columns retained.

- `xgb30_targeted_context/`: completed strict-forward three-candidate single-add study; no positive gain, original XGB30 retained. See `FINDINGS.md` and `qa/post_run_audit.json`; candidate probability files were cleaned after audit as recorded in `qa/post_cleanup.json`.

- `xgb30_depth8_existing_add/`: depth8 XGB30 baseline and five previously measured individual teammate-variable additions; audit passed, best conditional addition remains below original depth5 baseline. See `FINDINGS.md`.

- `xgb30_depth8_catboost_union/`: completed user-requested 44-column CatBoost46 difference jointly added to depth8 XGB30; `FINDINGS.md` and independent QA, 74-input union below both original XGB baselines locally.

- `xgb30_depth8_catboost_single_add/`: 44 independent additions, 195 new folds and 5 reused audited summaries; see FINDINGS.md and cleanup provenance.
