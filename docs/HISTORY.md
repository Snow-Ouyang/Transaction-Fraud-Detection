> 本页保存整理前的根目录 README。文中的“当前”和文件保留情况反映当时状态。最新结果见 [final/](../final/README.md)。

# Transaction Fraud Detection

ISYE 7406 欺诈检测竞赛。目标为 `score = 50×TP − 100×FN − 5×FP`。工作区现以阶段记录、代码和已知竞赛结果为主；已取消模型封存，不再建立额外模型副本或统一封存入口。

## 已知提交结果

最新公开榜（2026-11-07用户文字报告）：**XGBoost32序列模型、L2=5为151,190**，较原XGB30的150,945提高245，成为当前自身公开最佳。对应[预测文件](../outputs/submission_sequence32_lambda5_20261107/submission_xgboost32_sequence_lambda5_ready.csv)。该方案使用原XGB30历史打分构造异常强度与距今时间，第二阶段固定32项输入；本地前推score261195，较原30项提高440。公开结果支持完整方案，新增序列、正则化与阈值的分项贡献仍待隔离。用户要求当前只调整研究方向，后续实验暂缓。[榜单记录](../docs/LEADERBOARD.md)。

2026-10-22由用户截图及消息提供，公开榜约使用30%官方测试数据，隐藏榜未知。

| 模型 | 输入数 | 已选参数，深度均为10 | 公开榜score | 提交CSV |
|---|---:|---|---:|---|
| CatBoost16 | 16 | 800树，LR0.05，L2=30 | −60,685 | [文件](../outputs/submission_previous_baselines_20261022/catboost16/submission_catboost16_ready.csv) |
| CatBoost26 | 26 | 1000树，LR0.05，L2=30 | −40,120 | [文件](../outputs/submission_catboost26_final_20261022/submission_catboost26_ready.csv) |
| XGBoost15 | 15 | 1200树，LR0.03，lambda30，child5 | **26,550** | [文件](../outputs/submission_previous_baselines_20261022/xgboost15/submission_xgboost15_ready.csv) |
| XGBoost25 | 25 | 1600树，LR0.03，lambda10，child1 | **22,420** | [文件](../outputs/submission_xgb25_final_20261022/submission_xgboost25_ready.csv) |

四份CSV每份约4.6MB，合计约18.3MB，均保留。每份469,843行，字段为`ID,is_fraud`，ID顺序与Dummy样例一致。四份训练权重原文件合计约79MB，仍在原输出目录；未额外封存。精确参数、阈值、文件哈希及截图来源见 [榜单记录](../docs/LEADERBOARD.md) 与 [机器可读结果](../data/leaderboard_results.json)。

四模型均使用截至2025年5月底的1,315,218行训练，6月87,778行仅校准阈值，之后没有回填重训。测试标记率18.95%–30.01%，明显高于6月校准期；标记率不是误报率。开发期改善没有稳定转化为这三份公开榜结果，不能只依据既有开发窗口继续增加复杂度或特征。

队友另推送`ziang`分支，用户报告公开榜 **149,210**。已完成[静态源码审阅](../reviews/ziang_b7861562/REVIEW.md)：最终Notebook使用较浅CatBoost及全局近期频率/金额背景、50项输入和六折月块OOF。该结果尚未在本地复现，也未核实具体CSV与榜单分数的绑定；没有重训、合并或覆盖现有工作。

随后按用户要求不复刻整体方案，单独构造缺少的35项背景并加入我们的模型，固定参数及原向前验证，完成30次拟合。联合候选CB61/XGB60的开发平均score分别为3511.79/3500.76每万笔，较各自旧baseline增加482.04/413.75，均3/3窗口提高；新增个人历史为最强单组，全局频率与类别金额基准也有效，地理组单独降分。它们尚无新公开榜结果。[本轮结论](../models/new_context/FINDINGS.md)

又按score成本比例30:1测试训练类别加权，固定61/60项及其他参数，完成6次拟合。CatBoost/XGBoost平均分分别−6.85/−4.45每万笔，暂保留未加权候选。此前两模型均未启用训练类别权重或类别重采样，score用于阈值和候选选择；本轮是独立的成本敏感训练对照。[设置审计与结果](../models/cost_sensitive/FINDINGS.md)

2026-10-23已完成新增35项的单删/四组删除，共234次拟合。两模型最佳已测试方案都是删除全部20项全局频率输入：CB61→41，开发平均3511.79→3540.08/万笔（+28.30）；XGB60→40，3500.76→3552.85（+52.09），均3/3窗口提高。个人历史组整体删除明显降分。精确候选与完整单项/近似持平名单见[消融结论](../models/context_ablation/FINDINGS.md)；不能把单项可删集合机械合并。这些候选尚无公开榜结果，未新增训练权重副本或提交文件。

## 已完成阶段

1. **EDA**：数据质量、不平衡、类别×时间结构、变量关联及训练/测试差异。[EDA要点](../eda/README.md)
2. **变量分层**：核心、拓展和暂缓变量；标识符仅用于对齐和历史匹配。[变量层级](../docs/FEATURE_TIERS.md)
3. **第一、二层建模**：Logistic、CatBoost、XGBoost，比较扩展组，删除跨期误报严重的原始category。
4. **特征工程与精简**：严格历史金额、频次、类别背景；消融得到旧16/15项和新26/25项；完成调参与局部网格。[完整进展](../docs/PROGRESS.md)

历史实验代码、参数、阈值、汇总指标、原始训练权重和QA记录保留在原目录。[阶段导航](../models/README.md)

## 目录与整理规则

| 位置 | 用途 |
|---|---|
| `fraudTrain.csv` / `fraudTest.csv` | 原始CSV，Git LFS，未改动 |
| `eda/` | EDA代码、统计表与要点 |
| `models/` | 各阶段实验，原路径保留；不再复制整套模型 |
| `outputs/` | 四份提交文件、原始权重、关键预测记录及整理日志，本地保留 |
| `docs/` / `data/` | 阶段进度、验证规则、榜单与模型关键数据 |
| `scripts/` | 数据校验与历史运行代码，见[入口说明](../scripts/README.md) |
| `archive/` | 既有展示材料、用户截图、维护记录；新增模型封存副本已移除 |

已清理历史逐笔预测、部分旧特征缓存和重复文件，保留汇总结果及训练权重。旧QA“通过”是当时执行记录，不能当作整理后重新执行的证明；部分旧脚本需要重建已清理缓存。此次整理没有再次训练、预测或跑模型验证。[整理说明](../docs/WORKSPACE.md)

`configs/current_models.json`仍是最初发布的16/15项、500树复现基线，不是上表新参数。旧16/15项调参结果见`models/parameter_retuning/selected_models.json`；新26/25项参数见`models/fine_grid_26_25/selected_models.json`。

新增报告以Markdown/JSON为主。大型生成文件、输出、截图及本地维护记录不上传Git。此次没有执行Git push或Kaggle上传；榜单结果来自用户手动提交后的截图和消息。后续仅在用户明确要求“上传并读取分数”时提交，按用户给定的每两小时最多4次限制核查额度，避免浪费机会。XGBoost15比25的公开榜高4,130，待正在运行的消融完成后再统一分析本地/榜单排序差异。

当前继续开展[此前两轮工程变量的条件消融](../models/earlier_engineering_ablation/README.md)：以41/40项为基线，6进程、38分支/114拟合，固定超参数与验证；此前结果全部保留。

当前输入为CatBoost40/XGBoost40，完成早期变量消融与条件加回；开始[固定40/40输入的容量搜索](../models/context_retuning/README.md)，6进程、120次新增拟合，保留旧基线。

40/40项容量搜索已完成120次拟合和QA，两模型均保留原参数，所有新增网格配置未超过基线。[结论](../models/context_retuning/FINDINGS.md)。

正在固定40/40输入比较[阈值月份与训练覆盖流程](../models/training_policy/README.md)：1月/3月前推OOF×留出/纳入校准月重训；14次历史筛选拟合后生成全标签候选，保留旧方案输出。

当前新增[CatBoost深度×category×全局频率交互实验](../models/category_frequency_depth/README.md)，完整8配置、21次新增拟合；其他模型与训练策略保持。

用户报告CatBoost40全标签版公开132905，比原版135310低2405；当前公开最佳仍保留原版。XGBoost全标签分数尚未报告。

用户离开期间已安排[自主交叉特征迭代](../models/autonomous_iteration/README.md)，同线程每小时安静检查，完成当前因子实验后自动接续6组交叉增量，再按证据条件消融；无自动提交。

CatBoost深度/category/频率21次因子拟合已完成QA，所有新增组合未超40项baseline；频率缓解category的负效应但联合仍降分。[交互结论](../models/category_frequency_depth/FINDINGS.md)。24项新交叉的42拟合已自动接续，结果待完整QA。

自主交互/交叉特征研究已完成63次拟合和QA，未找到稳定新增量，继续保留当前40/40项模型；无条件消融追加或新提交，定时跟进已关闭。[最终总结](../models/autonomous_iteration/FINAL.md)。

当前开始[队友原样复现及同口径模型对比](../models/teammate_comparison/README.md)：原Notebook逐单元不改、双向验证口径对照，共22新增拟合，无自动提交。

[队友原样复现及双向验证对比](../models/teammate_comparison/FINDINGS.md)已完成22新增拟合与QA：队友六块OOF领先，但我们在相同向前窗口领先，存在验证排名反转；实际L2/has_time等配置差异也已记录。没有新公开提交。


当前新增两份未提交候选：六块OOF选阈值 + 全标签单模型，固定CB40/XGB40特征和参数，复用已完成概率，0新增拟合；完整QA通过。网站分数未知，旧公开最佳不变。见[预测文件与方法](../outputs/submission_block_oof40_20261023/README.md)。


六块OOF变量选择已启动：当前CB40/XGB40各40项单删（480拟合），随后自动锁定精简候选逐项添加队友/历史中性变量。6进程、固定参数，无提交；见[冻结设计与状态](../models/block_feature_selection/README.md)。


最新：用户暂停大规模OOF变量消融，保留6个成功折；改为当前40项轻量化参数搜索（8配置48折），逐折记录纯训练时间。见[轻量化实验](../models/block_lightweight/README.md)。旧消融不自动恢复。


最新：[轻量化精细搜索](../models/block_lightweight_fine/README.md)，10配置60拟合；以前轮最佳OOF不降为门槛筛选更快模型，旧变量消融仍暂停。


最新（10月24日）：用户批准用CB7/600、XGB5/1000重启六块OOF变量单删/逐项加回，480折单删＋约630折加回，重要最终候选条件高分复核最多12折。见[速度优先变量实验](../models/block_feature_selection_fast/README.md)；旧depth10记录不混用。


最新：[上一轮正增益变量的条件第二步](../models/block_positive_followup/README.md)，仅15删除+64添加候选，79配置474核心拟合，固定当前40项速度基线。原全量不重复，预计4.5–6小时，无提交。


最新：[条件第三步迭代](../models/block_positive_iteration3/README.md)，仅XGB2项独立删除，随后CB29/XGB2项正增益添加，共198核心拟合；固定最新轻量基线483335/494070，最多12折条件高分复核，无提交。


最新两份预测已完成：[最高本地OOF分数候选](../outputs/submission_oof_best_20261024/README.md)，CB40(7/600)与XGB41(5/1200)，全标签拟合+冻结六块OOF阈值，各4.6MB/469843行，QA通过；未上传，网站分数未知。


最新用户公开榜：XGBoost41（selected OOF best）**145385**为当前自身最佳，CatBoost40为141160；距队友报告149210差3825/8050。来源用户截图，未独立查分，隐藏榜未知。见docs/LEADERBOARD.md。


最新：[当前提交模型的EDA与全单删](../models/current_feature_audit/README.md)。EDA完成，固定CB40/7/600和XGB41/5/1200，81配置486折评估，其中12折删除分支复用，新增474拟合；不加变量，不提交。


最新：用户中断全部单删（42成功折保留），改为[高相关/近常数联合精简](../models/correlation_joint_prune/README.md)，CB40→34、XGB41→34，仅12新拟合；原参数和六块OOF保持，无自动恢复单删。


高相关/近常数联合精简已完成：CB40→34本地OOF下降9040，XGB41→34下降8395，未采用；原公开提交模型保留。全单删仍按用户要求暂停。详见models/correlation_joint_prune/FINDINGS.md。


用户要求的[两份精简34项预测](../outputs/submission_pruned34_20261024/README.md)已生成并QA通过，各469843行/约4.6MB；全标签拟合+各自冻结OOF阈值，未提交，原40/41项公开最佳不变。


最新精简34项公开结果（用户截图）：XGB145080、CB139000；分别比最新未精简版本低305/2160。当前公开最佳仍XGB41=145385，距队友报告149210差3825。


最新：[固定精简XGB34的训练流程/参数比较](../models/xgb34_training_search/README.md)，不预设六块OOF最佳；5流程在共同后续时间块比较，再选中流程8参数对照。首阶段34新fit，全实验<=202，所有单删保持暂停，无提交。


固定XGB34的训练方式与参数对照已完成（74新拟合，QA通过）：共同后续区间前推OOF小幅领先；LR.05/800树进一步+430且3/3块提升，类别权重3/10均不利。新候选未预测/提交，结果models/xgb34_training_search/FINDINGS.md。


## Overnight XGB feature campaign complete

models/xgb_overnight_features/FINAL.md; stop=BATCHES_EXHAUSTED; completed rounds=6; accepted=['nf_seq_last5_category_diversity', 'nf_last5_mean_regime', 'nf_seq_previous_amount_z', 'n2_person_merchant_weekend_shrunk_z']; final inputs=36; local common-future score=260310. QA passed, no official-test inference/upload/read/push/native weights. Do not restart completed controller.


## Overnight final acceptance

194 unique candidates,6 complete rounds/1410 fits; independent1410-fit post-run audit passed.32→36 inputs; local255625→260310(+4685,1.83%), block gains[1685,2780,220],FN36→11/FP485→298. See models/xgb_overnight_features/FINAL.md and completion_summary.json. Converged early after4.5h, no extra training/prediction/submission/public score. Heartbeat to be deleted after final report.


## Peer-behavior final acceptance

40 unique candidates/2 rounds/210 fits converged; all210 post-run native/probability/ID/schema/source hashes and winner thresholds QA passed. One new peer36=public35+pb_demographic_recent_cadence_scale_delta; local260195→260395(+200), blocks[110,45,45],TP/FN unchanged,FP321→281. Other2 initially positive candidates became negative on winner. Newpeer36 differs from earlierovernight36(260310). Scope is current positive-only path, not global optimum. Public35=150005 remains champion; no newprediction/submission/readscore/push. Summary models/xgb_peer_behavior/FINAL.md and completion_summary.json. Follow-up to be deleted.


## Screened sequence final acceptance

models/xgb_sequence_screened/FINAL.md:16/16 passed prespecified.95 correlation gate on1402996 rows(maxall.8672,winner.4655);retained-only compliance verified.2 rounds/85fits/post-run QA passed. One new36=public35+sq_amount_order_corr10;local260195→260420(+225),blocks[40,110,75],FP321→246,FN11→12;AP/AUC/logloss slightly worse. Newlocal candidate only,publicchampion35=150005 unchanged,no newprediction/Kaggle/push. Different from previous two36 variants. Locally converged,no extra batch;follow-up to delete.


## Public35 full LOFO final acceptance

models/xgb35_full_lofo/FINDINGS.md and ranking.csv sort all35 single deletions by ascending loss.165new+10reused candidate fits;postrun rechecked175fits/35thresholds+metrics/hashes,allpassed. Only drop amount_to_past_mean gains5;next losses75/90/105/120/135. Previousamount_z loss435(rank22),last5regime loss505(rank24);strongest peer_category_share6090/categorydiversity5 3905. Conditional noise/redundancy clues only,no automatic deletion/newpubliccandidate/prediction/submission. Public35=150005 unchanged;old3predictions remainpaused. Follow-up to delete.


## Nine conditional drop final acceptance

models/xgb34_nine_conditional_drop/FINDINGS.md:45fits/9thresholds+metrics/postrun source/probability/ID/schema/nativehash verified. amount_to_past_mean fixedremoved baseline34=260200. Independent dropweekday+215 to260415(3/3wins),dropspeed+70 to260270(3/3wins),othersnegative. Bestlocal33 removesamount_ratio+weekday,vsoriginal35+220;no joint weekday+speed test. Only local conditional clues,public35=150005 unchanged. No autoextra deletion/iteration/prediction/submission/push. Follow-up to delete.


## Six conditional drop final acceptance

models/xgb33_six_conditional_drop/FINDINGS.md:6drops/30fit pluspostrun QA passed. Fixedamount_to_past_mean+weekday removed,baseline33=260415. Droppingcount_1h yields32 score260415,all3outer probabilities bitwise equal(maxdiff0/decisionflips0),recordedseparatelyscore_tie_candidate.json;strict-positive bestfile retains33. Otherlosses95/140/195/500/710,no positive deletion. Onlylocal candidate,not generalpredictionequivalence/public improvement;public35=150005 unchanged. No extraexperiment/prediction/submission/push. Follow-up to delete.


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

统一结论：[CAMPAIGN_FINAL.md](../models/xgb29_behavior_campaign/CAMPAIGN_FINAL.md)（models/及docs/内链接请按根路径定位）。10批358项设计、39初筛排除、319项首次单加及20条件复测，1695拟合/11完整轮；4目录最终独立审计通过，统一验收重新核对731个冻结来源/缓存哈希。唯一新增bc3_category_past_share_transition_context_z，29项260385→30项260755（+370，逐期140/180/50，FP−14/FN−2）。后三类延续无≥200增益。训练约7小时提前耗尽已设计批次，剩余派发时间不足90分钟，不凑时长盲训；原8–9小时预算未重置。所有session39586/72721/87969/71495已确认exit0、锁释放；不要重启或再派发。公开35项150005保持，最终新30项仅本地候选，无新预测/officialtest/Kaggle/push/HPO/权重封存。完整来源/失败前训练修复/敏感性局限见统一MD与CAMPAIGN_SUMMARY.json。跟进即将删除，不再重复通知。


## Current30 bounded retuning COMPLETE

models/xgb30_small_retune/FINDINGS.md/results.json/selected_model.json:13configs,60new+5reusedfits,independent final audit passed65fits/13thresholdmetric recomputations/fixedordered30/nativeparameters/IDs/schema/probability/source hashes. All12new configs below260755 baseline(depth5/800/LR.05/lambda10/child1/unweighted/seed7406/originalforward calibration). Bestnew depth6lambda20=260565(-190;period[-165,-10,-15]);depth4lambda10-550;n1000LR.04-555;child3-1125;n600LR.06-1595. Baseline retained,no broader automatic search. Purefit timing recorded,baseline reusedfromolderload/notisolatedspeedbenchmark. Report-only CSV constructor duplicateid error occurredAFTERall60fits;independent finalize_results.py repairedruntime report field candidate_id,keptfrozen run_search.py/oldfailurelogs,all60result hashes unchanged andfinal auditpassed,no fitsrerun. pipeline56058exit1(reporterror),finalizer20470exit0,lockreleased,noactivetraining. Usefinalize_results.py ifreportrebuildneeded,notpipeline restart. Local repetitive-development evidence only;notglobaloptimal/public. No newfeatures/test/prediction/Kaggle/push/weights/native sealing.


当前用户报告公开最佳：30项XGBoost150945（旧35项150005，+940）；报告榜首156465，差5520。来源与限制见docs/LEADERBOARD.md；未独立查询Kaggle。


## Public-champion30 full LOFO COMPLETE

models/xgb30_context_full_lofo/FINDINGS.md/results/ranking.csv andqa/post_run_audit.json:30independent drops,145new+5exactreusedcandidatefits,all150candidatefolds/30thresholdmetrics/fixedfeatures/parameters/native/ID/probability/schema/hash finalQApassed. Baseline260755 retained;all30dropsnegative gains. Smallestloss personal_std_prior340(score260415),bc3context370,hour_activity_acceleration385;speedloss930(score259825),3periodloss[660,215,55],deleteFP+156/FN+1(addback reverses). Largestpeerrelcat5225/diversity3155. No automaticextra deletion/joint/HPO/prediction/Kaggle/push. Public30=150945,userreportedleader156465/gap5520,sourceusernotindependentquery;actualuploadtime/bytesunknown. Prior speedpreflight superseded withouttraining,coveredbycurrentfullbranch andcoverage.json. Session38190exit0/lockreleased,do not restart. Currentbestproduction30unchanged;this islocaladaptive selection evidence.


## XGB population/network campaign complete

models/xgb_population_network/FINAL.md;stop=ALL_DECLARED_BATCHES_EXHAUSTED;2 complete rounds/330 successfulfits. Initial30=260755 from first campaign winner;accepted=[];final30 inputs/local260755. Independent final audit passed,all gains>=200/causal/fit-only vocabulary/correlation gates verified. Historical repeated selection only,public30=150945 userreported unchanged. No test/prediction/Kaggle/push/HPO/weights/native sealing. Do not restart completed controller.


## Population/network campaign final acceptance COMPLETE

models/xgb_population_network/FINAL.md/completion_summary.json/qa/post_run_audit.json:66declared/all66passed correlation+causalQA,330fits/2complete rounds,all66singleadds negative. Composition48bestmerchant1dHHI-190,network18best30d supportedneighborfraction-495(3period[-370,-130,5]). No additions;current30local260755/public150945 userreported remains. All330fit probabilities/IDs/schema/native params/hashes and66candidate threshold/metric recomputations QApassed. Sourcefeatures/config/pooled baseline unchanged. Session6665confirmedexit0,lockreleased,normalcompletion~1h51 afternewbudgetstart;two finitebatchesexhausted,no needfill6hlimit. No errors/retraining/test/predictions/Kaggle/push/HPO/weights/native sealing. Follow-up automation-2 todeleteafterfinalreport;do not restartcompleted controller.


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


2026-10-27: CatBoost40 backward complete: 40->32,253345->256110;9 rounds,324 candidate sets,1625 total fits, independent audit passed. Rejected final deletion home_merchant_km gain -365. Postprune additions running session22155: 31 candidates (14 XGB difference +17 weak-positive), all17 restored NPY hashes exact and causal QA passed. Reuse final32 five prefixes; greedy highest gain>=200 then retest all remaining. No new public score.


2026-10-27 CatBoost35 validation/parameter screen complete: 5 policies and 6 configurations, 59 new fits/6 reused. Forward OOF d7/600/L2=30 baseline 259850 best, all six alternatives lower; independent audit passed. See models/catboost35_validation_search/FINDINGS_AUDITED.md. Local repeated-selection development scores, not public results.


2026-10-27 XGB30 teammate single-add complete: 48 candidates, 240 new fits,5 reused; independent 49 threshold/metric set audit passed. No positive candidates; seven ties, best score260755. User-reported public XGB30=150945 remains. Original teammate histories use earlier-row same-second semantics. Full ranking models/xgb30_teammate_single_add/FINDINGS.md. Local adaptive score not public/holdout. 240 nonwinner own scores removed after QA; external baseline and teammate columns retained.


## 2026-11-10 新公开最佳：结构机制模型 158295

正常交易按类别字母顺序轮流占据时间窗口、欺诈均匀分布；每人每期恰好一个≤48h欺诈事件。基于此的双向类别密度+个人事件特征模型，用户报告公开158295（原151190）。见outputs/submission_structural_episode_20261110/README.md与TEST_TRAIN_MECHANISM_AUDIT.md。
