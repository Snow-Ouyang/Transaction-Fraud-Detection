# Feature tiers and current inputs

## EDA-based research priority

分层用于安排实验优先级，不等同于单变量相关强弱排名或永久删列规则。下面区分最初假设和后来实测结论。

| Tier / role | Candidate variables or groups | Evidence and current status |
|---|---|---|
| 1: initial core | `amt`, `hour`, original `category` | 金额与时段有明显标签差异；category 边际相关强但时间结构不稳定。先做核心基线，后来消融明确移除原始 category，保留 amt/hour。 |
| 2: contextual extensions | 个人金额偏离、客户交易次数/均值/间隔/24h 频次/新商户；`age`, `weekday`, `merchant`；职业/城市/邮编代理组 | 按组加入、时间验证。不同算法保留不同；历史行为普遍有价值。身份代理组复测仍未保留，年龄在最新 XGBoost 删除后提分。 |
| 2: engineered behavior context | 一小时密度、七日消费与长期偏离、个人时段习惯、类别×个人历史 | 无标签严格历史，作为独立增量组验证。CatBoost 接受七项、XGBoost 接受六项；再通过输入删除精简。 |
| 3: tested raw, not retained | `gender`, `state`, `city_pop`, `lat`, `long`, `merch_lat`, `merch_long`；距离等派生项未做 | 已在调参后模型中完成原始分组测试：14分支、42次拟合，两模型所有分支的等窗口平均 score 均低于基线，暂不保留。未证明变量完全无信息，尚未工程化。[实验记录](../models/raw_tier3/RESULTS.md) |
| Excluded from prediction | `ID`, `trans_num`, raw `unix_time`/绝对日期、`cc_num`, 姓名、详细地址、客户键 | 对齐、时间切分或历史匹配专用；避免标识符记忆、时间代理及卡号精度问题。原始身份组合仅构造内部客户键。 |

`job/city/zip` 曾作为第二层的高基数代理组实际测试，最终暂缓；这与从未全面建模的第三层字段不同。

## Selected ordered inputs

精确有序列表和类型适配见 [current_models.json](../configs/current_models.json)。

| Feature | Meaning | CatBoost16 | XGBoost15 |
|---|---|:---:|:---:|
| `amt` | 当前交易金额 | yes | yes |
| `hour` | Unix 秒解码的记录小时，分类输入 | yes | yes |
| `amount_to_past_mean` | 当前金额 / 个人严格过去均值 | yes | yes |
| `has_customer_history` | 是否有严格过去交易 | yes | yes |
| `past_count` | 严格过去交易数 | yes | yes |
| `past_mean_amt` | 严格过去金额均值 | yes | yes |
| `gap_seconds` | 与上一不同时间戳交易的间隔 | yes | yes |
| `count_24h` | `[t−24h,t)` 交易数 | yes | yes |
| `new_merchant` | 此商户是否此前未出现 | yes | dropped |
| `weekday` | 记录星期，分类输入 | no | yes |
| `merchant` | 商户分类输入，fit-only 词表 | no | yes |
| `count_1h` | `[t−1h,t)` 交易数 | yes | yes |
| `distinct_merchants_1h` | 同窗口不同商户数 | yes | dropped |
| `amount_to_mean_7d` | 当前金额 / 个人过去七日均值 | yes | yes |
| `mean_7d_to_past_mean` | 七日均值 / 全历史均值 | yes | yes |
| `hour_unusualness` | 当前时段个人历史稀有程度，Laplace 平滑 | yes | no |
| `category_past_share` | 当前类别在个人过去交易中的占比 | yes | yes |
| `amount_to_shrunk_category_mean` | 当前金额 / 向个人全历史均值收缩的类别均值，固定权重 5 | yes | yes |

冷启动缺少均值/间隔时保留 NaN，不用未来样本补齐。所有同秒事件相互排除。`age` 原在 XGBoost18 中，最新联合删除后不在 XGBoost15 中。

## Correlation interpretation

树模型可以使用相关变量，但冗余会改变分裂和重要性分配；不能据重要性或相关阈值机械删除。Logistic 的早期对照采用标准化、L2 正则和 one-hot。最新 leave-one-out 是固定参数的输入表示检查；保留派生项意味着删除原列不等于删除其信息来源。

## Subsequent engineering of selected inputs

最新固定调参参数实验只使用两模型已有的11个共同输入，新增金额绝对差额3项、近期活跃状态2项、类别金额背景2项、类别支持度2项、小时sin/cos2项。未加入第三档字段，也未恢复原始category。

全部11项一起加入时，CB16→27 / XGB15→26分别提分59.08 / 47.48每万笔，均2/3窗口改善，暂列最新候选；尚未逐项消融，不能声称所有新项都有独立增益。CatBoost单组均未提高平均分；XGBoost频次、类别支持和周期组独立提分，但其联合仍低于全部11项。[定义与结果](../models/selected_feature_engineering/FINDINGS.md)、[有序输入](../models/selected_feature_engineering/selected_models.json)。上方16/15项表为保留的原基线，未覆盖。

## New-engineered-field ablation at retuned parameters

完整27/26项在固定CBE01/XGE05参数下又完成114次拟合。最新CatBoost26删除hour_activity_acceleration；XGBoost25删除supported_category_amount_deviation，保留category_history_count。均值增量分别+5.11/+16.33每万笔，正向窗1/3和2/3。这是输入删减，不重算其他派生项；不等于删除这些变量的原始信息来源。

条件依赖最大的三项仅留方案未达到完整模型；正增益单删的联合也不如最优单删。不能由单项重要性机械合并删项。完整27/26项和此前16/15项继续作对照。[消融记录与精简输入](../models/new_feature_ablation/FINDINGS.md)。

## New contextual information after teammate review

用户授权新增35项背景，固定最新26/25项模型参数，完成四组独立加入及全组联合。新增个人历史10项、全局近1/7日频率20项、全局同类别金额2项均在两模型三个窗口提分；地理距离/速度3项单独降低均值。联合61/60项为本轮最优，尚未消融其内部成员。state/job/坐标在此作为动态频率或距离的原料使用，不代表恢复这些原始输入；原始变量先前失败不等于派生背景没有信息。raw category仍未恢复。[本轮结论与候选](../models/new_context/FINDINGS.md)。

后续234次拟合已完成：在完整61/60项背景中删除20项全局频率为最佳已测试方案，保留41/40项（3/3窗提高）。这与其单独加入旧模型时提分不矛盾，输入的条件贡献随组合变化，不能形成永久单变量层级。个人历史整组删除明显降分，近24h类别数在两模型中单删也降分。CB单删稳定提分/近似持平分别1/1项，XGB8/12项，名单和实践容差见[完整消融](../models/context_ablation/FINDINGS.md)。禁止机械合并单删可删集合，尤其不能把相对完整60项测得的删项收益直接叠加到40项候选上。raw category和训练类别加权继续未启用。


## CatBoost因子实验完成（2026-10-23）

models/category_frequency_depth/已完成21拟合，QA复核4,425,589行。8组设计的均值/pooled赢家均为当前深度10、category关闭、20全局频率关闭的40项baseline：3557.75/万笔。深度8只改深度为−48.39，3窗全降；depth10只加频率−46.03，3窗全降；depth10同时加category和频率为−89.98，3窗全降。category无全局频率时在两个深度都严重恶化（均值分别−11196.53/−12196.67）；频率显著缓解其负效应，但联合仍未胜原baseline。差异中的差异描述强条件依赖，不是独立统计证据，不能说category无论如何永久无效，也不能据此解释队友149210的全部来源。完整条件效应见interaction_effects.json/FINDINGS.md。

原CB40参数与输入保留，不改XGBoost。自动控制器已按计划接续models/unused_cross/42拟合，使用同一CB40与XGB40基线；未读取该轮中间score。继续每小时安静检查直至完整QA后决定是否组消融。无test访问、提交、push或权重封存。


## Autonomous campaign COMPLETE / NO_STABLE_INCREMENT (2026-10-23)

已完成63新增拟合（category_frequency_depth21 + unused_cross42），两阶段QA13,276,767校准/开发行，完成审计models/autonomous_iteration/completion_audit.json通过。CatBoost因子7个新组合均不及原40项；6组24个未用变量交叉（人口年龄/性别/职业/州/人口规模/时段×类别及地理习惯）单组与全部联合在两模型全部低于baseline。全部联合CB−20.40、XGB−45.34/万笔，均0/3窗提高；最好新增CB地理习惯−15.89（2/3窗但D2−52.88）、XGB人口背景−33.23（0/3）。两模型继续保留CB40 mean3557.75/pooled143510、XGB40 mean3567.45/pooled143920。没有合格winner，按预设跳过条件组消融（0追加拟合），不盲目扩量。models/autonomous_iteration/FINAL.md是完整阶段总结。

本次NO_STABLE_INCREMENT仅限声明设计，不证明所有交叉/训练验证方式无效；未作公开提交，public champion仍CatBoost40=135310。冻结源码/协议/metrics未改，无新test预测/上传/push/封存。自动跟进automation-2已删除；controller完成且pipeline.lock已释放，勿重启。后续需要新的研究范围，不能反复通知同一结果。


## Current submitted feature EDA + all-single-drop authorized (2026-10-24 America/New_York)

用户要求对当前两个模型变量简要EDA，检查多重共线性等，再单删找冗余。models/current_feature_audit/run_audit_lofo.py固定刚提交模型：CB40 depth7/600，public141160/OOF483335；XGB41 depth5/1200，public145385/OOF494305（不是1000树速度版）。相同六块OOF、其余参数/seed/未加权loss，不加变量、不改训练/权重。准备阶段EDA和baseline QA已通过；数据仅1402996训练行，无official test读取。

EDA全量统计缺失/无穷/常数/精确重复/共享缺失模式，固定seed7406样本200000行Pearson/Spearman、数值列中位数填补VIF及跨月中位数/IQR漂移。分类列不编码成连续数计算VIF。两模型无精确重复和无穷值，最大缺失约1.00036%（seconds_same_category），has_customer_history最常见值占99.92167%。CB count_1h与distinct_merchants_1h Pearson .9979845、Spearman .9998524；count_24h/personal_nmerch_24h .98864。XGB global_state_share_1d/peer__rel_state_1d Pearson .9999999225、Spearman .9999997604，主要语义差为同秒排除与精度；VIF两者约645万。金额差额/原额/相对值也存在强关联。树模型不会按线性回归方式因共线性失效，EDA不直接删除输入，实际冗余靠score单删，近常数/冷启动缺失可能仍有信息。

单删81配置486折评估，发现2配置完全匹配旧有有序输入+全部参数可复用12折（CB删peer__lcnt_merchant_1d，XGB删peer__rel_state_1d），另复用12原基线折，实际新增474拟合。6进程每模型4线程，逐配置六折、父进程先预建目录/写探测；每折概率/schema/nativehash/纯fit等计时，成功折可恢复不重训。相关性/VIF不作隐性筛选。pooled官方score主排序、原基线保留；近似持平沿用pooled±5且每块±10/万笔；另标注总score损失不超过0.1%候选仅辅助，不自动采用负增益或机械合并删除。baseline_timing_reference.json给历史同参数计时，负载变化需说明。预计约4–6小时，EDA/EDA.md可先读，结果FINDINGS/results/selected_models/timings与qa/completion统一汇总。

不自动联合删除/添加/权重/调参/新特征/高分额外复核/official test预测/提交查分/push/封存。此前各轮源码/协议/metrics和原缓存不改，无大缓存复制；旧depth10仍保留暂停。正常训练不读中间score，只在完成/失败/用户请求时检查。


## Correlation joint-prune result: reject tested34-input bundles

12/12拟合与QA通过。CB40→34：483335→474295，-9040（-1.87%），2/6块提高；TP10425→10339，FN168→254（+86），FP4223→3451（-772）。XGB41→34：494305→485910，-8395（-1.70%），0/6块提高；TP10472→10410，FN121→183（+62），FP3439→3258（-181）。减少误报收益不足抵消增加漏报：CB -150*86+5*772=-9040；XGB -150*62+5*181=-8395。说明这套联合精简代价过高，不证明每个被删列都必要，也不能把降分归因has_customer_history或任一特定列。

models/correlation_joint_prune/FINDINGS.md/results.json/timings.csv记录全部结果；selected_models保留原CB40/XGB41，不替换公开最佳，不生成新提交。纯fit平均CB249.87/XGB138.80秒，历史负载不同不夸大速度收益。所有全量单删保持用户暂停，42成功折保留，不自动恢复或新增拆分实验。相关性/VIF提供线索而非树模型删项充分条件，本地结果不代表网站score。无official test/上传查分/push。


## Overnight XGB feature campaign complete

models/xgb_overnight_features/FINAL.md; stop=BATCHES_EXHAUSTED; completed rounds=6; accepted=['nf_seq_last5_category_diversity', 'nf_last5_mean_regime', 'nf_seq_previous_amount_z', 'n2_person_merchant_weekend_shrunk_z']; final inputs=36; local common-future score=260310. QA passed, no official-test inference/upload/read/push/native weights. Do not restart completed controller.


## Overnight final acceptance

194 unique candidates,6 complete rounds/1410 fits; independent1410-fit post-run audit passed.32→36 inputs; local255625→260310(+4685,1.83%), block gains[1685,2780,220],FN36→11/FP485→298. See models/xgb_overnight_features/FINAL.md and completion_summary.json. Converged early after4.5h, no extra training/prediction/submission/public score. Heartbeat to be deleted after final report.


## XGBoost35公开新纪录（2026-10-25，用户截图）

submission_xgboost35_forward_ready.csv公开score150005，较此前自身最高XGB41=145385提高4620（约3.18%），超过队友报告149210共795。当前自身公开最佳更新为XGBoost35，36项候选尚无公开结果，隐藏榜未知。证据archive/leaderboard_evidence_20261025/user_xgboost35_forward_score.png；没有调用Kaggle，实际提交时间/上传字节未独立核实。

对应outputs/submission_xgb35_forward_20261025/，35项=精简32项加3个近期序列背景（最近5笔类别多样性、最近5笔平均金额相对个人长期变化、当前金额相对前一交易时刻的标准化偏离）。depth5/800/LR.05/lambda10/child1，未加权，全部标签fit；自身前推阈值0.01634467113763094。本地共同未来score260195和前推阈值校准score425765均不等于网站分数。CSV本地SHA2566cce7e0ba8295e59a9a621e655356f0b10095678ed92d6e7873f5fe173ea6e54。

本次公开结果支持近期序列特征与当前精简/训练组合方向，不能把较旧41项的全部4620增益孤立归因3项新特征：输入删除、树数/学习率、阈值来源等跨阶段同时变化。尚无完全相同生产条件的32项公开分数，不能量化新3项的单独公开增量。不从score/标记率反推FP/FN，不自动扩训或提交；提交/查分仍须用户明确授权。

## Peer-behavior engineered additions authorized (2026-10-25 America/New_York)

User requests another meaningful feature-engineering/iteration round using previously weak raw/engineered third-tier variables combined with current inputs. models/xgb_peer_behavior/ DESIGN.md freezes40 peer-conditional behavior delta/z candidates on current public-champion35 inputs.4 peers(agebandgender/job/state/population)×5 existing behavior targets(amount logratio/last5 mean regime/last5 category diversity/cadence scale/log distance)×2 metrics,grouped by6h band,strict-past7day valid moments with20 global-band pseudo observations. Raw peer IDs/category not added as model inputs.40-feature QA passed32 real/7 same-second,20 synthetic,3 mature exact prefixes and label rejection;35 baseline260195 exactly reproduced from5 cachedprefix fits. Fixeddepth5/800/LR.05/lambda10/child1/unweighted/seed7406;pooled same future blocks primary;6process×4threads. First200fits,then only highest positive addition and remaining positive candidates retested per complete round; no automatic merging or extra batches. Session4842 active, automation xgboost every30min, do not duplicate. Plan4h SOFT dispatch budget (not hardkill guarantee), incomplete round never promoted. sources/folds/probabilities/schema/nativehash/time checkpointed; no model weights/test/prediction/Kaggle/push/HPO/weights/CatBoost. Current user-reportedpublic35=150005 unchanged; new local candidates have no public score. Delete follow-up after final QA/report. Old paused controllers stay paused.


## Peer-behavior iteration complete

models/xgb_peer_behavior/FINAL.md;2 rounds/210 fits; additions=['pb_demographic_recent_cadence_scale_delta'];final inputs=36,local score=260395,gain=+200. QA passed. No new prediction/public score,upload/readscore,push or weights. Do not restart completed controller.


## Peer-behavior final acceptance

40 unique candidates/2 rounds/210 fits converged; all210 post-run native/probability/ID/schema/source hashes and winner thresholds QA passed. One new peer36=public35+pb_demographic_recent_cadence_scale_delta; local260195→260395(+200), blocks[110,45,45],TP/FN unchanged,FP321→281. Other2 initially positive candidates became negative on winner. Newpeer36 differs from earlierovernight36(260310). Scope is current positive-only path, not global optimum. Public35=150005 remains champion; no newprediction/submission/readscore/push. Summary models/xgb_peer_behavior/FINAL.md and completion_summary.json. Follow-up to be deleted.


## Peer36公开阴性对照（2026-10-25，用户截图）

submission_xgboost36_peer_forward_ready.csv=148825，相对同图35项150005下降1180（约0.787%），当前公开champion仍35项150005。新特征pb_demographic_recent_cadence_scale_delta只给本地+200（260195→260395），三个时期+110/+45/+45，来源为少40个FP、TP/FN不变。局部AP0.99899024→0.99891978、ROC-AUC0.99987657→0.99985571、logloss0.00043453→0.00043774略变差，Brier0.00010471→0.00010373略改善；辅助指标不作隐性否决，但不支持全面排序改善的解释。

生产阈值35项0.01634467113763094、36项0.020189189352095127，两者概率尺度也可能变化，因此不能将绝对阈值变化本身解释为误报/漏报变化。前推全校准增益仅15（425765→425780），开发选择增益200不保证迁移。公开下降只能评价新增一项并重训/自身校准的完整方案；尚无足够证据分解为特征或阈值的单独因果贡献，也不能从网站score推断FP/FN。

启示：保持35项为已测对照；降低本次人口条件归一化方向的优先级，不宣称所有人口原料永久无用。不据单个公开切分泛化隐藏榜结果，不用网站反复搜索阈值。后续优先小批机制明确的个人序列/条件信息、免费缓存稳定性检查，区分局部小分与排序/跨期稳健证据；独立新标签不可用时，历史压力测试仍不称新盲测。未新增训练、预测、Kaggle查询/上传或push。

证据archive/leaderboard_evidence_20261025/user_peer36_vs35_scores.png；本地CSV哈希817f9319a7ba13fd3602be6f876ed90ae312f5c0c19f175a507f9d300dc9964f。截图实际上传时间与字节未独立核实。

## Screened personal-sequence feature campaign authorized (2026-10-25 America/New_York)

User requests new personal-sequence hypotheses and explicitly excludes candidates highly correlated to existing35 inputs from addition validation. models/xgb_sequence_screened/ freezes16 order/distribution/change/cadence/repetition/path candidates; fulltrain absPearson or absSpearman>=.95 against any current numeric column OR eta>=.95 against original categorical hour/weekday/merchant => exclusion, no model fit. Pairwise min10000; no labels/test in gate. Keep original35 public150005/local260195,depth5/800/LR.05/lambda10/child1/unweighted/seed7406. Existing5prefix baseline must exactly reproduce. Retained-only single-add,max80firstfits,6process×4threads,then highest positive winner and only remaining positive candidates,until local convergence. No extra batch/HPO/weights/CatBoost/test/prediction/Kaggle/push/nativeweights. feature prep session56538 active, pipeline session18290 waitsfeature_manifest then automaticallytrain+postrun QA. Do not duplicate either. No state.json yet means still feature prep. DetailsDESIGN.md; successful fits resumable,do not read intermediate scores. Old experiments/pausedcontrollers unchanged. Need30minactivefollowup silent unchanged,meaningful stage/complete/failure only,delete when final QA/report done.


## Screened-sequence iteration complete

models/xgb_sequence_screened/FINAL.md;2 rounds/85 fits; additions=['sq_amount_order_corr10'];final inputs=36,local score=260420,gain=+225. QA passed. No new prediction/public score,upload/readscore,push or weights. Do not restart completed controller.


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

统一结论：[CAMPAIGN_FINAL.md](models/xgb29_behavior_campaign/CAMPAIGN_FINAL.md)（models/及docs/内链接请按根路径定位）。10批358项设计、39初筛排除、319项首次单加及20条件复测，1695拟合/11完整轮；4目录最终独立审计通过，统一验收重新核对731个冻结来源/缓存哈希。唯一新增bc3_category_past_share_transition_context_z，29项260385→30项260755（+370，逐期140/180/50，FP−14/FN−2）。后三类延续无≥200增益。训练约7小时提前耗尽已设计批次，剩余派发时间不足90分钟，不凑时长盲训；原8–9小时预算未重置。所有session39586/72721/87969/71495已确认exit0、锁释放；不要重启或再派发。公开35项150005保持，最终新30项仅本地候选，无新预测/officialtest/Kaggle/push/HPO/权重封存。完整来源/失败前训练修复/敏感性局限见统一MD与CAMPAIGN_SUMMARY.json。跟进即将删除，不再重复通知。


## Current30 bounded retuning COMPLETE

models/xgb30_small_retune/FINDINGS.md/results.json/selected_model.json:13configs,60new+5reusedfits,independent final audit passed65fits/13thresholdmetric recomputations/fixedordered30/nativeparameters/IDs/schema/probability/source hashes. All12new configs below260755 baseline(depth5/800/LR.05/lambda10/child1/unweighted/seed7406/originalforward calibration). Bestnew depth6lambda20=260565(-190;period[-165,-10,-15]);depth4lambda10-550;n1000LR.04-555;child3-1125;n600LR.06-1595. Baseline retained,no broader automatic search. Purefit timing recorded,baseline reusedfromolderload/notisolatedspeedbenchmark. Report-only CSV constructor duplicateid error occurredAFTERall60fits;independent finalize_results.py repairedruntime report field candidate_id,keptfrozen run_search.py/oldfailurelogs,all60result hashes unchanged andfinal auditpassed,no fitsrerun. pipeline56058exit1(reporterror),finalizer20470exit0,lockreleased,noactivetraining. Usefinalize_results.py ifreportrebuildneeded,notpipeline restart. Local repetitive-development evidence only;notglobaloptimal/public. No newfeatures/test/prediction/Kaggle/push/weights/native sealing.


## Public-champion30 full LOFO COMPLETE

models/xgb30_context_full_lofo/FINDINGS.md/results/ranking.csv andqa/post_run_audit.json:30independent drops,145new+5exactreusedcandidatefits,all150candidatefolds/30thresholdmetrics/fixedfeatures/parameters/native/ID/probability/schema/hash finalQApassed. Baseline260755 retained;all30dropsnegative gains. Smallestloss personal_std_prior340(score260415),bc3context370,hour_activity_acceleration385;speedloss930(score259825),3periodloss[660,215,55],deleteFP+156/FN+1(addback reverses). Largestpeerrelcat5225/diversity3155. No automaticextra deletion/joint/HPO/prediction/Kaggle/push. Public30=150945,userreportedleader156465/gap5520,sourceusernotindependentquery;actualuploadtime/bytesunknown. Prior speedpreflight superseded withouttraining,coveredbycurrentfullbranch andcoverage.json. Session38190exit0/lockreleased,do not restart. Currentbestproduction30unchanged;this islocaladaptive selection evidence.


## Population/network autonomous single-add campaign authorized

User requests continue autonomous feature design anditeration,allnewfeatures mustpasssingle-add. models/xgb_population_network/run_pipeline.py session6665 active;newheartbeat automation-2 every30min(authoritative current run;oldxgb29-8 deleted).30baseline260755 frombehaviorselected exact5prefixQApassed,public userreported150945/leader156465gap5520. New66candidates in2batches48populationcomposition(4context×1d7dunique/HHI/newrelationshiptransactionfraction/currentcustomerweight/transactionspercustomer plus1h1dchanges) and18bipartite-neighborhood7d30dfeatures(Jaccard/cosine/coverage/degrees/customerpreferred5othermerchants). Querymerchant customer sets excludequerycustomer. No rawID predictors/target encoding. FIELDSlabelwhitelist,stateviafraudTrainIDaligned,noofficialtest. Synthetic+same-secondreorderbothpassed;realpoints/matureprefix/labelreject/fulltrainingcorrelationQAautomaticbeforefits. Same>=200highestoneonly/allremainingeligible refit/dynamic.95PearsonSpearmaneta/fixeddepth5/800/LR.05/lambda10/child1/seed7406/unweighted/6x4/strictprefix/commonfuture3periods. New boundedbudgetstart2026-10-26T15:24:06.789825Z,stopdispatch21:24:06.789825Z,hard22:04:06.789825Z;two batches exhaustedearly =>finalaudit/report/deletefollowup,no blindextraextension. Baselineerrorread-onlydiagnostic10FN4categories and239FP inerror_context.json,usedhypothesisguidanceonly/noerror-ratefeatures;adaptivevalidationbiasacknowledged. Latestauthorization supersedespriorcampaignclosed/noexecution onlywithinthisnewscope. No previouscontrollerrestart/duplicates/extraHPO/weights/test/predict/Kaggle/push/sealing. Normalquiet,noincomplete scores;checkpoint and minimal recovery iffailure,complete-roundQA then finalindependentaudit.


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


## CatBoost29 d7/600 full LOFO COMPLETE

models/catboost29_d7n600_lofo/FINDINGS.md/results.json/ranking.csv:150fits and independent30candidate QApassed. Fixed29nomerchant baseline258010(FP218/FN29),old same29d8/800258130(-120).16positive singledrops;bestpersonal_std_prior->28score259480(+1470,period[330,975,165],FP254/FN18);hour+1285,amount_to_mean_7d+985,hour_sin+945,global_state_share_1d+895. No joint deletion. Baselinepurefit observed88.91s vsold236.29s (~62.4% reduction;differentbatchload notisolatedbenchmark). All150fits finished beforevalidationfailure:allnumeric hourdrop nativeomits has_time/counter_calc_method butconstructorTrue/SkipTest recorded. Frozen source/oldfailures kept;independentmetadata recovery onlyhandles these omittedkeys whennocategorical,allother checks unchanged,150result hashesunchanged,0retraining. Initialmetadataattempt/logarchived qa/metadata_recovery_initial;finalrecovery29400exit0,original26110exit1metadata,lockreleased. PostQA cleanup140nonwinner scoreNPZ,keepbaseline+best10compactprob,allMD/code/smallJSON/schema/native/oldmanifest/QA retained,qa/post_cleanup passed. Wholeoldverification needsremovedintermediates,notfreshreplayaftercleanup. OriginalXGB30/local260755/public150945userreported remains,noextraHPO/features/weights/test/predictions/Kaggle/push/nativeweightsealing. Follow-upcatboost29todeleteafterfinalreport.


## XGB30 historical7 add-back COMPLETE

models/xgb30_pruned_addback/FINDINGS.md/ranking.csv:35newfits+5baseline reuse and8metric/threshold/native/ID/schema/fit-onlyvocab/hash independentauditpassed,session79591exit0/lockreleased. Baseline260755 retained:has_customer_history0(all5prefixprobabilitybitwiseidentical,maxdiff0),amount_excess_personal-155,peer__rel_state_1d-305,amount_excess_category-595,personal_nmerch_24h-605,seconds_same_category-730,amount_to_shrunk_category_mean-765. No positives/union/productionchange,public150945userreported unchanged,adaptive-localonly. AfterQA35ownnonwinnerNPZ+2unselectedownNPYdeleted withhash/byte/log,externalbaseline5hashesunchanged/CBshared5columnsuntouched,codeMDsmallJSONnativeparametersschemahistoricalQA/manifest preserved,oldfullreplayneedsregenerationnotfreshvalidationaftercleanup. No modelweights/retraining/test/prediction/Kaggle/push/HPO. CB40backwardongoinguninterrupted,do not deleteitsfollowup. XGBfollowupxgb30todeleteafterfinalreport.


2026-10-27: CatBoost40 backward complete: 40->32,253345->256110;9 rounds,324 candidate sets,1625 total fits, independent audit passed. Rejected final deletion home_merchant_km gain -365. Postprune additions running session22155: 31 candidates (14 XGB difference +17 weak-positive), all17 restored NPY hashes exact and causal QA passed. Reuse final32 five prefixes; greedy highest gain>=200 then retest all remaining. No new public score.


2026-10-27 CatBoost35 validation/parameter screen complete: 5 policies and 6 configurations, 59 new fits/6 reused. Forward OOF d7/600/L2=30 baseline 259850 best, all six alternatives lower; independent audit passed. See models/catboost35_validation_search/FINDINGS_AUDITED.md. Local repeated-selection development scores, not public results.


2026-10-27 XGB30 teammate single-add complete: 48 candidates, 240 new fits,5 reused; independent 49 threshold/metric set audit passed. No positive candidates; seven ties, best score260755. User-reported public XGB30=150945 remains. Original teammate histories use earlier-row same-second semantics. Full ranking models/xgb30_teammate_single_add/FINDINGS.md. Local adaptive score not public/holdout. 240 nonwinner own scores removed after QA; external baseline and teammate columns retained.
