# 已提供的公开榜结果

2026-10-22由用户截图及后续消息提供，未通过Kaggle接口独立查询。XGBoost15的26,550来自用户消息，其余三份自研模型来自截图。公开榜约使用30%官方test；隐藏70%结果未知。

| 模型 | 输入数 | 提交文件 | 公开榜score | test标记率 |
|---|---:|---|---:|---:|
| catboost16 | 16 | submission_catboost16_ready.csv | -60,685 | 30.01% |
| catboost26 | 26 | submission_catboost26_ready.csv | -40,120 | 26.47% |
| xgboost15 | 15 | submission_xgboost15_ready.csv | **26,550** | 18.95% |
| xgboost25 | 25 | submission_xgboost25_ready.csv | 22,420 | 19.86% |

XGBoost15是上表四份自研已提供结果中最好，比XGBoost25高4,130。不能据此推断隐藏榜，也不能由总score反推出真实误报率或混淆矩阵。精确参数、阈值、CSV哈希和证据截图哈希见[data/leaderboard_results.json](../data/leaderboard_results.json)。四个模型保持原权重与阈值。该结果提示本地排序不一定对应公开榜排序；待当前消融完成后统一分析，不根据这一条结果中途调整消融候选。

## 提交授权与额度

用户提供入口：`kaggle competitions submit -c transaction-fraud-detection -f submission.csv -m "Message"`。仅在用户明确要求“上传并读取分数”后执行提交；不能因本地提分自动上传。每两小时最多4次submission，为用户给定限制；后续提交前核查真实提交时间和滚动120分钟额度。当前XGBoost15实际上传时刻未知，不把消息报告时间当提交时间。本次只记录，没有调用Kaggle或消耗提交机会。

## 队友新结果

用户另报告`ziang`分支模型公开榜score为 **149,210**，明显高于上述自研模型。该数值来自用户消息，未独立读取Kaggle页面；与具体提交CSV的绑定尚未核实。

已静态审阅提交`b7861562d167e752a25d7728740ce6c1a4bdbc7a`：最终Notebook为CatBoost800树、depth8、LR0.05、50项特征，使用全局近期相对频率和更丰富历史背景，并用六折月块OOF选阈值。没有重训、合并或切换本地分支。[源码审阅](../reviews/ziang_b7861562/REVIEW.md)


## 2026-10-23：40项模型公开榜结果

用户最新截图（本地留存archive/leaderboard_evidence_20261023/user_context40_scores.png）报告：

|模型|公开score|距队友149210|拟合方式|
|---|---:|---:|---|
|CatBoost40|**135310**|−13900|截至5月底训练，六月只选阈值|
|XGBoost40|133025|−16185|截至5月底训练，六月只选阈值|

截图文件名为submission_catboost40_ready.csv / submission_xgboost40_ready.csv，与本地outputs/submission_context40_20261023/输出对应；上传文件字节与准确提交时刻未独立查询，不据截图相对时间计算提交额度。不是新生成的*_full_labels_ready.csv，后者尚无用户报告的公开score。

CatBoost比旧26项−40120提高175430，XGBoost比此前自身最好15项26550提高106475。当前公开CatBoost比XGBoost高2285，与本地开发均值XGB高9.70/万笔的排序相反。不能把所有增量归因于某一个特征组；也不能由总score或标记率推断FP/FN。队友149210仍为用户报告，具体CSV绑定未核实。


## CatBoost40全标签公开对照（2026-10-23）

用户新截图报告submission_catboost40_full_labels_ready.csv=132905；原submission_catboost40_ready.csv=135310，全标签版本下降2405（约1.78%）。当前自身公开最佳仍为原版CatBoost40，135310，距队友149210差13900。图中XGBoost133025对应submission_xgboost40_ready.csv，不能当作全标签XGBoost结果；后者仍未报告分数。来源本地archive/leaderboard_evidence_20261023/user_catboost40_full_labels_score.png，未独立查询Kaggle，实际提交时刻未知。

两版CatBoost输入、超参数、固定阈值相同，主要区别是额外纳入六月标签重训；该对照支持“全标签重训并迁移原阈值”没有改善本次公开分数，不能泛化为所有全标签/OOF阈值方案都无效。不能从score反推FP/FN。保留原版为当前public champion，全标签版保留为已测对照，不追加阈值/权重/训练搜索。正在运行的models/category_frequency_depth/完整因子实验不变，不读取中间分数、不重启。没有上传或push。


## Six-block OOF public results (user screenshot)

用户截图：CB40 sixblock OOF=133345，XGB40 sixblock OOF=133205。相对原preJune/June方案135310/133025为-1965/+180；CB相对同一全标签预测、June阈值132905为+440。XGB全标签June阈值仍无已报公开分，不能将+180全部归因于阈值。图片与本地文件名相符，实际上传字节/时间未独立核验；未调用Kaggle。当前公开最佳仍CatBoost40=135310，距队友报告149210差13900。新阈值候选未填平差距；不能证明所有验证/训练方式均无作用，也不能将既有三向前窗口上删除的变量称为普遍无效。下一步尚未授权运行，建议以队友原始管线为锚点进行特征集/参数互换隔离，避免继续仅优化反复使用的旧窗口。


## New public scores reported by user (2026-10-24)

截图：submission_xgboost41_oof_best_ready.csv=145385，submission_catboost40_oof_best_ready.csv=141160。当前自身public champion改为XGB41=145385，距队友报告149210差3825（约2.56%）；CB差8050。相对原XGB40=133025增加12360，CB相对原135310增加5850。都是跨训练/参数/特征阶段的组合变化，不能归因于单一改动。对应outputs/submission_oof_best_20261024/，本地OOF494305/483335与public不同；标记率不是FPR。证据archive/leaderboard_evidence_20261024/user_oof_best_scores.png，data/leaderboard_results.json记录本地sha与来源，未独立核实上传字节/时间，无Kaggle调用。

用户提出下一方向：暂缓新增变量，考虑更宽范围精简、训练方式、不平衡处理。当前回合记录结果与提出具体方案，不默默启动新的大规模训练。可优先以public champion XGB41/5depth1200trees固定六块OOF复测全41项单删，覆盖此前负增益而被排除的变量；容忍小幅局部损失时须预先披露容差，不机械合并；随后少量训练正则/随机性与新条件下温和类别权重。旧cost30试验在61/60项+3向前窗口无稳定增量，不能直接否定现在41项+6OOF，但不应默认必有提升。所有加权版本都须各自OOF重选score阈值，不保持旧概率阈值或固定0.5。继续遵守上传查分门槛，暂无新执行入口。


## User-reported pruned34 public scores (2026-10-24 America/New_York)

截图：submission_xgboost34_pruned_ready.csv=145080；submission_catboost34_pruned_ready.csv=139000。相对最新未精简XGB41=145385为-305（-0.210%），相对CB40=141160为-2160（-1.530%）。XGB34不是超过最新41项，而是公开数值接近；若用户与更早133025相比确有跨阶段提升，但不能归因于本次精简。当前public champion仍XGB41=145385，距队友149210差3825；XGB34距队友4130。不能声称统计等效或隐藏榜改善。

本地OOF XGB494305→485910（-8395/-1.70%）与public -305幅度不同，不能将训练全量OOF与30%public绝对分差直接同比或拟合映射；方向均下降。CB本地-9040（-1.87%）/public-2160方向一致。保留34项为更精简近分候选，不覆盖41项公开最佳，也不以test标记率反推FP/FN。记录data/leaderboard_results.json及archive/leaderboard_evidence_20261024/user_pruned34_scores.png；未查Kaggle，无新增训练/提交/push。全部单删仍保持用户暂停。


## XGBoost35公开新纪录（2026-10-25，用户截图）

submission_xgboost35_forward_ready.csv公开score150005，较此前自身最高XGB41=145385提高4620（约3.18%），超过队友报告149210共795。当前自身公开最佳更新为XGBoost35，36项候选尚无公开结果，隐藏榜未知。证据archive/leaderboard_evidence_20261025/user_xgboost35_forward_score.png；没有调用Kaggle，实际提交时间/上传字节未独立核实。

对应outputs/submission_xgb35_forward_20261025/，35项=精简32项加3个近期序列背景（最近5笔类别多样性、最近5笔平均金额相对个人长期变化、当前金额相对前一交易时刻的标准化偏离）。depth5/800/LR.05/lambda10/child1，未加权，全部标签fit；自身前推阈值0.01634467113763094。本地共同未来score260195和前推阈值校准score425765均不等于网站分数。CSV本地SHA2566cce7e0ba8295e59a9a621e655356f0b10095678ed92d6e7873f5fe173ea6e54。

本次公开结果支持近期序列特征与当前精简/训练组合方向，不能把较旧41项的全部4620增益孤立归因3项新特征：输入删除、树数/学习率、阈值来源等跨阶段同时变化。尚无完全相同生产条件的32项公开分数，不能量化新3项的单独公开增量。不从score/标记率反推FP/FN，不自动扩训或提交；提交/查分仍须用户明确授权。


## Peer36公开阴性对照（2026-10-25，用户截图）

submission_xgboost36_peer_forward_ready.csv=148825，相对同图35项150005下降1180（约0.787%），当前公开champion仍35项150005。新特征pb_demographic_recent_cadence_scale_delta只给本地+200（260195→260395），三个时期+110/+45/+45，来源为少40个FP、TP/FN不变。局部AP0.99899024→0.99891978、ROC-AUC0.99987657→0.99985571、logloss0.00043453→0.00043774略变差，Brier0.00010471→0.00010373略改善；辅助指标不作隐性否决，但不支持全面排序改善的解释。

生产阈值35项0.01634467113763094、36项0.020189189352095127，两者概率尺度也可能变化，因此不能将绝对阈值变化本身解释为误报/漏报变化。前推全校准增益仅15（425765→425780），开发选择增益200不保证迁移。公开下降只能评价新增一项并重训/自身校准的完整方案；尚无足够证据分解为特征或阈值的单独因果贡献，也不能从网站score推断FP/FN。

启示：保持35项为已测对照；降低本次人口条件归一化方向的优先级，不宣称所有人口原料永久无用。不据单个公开切分泛化隐藏榜结果，不用网站反复搜索阈值。后续优先小批机制明确的个人序列/条件信息、免费缓存稳定性检查，区分局部小分与排序/跨期稳健证据；独立新标签不可用时，历史压力测试仍不称新盲测。未新增训练、预测、Kaggle查询/上传或push。

证据archive/leaderboard_evidence_20261025/user_peer36_vs35_scores.png；本地CSV哈希817f9319a7ba13fd3602be6f876ed90ae312f5c0c19f175a507f9d300dc9964f。截图实际上传时间与字节未独立核实。

## Trend36 public result and small-gain hypothesis (2026-10-25 America/New_York)

User reports trend36 submission149110,895 below public35=150005;localgain+225 did not transfer. No Kaggle query,actual upload time/bytes unknown. Peer36 previously148825;two examples do not establish localgain<1000 impliespublicloss. Local/public sample sizes andcalibration differ,threshold is not scale-free. User now authorizes removing nf_last5_mean_regime and nf_seq_previous_amount_z from publicbest35 to test hypothesis; separately andjointly compared,parameter/evaluation unchanged. All3 exact ordered feature+parameter/prefix runs exist in overnight round001/round002 andcan be revalidated,0newdevelopmentfits;generate3own-threshold full-label prediction candidates forpublictest,not automaticupload/readscore. Public35 remainschampion,no newHPO/weights/push/nativeweights.


## 当前30项公开新纪录（2026-10-26，用户文字报告）

用户报告当前30项上传Kaggle公开score150945，较旧35项150005增加940；用户报告第一名156465，差5520，研究目标超过该报告分数。对应最近提供的outputs/submission_xgb30_context_forward_20261026/xgboost/submission_xgboost30_context_forward_ready.csv，本地SHA256a1b561e11cdcf0567e7b5699c9b4c154fd6ebb722b7a24de4f4c52f4ff359858。实际上传时间/字节/第一名身份未独立核验；没有调用Kaggle，隐藏70%未知，不从score推断FP/FN。

这对比的是完整30项方案与旧35项方案，包含六项删除、一项类别转移背景加入及各自前推阈值；不能单独归因变量精简或某个新增特征。当前30项保留merchant_speed_kmh；此前weekday和speed是独立单删，只选weekday，不曾联合删除。

用户现授权固定当前30项和原参数进行全30单删；本地260755为对照，公开150945只作已测生产锚点，不用网站反复筛阈值或自动提交。上传/读取仍须明确授权，4/滚动2h，不能把本次报告日期当精确上传时刻。


## CatBoost35 forward 用户报告（2026-10-27）

用户报告公开score142055，对应outputs/submission_catboost35_forward_20261027/submission_catboost35_forward_ready.csv；实际上传字节和时间未独立核实，未调用Kaggle。与用户报告的XGB30 150945相比低8890；不能从score推断test的FP/FN。

## 队友模型三次单删后的公开结果（2026-10-29）

用户报告手动上传 `outputs/submission_teammate47_20261029/submission_teammate47.csv` 后公开分数为149190；比此前用户报告的队友50项149210低20，比用户报告的XGB30 150945低1755。上传时间和字节未独立核实，没有查询Kaggle。队友149210与原Notebook版本的对应关系也未独立确认，因此此比较不证明三个变量的单独因果影响，隐藏榜与test误报漏报未知。

该47项模型删除card_max_prior、lcnt_hour_1d、amt_z，基于队友原六块OOF选阈值0.018857218844545415，并以全量标签拟合；本地反复选择的OOF从492070增至494985，不能视为独立盲测。提交文件本地SHA256为1a8ff3fdff3e7afaa69fd7b80cad9211d1d4d8abe08041580bd38e262dbcebe9。公开最佳仍为用户报告的XGB30 150945。

用户随后报告46项版本 `outputs/submission_teammate46_20261029/submission_teammate46.csv` 公开分149020，比47项149190低170（约0.114%），比用户此前报告的队友50项149210低190。46项比47项进一步删除speed_kmh，各自使用六块OOF选出的阈值后全量重新拟合：46项阈值0.022879208737264158，47项0.018857218844545415；因此比较涵盖删除、重训和阈值变化，不能单独归因特征或推断test误报漏报。46项本地反复选择OOF为495585，比47项494985高600，方向与本次公开对照相反。用户报告手动上传，上传时间和文件字节未独立核实，没有调用Kaggle；46项本地CSV SHA256 a7688f5813faa706dd1712a1b2b1a2d0cc138964b0cb3d240f35e01b20b89f99。公开最佳仍为XGB30 150945；隐藏分数未知。

2026-10-29用户截图报告 `submission_teammate49.csv` 公开分148545、`submission_teammate48.csv` 公开分148740；对应本地OOF分别为493415和494045。完整路径为原50项用户报告149210、49项148545、48项148740、47项149190、46项149020；本地OOF依次492070、493415、494045、494985、495585。公开分在路径上不单调，五个方案的模型重训并各自选择阈值，不可从中单独确定变量或阈值的因果影响。原50项用户报告与冻结Notebook的绑定尚未独立核实；截图中相对提交时间不是经核验的精确时间。本地49/48 CSV SHA256分别为175ee56528ff29ff477673859ebe09e3f904abd624c39b6bddfb7e78e83e853e和6fdf657fbaff9a8b3634e355e82ffecb5927ca71f8f782f52835b9c49872ee81；上传文件字节未独立核实。本次未查询Kaggle，不推断隐藏分或test混淆矩阵。


## 2026-11-07 序列32项公开结果与研究暂停

用户文字报告最新submission_xgboost32_sequence_lambda5_ready.csv公开score151190，比原XGB30的150945增加245（约0.162%），成为当前自身公开最佳。对应outputs/submission_sequence32_lambda5_20261107/，本地CSV SHA256为ec193282d751c6ec3be9f45f8d7d69fd1c60c8607f7d1a1116ea7fefb0349bf5。上传字节和准确时间未独立核验，未查询Kaggle。相对此前截图第一名156465仍差5275，该榜首数值为此前用户证据。

本地共同前推score260755→261195（+440），公开150945→151190（+245）。这次变化包含新增两项历史风险序列、第二阶段L2从10降至5，以及各自前推阈值。公开结果支持完整方案，分离组件的公开效果仍待隔离。测试FP/FN和隐藏榜未知。

研究优先级调整为先锁定151190方案作为公开对照，再复核序列特征×L2的条件作用与跨种子稳定性，随后研究风险序列的时间尺度/衰减及第一阶段信号来源。当前仅更新记录与计划，用户明确要求先不推进实验。详见输出目录REMAINING_DIRECTIONS.md。


## 2026-11-07 双源33项公开结果与研究收敛

用户文字及所附Kaggle链接报告submission_xgboost33_dual_risk_ready.csv公开150210，较自身XGBoost风险32项公开151190下降980，较原30项150945下降735。新33项本地261650比32项261195提高455，公开方向反转。来源用户消息，上传时间及上传字节未独立核验，未调用Kaggle。CSV本地SHA256为90e4f4c58fee26b725d9ca5457460ba6136bc34cd61ce555a3e81bcc36d8ecca。

当前公开冠军继续为自身XGBoost两阶段32项/L2=5的151190，输入与文件保持。33项变化同时包含peerCatBoost历史风险、第二阶段删除logamt_vs_global_category_7d和独立阈值，分项公开贡献未隔离。本地455中435来自2025Q1，早期2024Q3压力−315，采样扰动同向没有解决跨时期迁移问题。测试混淆矩阵与隐藏榜未知。

用户建议专注自己的XGBoost，研究方向收敛到原XGB30第一阶段加自身风险的32项方案，以151190为锚。降低CatBoost历史风险、多模型扩展优先级。优先审查跨时期/类别支持的迁移，再固定第二阶段研究自己的第一阶段风险生成方式。本轮只记录结果和调整方向，没有启动新拟合、预测或上传查分。


## 2026-11-10 结构机制模型公开结果（用户文字报告）

用户报告 outputs/submission_structural_episode_20261110/submission_structural_episode_ready.csv 公开score **158295**，较XGB32的151190提高7105，用户称当前排名第一（超过此前报告榜首156465）。本地SHA256 b41ad502a394ae50451c4c81c177b29553eec36edd966d9b65b3ceb56db55daf。上传时间/字节未独立核验，未调用Kaggle。方法：类别窗口双向密度+每人欺诈事件特征，sklearn HGB；见该目录README.md。随后的test/train无标签机制审计见同目录TEST_TRAIN_MECHANISM_AUDIT.md：test机制与train一致，未产生新提交。

## 2026-11-10 36项简洁版公开结果（用户报告）

用户报告 outputs/submission_structural_episode_20261110/submission_structural36_ready.csv 公开score **158465**，较44项158295提高170，成为当前公开最佳。36项=44项删除"时段外交易邻近"8项（组消融OOF −35），参数不变，阈值0.01；test标记10,686，与44项仅58行不同。本地SHA256 14abf11c85e0001f5a1dfe3242624384e8551aa92bde5c0599df735d72e1a726。未调用Kaggle。见同目录GROUP_ABLATION.md、ADDBACK_HPO.md。

## 2026-11-13 同日规则公开结果（用户截图）

Team_10 最新提交和队内最佳均为 **158630**，较前高158465提高165。排名第2，榜首 Anubhav Singh 为158740，差距从275缩小到110。按对话上下文关联36项同日联合规则候选，截图未显示文件名。六季度折外增量为885，单项规则的公开贡献未知。

## 2026-11-13 事件边缘与同日聚合候选

用户报告公开分 **158655**，比上一版本158630提高25。按对话关联 submission_episode_day_ready.csv（相对上一版新增2笔、撤销14笔）；季度隔离开发总分528820，增量220。此前截图榜首158740，与其相差85，本次未核实最新排名。

## 2026-11-13 双金额参照的事件边缘候选

用户报告公开分 **158660**，较前高158655增加5分。按对话关联 submission_dual_amount_ready.csv，本地对比仅撤销5笔。若上传对应本地两版且按相同公开子集计分，净增5分唯一对应公开集内撤销1笔误报、0笔真欺诈；其余4笔的标签未知。

## 2026-11-13 主事件完整撤销候选

用户报告公开分 **158725**，较158660提高65，距已报告榜首158740差15。两份候选中保护版仅撤销7笔、理论最多提高35，因此关联完整撤销49笔的版本；上传文件名和字节未独立核验。

## 2026-11-19 轨迹包络候选公开结果（用户报告）

用户报告 outputs/submission_trajectory_20261113/submission_trajectory_cost_ready.csv 公开score **158745**，较158725提高20；用户称距第一名差5分（即榜首约158750）。该候选相对158725撤销17笔、新增4笔，标记10,590。未调用Kaggle，上传时间/字节未独立核验。Claude复核：当前文件恰好每人1个标记簇（1,081人），簇大小分布与train真实事件一致（均值9.8/9.7，最小2，最大19），跨度>48.5h的簇4个（train同比例3个）。

## 2026-11-27 备选模型公开结果（用户报告）

用户报告 final/backup/submission_bagged36_ready.csv 公开score **158580**：比同特征单模型158465高115，比当前最佳158745低165。该文件为36项HGB三次80%子样本bagging、无人工规则、阈值0.01（季度OOF 528,365 vs 单模型527,715）。与158745相差107行（本文件独有标记103、对方独有4）。SHA256 caa43cc6b7dfda1da9d056df79ddafd8520b07ea73a379f57dacf4d2dd35fb4b。未调用Kaggle。

## 2026-11-27 bagging+规则公开结果（用户报告）：158750，当前第一

用户报告 final/backup/submission_bagged36_rules_ready.csv 公开score **158750**，比158745高5，用户称当前排名第一。该文件 = 36项HGB三次80%子样本bagging概率 + 原规则链（final/reproduce.py --refitted-probabilities，规则函数与分支未改；用历史概率回放可零差异复现158745）。与158745仅差9行：撤销7（含4笔"单笔小额开头、隔≥22h才有后续"的事件起点，bagging概率0.0001–0.03，单模型0.19–0.85）、新增2。SHA256 2d26ecc7230fa445696c39c9306f4d60ed75283329e87abf47804845ebe92e23。未调用Kaggle。
