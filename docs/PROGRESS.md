# Research progress and decisions

## Completed sequence

| Stage | Code / evidence | Decision |
|---|---|---|
| EDA | `eda/run_eda.py`, `eda/results.json`, `eda/tables/` | 全量质量、关联、共线性、时间结构和无标签分布检查；按证据规划变量优先级，不直接以相关阈值删列。 |
| Core baseline | `models/core_baseline/` | `amt, category, hour`；L2 Logistic（金额 spline + 标准化、类别 one-hot）与 CatBoost。Logistic 用作早期对照，没有在后期继续调优。 |
| CatBoost progression | `models/catboost_progression/` | 小范围 depth/L2 搜索；加入个人金额偏离和无标签交易历史。早期年龄/星期、商户、职业/城市/邮编增量未达保留规则；最终 10 项。 |
| Capacity comparison | `models/capacity_comparison/` | 在固定 10 项上扩大深度和正则搜索，并同步引入 XGBoost，重试拓展组。选定两者深度 10、L2=30、500 树；CatBoost10、XGBoost13。 |
| Category ablation | `models/category_ablation/` | 固定参数删除原始 category：两模型三个窗口均明显改善，接受 CatBoost9 / XGBoost12。继续删除 merchant 未显示一致收益。 |
| Behavior context | `models/behavior_context/` | 七个新历史背景特征、分组消融与旧拓展组复测，共 42 次新拟合；接受 CatBoost16 / XGBoost18。 |
| Input robustness | `models/leave_one_out/` | 34 个单项删除 + 一个预设联合删除，三时间窗口共 105 次拟合。CatBoost16 无提分删除；XGBoost18 联合删除三项，得到当前 XGBoost15。 |

## Why raw category was removed

EDA 发现正常交易只覆盖 50/252 个类别×月份格，而欺诈覆盖全部格；这提示类别与时间共同形成的样本结构。后续时间外诊断中，包含原始 category 的 CatBoost10 六月误报率为 100%，XGBoost13 为 99.75%。固定参数删除 category 后，分别降到约 0.46% 和 0.38%，六月 score 分别从 -419420、-419390 升至 9230、11530。

这支持修正当前数据上的类别依赖，不说明 category 在所有任务中无用，也未证明数据生成过程。类别×个人过去交易背景后来被作为单独候选重新检验；不能把全期类别欺诈率直接编码回模型。

## Behavior engineering

四组共七项：一小时频次与商户数；七日金额水平与长期偏离；个人时段异常；当前类别在个人历史中的占比及收缩类别金额偏离。所有计算无标签、严格排除当前及同秒事件。

- CatBoost 接受七项全部加入，9 → 16；相对无类别基线平均 score +939.93/万笔，3/3 窗口提高；六月 9230 → 19335。
- XGBoost 接受六项（不含个人时段异常），12 → 18；平均 score +1386.45/万笔，3/3 窗口提高；六月 11530 → 19775。
- CatBoost 复测年龄/星期、商户和职业/城市/邮编均未入选；XGBoost 复测职业/城市/邮编未入选。
- 类别背景组的独立增量相对较弱，不能把整个 union 的提升归因于它；最新单项删除则支持在当前组合中保留两个类别背景输入。

## Current simplification result

| XGBoost deleted input(s) | Mean gain / 10000 | Pooled gain | Positive windows |
|---|---:|---:|---:|
| `age` | +114.28 | +7080 | 2/3 |
| `new_merchant` | +17.37 | +1195 | 2/3 |
| `distinct_merchants_1h` | +23.39 | +880 | 3/3 |
| All three together | **+121.28** | **+7820** | **2/3** |
| `has_customer_history` | 0 | 0 | 0/3 |

单项收益不能直接相加。联合方案已实测，开发窗口 score 为 `[41590, 46690, 26995]`；CatBoost16 为 `[42670, 45890, 26280]`。联合 XGBoost 在 D2/D3 高于 CatBoost，D1 仍低于 CatBoost。

`has_customer_history` 单独删除保持分数不变，但未另加到三项联合删除中，因此不能把尚未训练的 14 项组合当作已验证结果。

六月 XGBoost18 → XGBoost15：TP 455→460、FP 215→305、FN 19→14，score 19775→20075。按主 score 应保留净收益，不能只因误报增加否决；同时也不能忽略这一操作代价。

最新独立 QA：3046/3046 检查通过，26640185 行保存的预测被检查。行为工程轮 QA 为 2235/2235，通过记录不等于新 clone 已重做完整历史 QA。[逐项结果](../models/leave_one_out/RESULTS.md)

## Fixed-input parameter retuning

后续本地搜索完成：CatBoost12组、XGBoost16组（含两套既有基线），26个新配置、78次拟合。主排名最优分别为 CatBoost depth10/800树/LR0.05/L2=30，和 XGBoost depth10/1200树/LR0.03/lambda30/min_child_weight5。平均增量分别为 +30.33 和 +3.89/万笔，正向窗口分别为2/3和1/3；XGBoost总分 -265，因此其增益很小且混合。两模型最优均未加深至12。

CatBoost L2=10、800树方案是总分最优：总分+1240、3/3窗口改善，平均增量+27.31/万笔；作为独立次级候选保留。选择在新六月诊断前锁定，没有根据六月重选。独立QA 1988/1988通过，核验18229024行预测。[完整结果](../models/parameter_retuning/RESULTS.md)、[参数候选注册表](../models/parameter_retuning/selected_models.json)。原默认参数/模型未覆盖，这批本地后续工作未推送。

## Raw third-tier screening

固定 CBT01 / XGT02 最优参数，现有CB16 / XGB15输入不变，加入原始性别、州、城市人口、客户经纬度及商户经纬度。按五个自然组、全部坐标、全部七项，完成14个分支、42次拟合，无新增距离、变换、手工交叉或历史特征。

所有分支的开发期等窗口平均 score 均低于各自基线，没有平均正增益的自然组，故预设的条件联合不触发。两模型均保持已有输入。商户坐标最接近，但 CatBoost 平均-10.68/万笔、XGBoost -18.66/万笔；CatBoost总分+205仅来自1/3窗口，六月反降200。全部七项一起加入分别为-37.32、-70.74/万笔。独立QA1151/1151通过，核验10378966行预测。[完整原始变量实验](../models/raw_tier3/RESULTS.md)。

## Selected-feature engineering, fixed retuned parameters

仅对已选字段做五组11项工程，未引入第三档字段，完成13分支、39次拟合。两模型均由全部11项分支胜出：CatBoost16→27，平均2956.78→3015.86/万笔（+59.08），总分115250→119930；XGBoost15→26，平均2964.38→3011.86（+47.48），总分115010→118005。均2/3窗口提高。CatBoost单组均未提分，XGBoost正增益三组联合+25.06，仍不及全组；尚未证明11项各自必要。

六月复用诊断分别20030→20535及20380→21290，不用于重选。QA1086/1086，核验9,834,517行预测；49个独立历史重算点和682,991行前缀一致性检查通过。[中文结论](../models/selected_feature_engineering/FINDINGS.md)、[完整结果](../models/selected_feature_engineering/RESULTS.md)、[新候选注册表](../models/selected_feature_engineering/selected_models.json)。

## Capacity retuning on engineered CB27/XGB26

固定工程后27/26项输入，预先声明两模型各8组新配置，完成48次拟合。CatBoost均值最优CBE01 depth10/1200树/LR0.05/L2=30：3015.86→3016.85/万笔（+0.99），2/3窗口提高，但总分-310，原800树基线仍为总分最优。XGBoost均值/总分均选XGE05 depth10/1600树/LR0.03/lambda10/child1：3011.86→3070.68（+58.82），3/3窗口提高，总分+2790。加深至11/12的已测配置均未胜过各自原基线。

六月复用诊断CatBoost20535→20665；XGBoost21290→20745（误报212→351、漏报9→8），未据六月重选。QA1285/1285通过，核验11,731,198行预测。[中文结论](../models/engineered_retuning/FINDINGS.md)、[完整结果](../models/engineered_retuning/RESULTS.md)、[主均值/总分候选](../models/engineered_retuning/selected_models.json)。

## Ablation of the eleven new engineered fields

固定CBE01/XGE05参数、原16/15项不动，完成22项单删、10组删除、2个全新项删除及4个条件组合，共38分支、114次拟合。CatBoost删小时活跃加速，27→26，平均3021.96（+5.11/万笔，总分+15，1/3窗）；XGBoost删按类别支持度收缩的金额偏离，26→25，平均3087.01（+16.33，总分+630，2/3窗）。两模型正向单删项联合均不如各自最优单删。

XGBoost条件依赖最强：近7日金额差额、类别/个人长期均值比、小时sin，单删损失77.84/61.39/38.89；但只留这三项仍较完整模型低50.22/万笔。CatBoost前三为小时cos、sin、类别/近7日均值比，三项方案低10.08。关键项存在，但未证明只需三项。

六月精简候选CatBoost20665→20950；XGBoost20745→20580（FP351→144、FN8→16），未据六月重选。QA2822/2822通过，核验25,727,970行预测。[中文结论](../models/new_feature_ablation/FINDINGS.md)、[完整表](../models/new_feature_ablation/RESULTS.md)、[最新候选](../models/new_feature_ablation/selected_models.json)。

## Fine local 3x3 grids on fixed26/25 inputs

两模型各完整3×3树数/L2网格，中心配置复用，新增16配置/48拟合。CatBoost树1000/1200/1400×L2 20/30/40，固定depth10/LR.05；XGBoost树1400/1600/1800×lambda5/10/15，固定depth10/LR.03/child1。输入和其他设置不变。

CatBoost均值选CBG02（1000树/L2=30）：3021.96→3029.75（+7.79/万笔），2/3窗，总分+405；总分候选CBG01（1000树/L2=20）平均3029.72、总分120290。XGBoost八个新配置均不及原1600树/lambda10中心，保持平均3087.01、总分121425。CatBoost主候选六月20950→20655，未据六月重选。QA1288/1288，核验11,731,198行预测。[中文结论](../models/fine_grid_26_25/FINDINGS.md)、[完整结果](../models/fine_grid_26_25/RESULTS.md)、[最新候选注册表](../models/fine_grid_26_25/selected_models.json)。

## Current direction

最新主均值候选见fine_grid_26_25/selected_models.json：CatBoost26 depth10/1000树/LR.05/L2=30；XGBoost25 depth10/1600树/LR.03/lambda10/child1，保持上一轮。CatBoost这次仅小幅开发改善且六月回落，XGBoost局部网格无新增收益。所有输入保持26/25项，旧配置/完整27/26及此前基线保留。未恢复此前删项、未使用第三档原始字段、未训练/提交官方测试预测、未推送本地研究。不能称全局最优或跨期问题已解决。

## First authorized official-test prediction

用户已授权生成可提交文件。使用当前XGBoost25参数（depth10/1600/LR.03/lambda10/child1），最终拟合截至2025年5月底的1,315,218行；6月87,778行单独校准阈值0.002593598561361432，不在校准后回填重训。联合事件缓存只用于严格过去、无标签历史；test不参与模型或词表拟合。客户出生日期/邮编格式统一后匹配，训练前缀与旧缓存复现，测试逐笔和未来前缀审计通过。

最终文件位于本地忽略目录`outputs/submission_xgb25_final_20261022/submission_xgboost25_ready.csv`。按用户提供的Dummy示例ID顺序输出469,843行、两列ID/is_fraud、整数0/1，ID集合完整无重复。最终模型训练参数在保存前记录，重载预测和独立同配置重训完全复现，格式核验通过。初次运行的后加载参数元数据检查失败已留存，最终实现为`scripts/predict_xgb25_final.py`及`format_xgb25_submission.py`。

预测93,323笔为欺诈（19.86%），明显高于6月校准期标记率0.77%；不能把这些标记数当真实欺诈数，也不能根据无标签test报告真实score/FPR。未据此改阈值。此后“没有官方预测”的旧记录仅描述历史阶段；目前已生成文件，但尚未上传Kaggle、没有leaderboard结果或Git push。

## Additional authorized prediction files: CatBoost26 and historical16/15 inputs

已完成当前CatBoost26 CBG02（depth10/1000树/LR.05/L2=30）的预测；另按用户标注生成旧输入CatBoost16 CBT01（depth10/800/LR.05/L2=30）与XGBoost15 XGT02（depth10/1200/LR.03/lambda30/child5）。三者都沿用截至5月底训练、6月校准阈值、不回填重训的统一最终训练规则，特征/超参数不变。与此前XGBoost25形成四份独立候选，均为469,843行ID/is_fraud、严格匹配Dummy示例ID顺序，模型/特征/校准/重载/格式核验通过。

本地文件：`outputs/submission_catboost26_final_20261022/submission_catboost26_ready.csv`；`outputs/submission_previous_baselines_20261022/catboost16/submission_catboost16_ready.csv`；`outputs/submission_previous_baselines_20261022/xgboost15/submission_xgboost15_ready.csv`。四份清单与精确参数见`outputs/submission_index_20261022.json`和md。

CatBoost26标记124,378笔（26.47%，6月校准0.64%）；CatBoost16标记141,018（30.01%，6月0.68%）；XGBoost15标记89,034（18.95%，6月0.86%）。旧输入也出现明显标记率上升，不能将现象完全归因于新11项工程。标记率不是FPR，实际test score未知；没有据test标记率改阈值或选择优胜者。未上传Kaggle或push。

## Workspace tidy; sealing cancelled

用户随后取消模型封存并要求不再运行模型代码。已移除新增的重复封存目录和active registry，撤出封存工具；保留原实验目录、原训练权重、四份小型提交CSV及关键数据。历史逐笔压缩预测、重复/过时缓存和临时文件已清理，旧QA仅作为当时执行记录保留。取消后没有再训练、预测或模型重放。

本次整理后入口为根README、models/README.md、outputs/README.md、scripts/README.md及docs/WORKSPACE.md；用户提供的真实公开榜结果和完整模型关键数据集中在docs/LEADERBOARD.md与data/leaderboard_results.json。没有Git push或新的Kaggle提交。

## Teammate ziang branch: static review only

用户报告队友模型公开榜149,210。GitHub已确认ziang分支提交b7861562d167e752a25d7728740ce6c1a4bdbc7a，与main无共同祖先。只读源码及Notebook保存输出，未切换分支、合并或运行训练代码。最终Notebook配置CatBoost800树/depth8/LR0.05，共50项输入，核心新背景为全局1/7日相对频率、全体同类别7日金额水平和丰富个人历史；六折三月块OOF选阈值、全标签重训，保存test标记率2.9823%。与我们前推验证/6月校准的口径不同。

详见reviews/ziang_b7861562/REVIEW.md及来源Git blob记录。当前149,210仅为用户提供结果，与具体仓库CSV绑定未核实；代码还需检查同秒历史、阈值同分处理及输出重要性表版本不一致。该静态审阅时尚未执行新的训练。

## New context incremental experiment (authorized after cleanup)

用户随后明确不复刻队友整体方案，授权构造此前缺少的特征并加入我们的模型验证增量。新目录`models/new_context/`，固定最新CB26/XGB25参数和原向前时间划分、前期阈值校准规则。新增35项：全局近1/7日频率20项、全局类别金额基准2项、个人历史统计10项、地理距离/速度3项。四组各自加入及全部联合，预先声明10个分支/30次拟合；复用旧baseline汇总，不重训baseline。所有历史继续严格排除同秒，不输入标签，不读取官方test；不恢复raw category，不调参，不上传。结果统一写入该目录MD/JSON，不新增展示可视化或原生模型副本。

本轮已全部完成：联合候选CB61平均3511.79/万笔（+482.04，3/3窗，总分+21280），XGB60平均3500.76（+413.75，3/3窗，总分+19785）。个人历史10项为两模型最强单组（+438.40/+397.11）；全局频率20项和全局类别金额2项亦均3/3提分。地理3项单独为−49.81/−18.17，尚未进行联合删除，不能断言其在联合模型中无用。六月锁定后诊断为23395/23690，未据此重选。47个历史点×35项独立重算、合成边界测试、30折6322270行概率复核及275项独立契约检查通过。精确输入/参数与结果见`models/new_context/selected_models.json`、`FINDINGS.md`、`RESULTS.md`。没有新公开榜结果。

## Score-derived cost-sensitive training

用户要求依据score权重改变训练目标并检查不平衡设置。审计当前训练源码及已记录参数：CatBoost普通Logloss、未启用class_weights/auto_class_weights；XGBoost binary:logistic、scale_pos_weight=1；没有类别重采样或sample_weight。此前score主要用于前期校准阈值及开发候选选择。三窗口训练欺诈占比0.74%–0.78%，正常/欺诈数量比127–135；该数量比不同于score错误成本。

新授权对照目录`models/cost_sensitive/`：由score=50P−150FN−5FP推导成本比30:1，采用CatBoost class_weights=[1,30]、XGBoost scale_pos_weight=30，其余参数、61/60项输入、时间划分、词表和原始score阈值规则不变。仅两组新配置/6次拟合，不叠加自动Balanced或数量比，不复制特征缓存，不读取官方test。加权Logloss是平滑替代目标，并非直接对离散score求梯度。

6次拟合完成，复核1264454行校准/开发概率与全部非权重参数通过。CatBoost平均3511.79→3504.94（−6.85/万笔，2/3窗，总分−255），XGBoost3500.76→3496.31（−4.45，2/3窗，总分−605）。开发FN分别33→35和34→40，尽管FP下降，漏报成本抵消收益。六月锁定后诊断23395→23675、23690→23695，未据此重选。按既定开发均值标准继续保留未加权61/60项baseline；成本30倍仅为对照，不能据此否定其他权重。精确结果见cost_sensitive/FINDINGS.md、RESULTS.md和selected_models.json；未生成新公开榜预测。

## New-context ablation (unweighted)

用户保留未加权设置，要求检查新增变量去除后是否提分或基本持平。新目录`models/context_ablation/`，固定完整CB61/XGB60作为共同对照，旧26/25项输入不动，对新增35项逐项单删，并删除四个自然组各一轮，共78分支/234次拟合。所有参数/窗口/词表/原始score阈值规则固定；不重训已有baseline，不重构或复制大特征缓存，不读取官方test。近似持平预设为平均变化±5/万笔且所有窗口变化均±10/万笔内，属于实践容差而非统计等效。固定候选完成后统一读取分数，禁止机械合并单项可删集合；额外联合删减需另行确认效果。

用户要求节省token、不要反复确认进度，已设置约4小时后的同线程延后检查（automation-2），原训练继续后台运行，不再逐次跟踪。之后用户报告旧XGBoost15公开榜26,550，比XGBoost25的22,420高4,130；来自2026-10-22 America/New_York用户消息，未独立查询。待当前消融全部完成后再统一分析本地/公开榜排序差异。另记录提交入口与明确授权门槛：只有用户要求“上传并读取分数”才使用Kaggle提交，每两小时最多4次，提交前核查真实提交时间和滚动额度。本次仅更新记录，无Kaggle调用、无提交、未读取运行中间分数。

2026-10-23 America/New_York按用户要求保存一次性进度/并行检查：已观察148/234拟合、48/78分支，已运行约5.24小时，粗估余约3小时。当前本来就是4个ProcessPoolExecutor进程、每模型4线程（约16训练线程）；单次2秒CPU样本67.3%，可用RAM6.82/33.75GB。未实测增加进程的加速比，6进程相对4进程的理想处理能力仅为1.5倍，可能受内存与线程争用削弱。当前executor不能热改并发；本次不重启、不重复提交分支、不改模型/进程参数、不读取中间score。快照见models/context_ablation/CHECKPOINT.md及checkpoint_20261023.json；后台继续运行，仍维持延后检查。

2026-10-23 02:56 America/New_York训练/QA完成：78分支、234拟合，复核49313706行校准/开发概率，参数/样本量/阈值/utility及冻结哈希通过。随后按用户询问完成最终汇总并删除automation-2。两模型均以整组删除20项global_frequency为开发均值/总分最优：CB61→41，平均3511.79→3540.08（+28.30/万笔，总分+1625，3/3窗）；XGB60→40，3500.76→3552.85（+52.09，总分+2055，3/3窗）。六月复用诊断对应23520/23470，未据此重选；XGB较完整模型23690回落220，说明不能只挑有利窗口。

单删稳定提分（预设均值>5且至少2/3窗）CB1项、XGB8项；近似持平（均值±5且每窗±10）CB1项、XGB12项。CB最佳单删global_category_logmean_7d +11.00；XGB最佳单删personal_sum_24h +30.61。个人历史10项整体删除为−110.19/−71.69；personal_ncat_24h单删为−75.40/−18.04，仍有明确条件贡献。地理组删除CB−11.34、XGB+9.53，不能把两个算法的精简方案混用。所有单项/组结果与近似持平名单见models/context_ablation/FINDINGS.md；未机械合并删项，未追加拟合、Kaggle提交或Git push。

本地/公开榜排序的解释边界：XGB15公开26550高于XGB25的22420，证明该次本地排序未转化为公开榜排序，不能据此把差异全归因于变量数，因为两者树数、L2、child_weight和6月校准阈值也不同。当前删除全局频率在完整新上下文中有益，不否定它相对旧25/26输入单独加入时的增益，更不等于否定队友不同管线中的频率特征。开发窗口及六月反复复用、官方test跨期且公开榜仅约30%，因此41/40项候选仍需在明确授权后提交验证；当前没有新公开榜结果。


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


## Current40/40 old-policy predictions complete (2026-10-23)

`scripts/predict_context40.py`完成原方案两个最终拟合和QA。输出outputs/submission_context40_20261023/{catboost,xgboost}/submission_{catboost,xgboost}40_ready.csv，每份469843行，Dummy顺序ID/is_fraud整数0/1，约4.6MB。拟合preJune1315218行，六月87778行仅选阈值；CB阈值.22856138635349366、标记18997（约4.04%），XGB阈值.028285495936870575、标记22325（约4.75%）。标记率不是FPR，实际test score未知，未据标记率改阈值。严格过去/同秒排除、训练前缀float32复现、test抽样/未来前缀、参数/独立阈值/格式QA通过。没有封存原生模型；保留两份CSV及紧凑概率。没有上传/push。新training_policy实验将复用其六月前推校准概率，但不改这些旧方案结果。


## Training policy screen complete (2026-10-23)

14/14历史拟合、24策略窗口QA通过。原单月留出流程CB3557.75/XGB3567.45每万笔；单月阈值+纳入校准月重训3557.52/3562.56（−0.23/−4.90）；3月前推OOF+留出3548.45/3561.27（−9.30/−6.18）；3月OOF+重训3525.67/3562.11（−32.08/−5.34）。总体最优两模型仍原流程。全标签候选按refit下更好的单月阈值生成，不代表局部证据支持全量优于留出。CB单月refit总分+135但平均−0.23，不能混用口径声称提分。本轮未测队友双向6块OOF，不应把结论扩大为所有多月阈值无效。models/training_policy/FINDINGS.md记录；final两份完成以outputs/submission_training_policy_20261023/results.json为准。无上传/push。


## 2026-10-23 current public results and final outputs

用户截图报告旧方案CatBoost40=135310、XGBoost40=133025，距队友149210分别13900/16185，CatBoost为目前自身公开最佳。对应outputs/submission_context40_20261023/，preJune拟合/June阈值，不是全标签文件。精确提交时间/上传字节未独立核实，无Kaggle调用；记录data/leaderboard_results.json、docs/LEADERBOARD.md及archive截图。原25/26到40的跨阶段公开提升说明新增背景方向整体有效，不能归因到单独某组；本地/公开排序仍存在反转，不能仅凭本地单删就断定公开无用。深度8、raw category在新背景下、队友六块OOF尚未在当前40项条件下隔离测试，3月严格前推阈值阴性不等同否定队友方法。

training_policy全部完成：14历史+2全标签拟合，QA通过。全标签输出outputs/submission_training_policy_20261023/{catboost,xgboost}/submission_{catboost,xgboost}40_full_labels_ready.csv。CB标记19808（4.22%），XGB23076（4.91%），都不是FPR；真实public未知。原阈值与总体筛选结论保持，不用test标记率选择方案。当前不启动额外训练/提交/push。


## CatBoost factorial interaction authorized (2026-10-23)

用户选择此前建议的2×2×2实验：`models/category_frequency_depth/`固定当前CatBoost40，深度8/10×raw category开关×20全局频率整组开关。8配置含1复用baseline，新增7配置/21拟合，6进程×每模型4线程。1000树/LR.05/L2=30/seed7406、未加权loss、fit-only分类适配、原前推窗口与阈值规则不变。category开启为分类输入，频率复用严格过去float32缓存；当前40列及其他派生项保留。完整设计/冻结哈希/预检通过，不改XGBoost/旧文件。不启动融合、更多HPO、训练策略改变、官方test或提交/push/封存。全部完成后统一读取score，锁定后六月诊断不重选；报告条件增量和差异中的差异但不称统计显著。成功折复用，不重复训练。


## CatBoost40全标签公开对照（2026-10-23）

用户新截图报告submission_catboost40_full_labels_ready.csv=132905；原submission_catboost40_ready.csv=135310，全标签版本下降2405（约1.78%）。当前自身公开最佳仍为原版CatBoost40，135310，距队友149210差13900。图中XGBoost133025对应submission_xgboost40_ready.csv，不能当作全标签XGBoost结果；后者仍未报告分数。来源本地archive/leaderboard_evidence_20261023/user_catboost40_full_labels_score.png，未独立查询Kaggle，实际提交时刻未知。

两版CatBoost输入、超参数、固定阈值相同，主要区别是额外纳入六月标签重训；该对照支持“全标签重训并迁移原阈值”没有改善本次公开分数，不能泛化为所有全标签/OOF阈值方案都无效。不能从score反推FP/FN。保留原版为当前public champion，全标签版保留为已测对照，不追加阈值/权重/训练搜索。正在运行的models/category_frequency_depth/完整因子实验不变，不读取中间分数、不重启。没有上传或push。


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


队友复现启动时WinError5拒绝建立CSV硬链接，发生在任何模型拟合前。保留冻结原runner/protocol及失败日志；新增replay_paths.py在原配置单元后仅覆盖DATA_DIR/OUT_DIR，原算法单元代码不变，resume_comparison.py调用原互换验证/汇总函数。qa/runtime_path_repair.json冻结恢复来源；最新session75077，不重复启动。没有改变模型/参数/特征/原同秒或阈值语义，也没有重训成功部分。


队友原样7拟合已全部完成（6块OOF+全标签），结束元数据检查因CatBoost1.2.8在构造时规范化移除thread_count=-1而失败；已用finalize_native.py从保存的executed.ipynb/OOF/原CSV/原生参数恢复QA，原输出和紧凑概率逐值匹配，原构造调用明确传-1，非训练参数更改。原7拟合没有重跑，失败日志保留。实际pooledOOF492070，比Notebook保存492410低340，阈值约.0198，原扫描效用与实际阈值效用一致；跨依赖/硬件差异待完整对照，不能将CSV赋予public149210。现在仅用resume_after_native.py继续余3个队友向前拟合和12个本方6块对照；不要调用旧硬链接/元数据失败入口。最终报告仍待剩余15拟合和QA完成。


队友原样7拟合与3向前拟合均已完成；我们的12个6块对照在Windows spawn时因同名run_comparison导入到capacity_comparison脚本而中断，未开始成功自有拟合。冻结源未改，新增resume_block_comparison.py按绝对路径/唯一模块名加载主引擎并用于子进程，最新session32671。保留此前10次拟合不重训；只继续剩余12次，6进程×4线程。恢复日志block_resume.log及qa/spawn_recovery.json，勿用旧入口重启原样7拟合。


## Teammate replay/comparison COMPLETE (2026-10-23 America/New_York)

22/22新增拟合与最终QA完成（UTC2026-10-24 01:15=纽约10月23日21:15），原始Notebook算法单元不改，仅数据/输出路径适配，原同秒/阈值语义保留。队友原样OOF492070，比保存492410低340；原阈值实际score与扫描声称一致，本次无tie虚高。

同六块OOF：队友492070，CB40=460220，XGB40=471080，队友6块全胜；分差31850/20990，约70%集中2024上半年。队友相对CB多TP166、少FP1390；相对XGB多TP130、少FP298，分差主要由漏报成本贡献。相同向前验证：队友平均3514.01/万笔、pooled141300；我们CB3557.75/143510、XGB3567.45/143920，三个窗口均我们胜。验证排名反转说明不能继续默认原三窗完全代表竞赛，也不证明六块双向CV无偏；我们三窗反复调参/筛特征、OOF阈值复用标签均须说明。

实际队友CatBoost L2=3/has_time=False，自己L2=30/has_time=True，双方Plain/MVS/SkipTest相同。此前仅depth8/10×category/frequency的21拟合没有覆盖队友这组参数。详细报告models/teammate_comparison/FINDINGS.md、REPORT.md、PARAMETER_COMPARISON.md，机器指标comparison_results.json。public149210/135310/133025均用户旧报告，本次无新上传/publicscore，不给复现CSV自动赋149210。原样7拟合元数据规范化和Windows spawn导入冲突已用独立恢复入口处理，保留失败日志/来源、成功10拟合未重训。当前任务complete，无后台对照拟合，勿重复启动；没有新HPO/push/原生封存。


## Six-block OOF submission candidates complete (2026-10-23)

用户要求用队友六块OOF方法生成当前模型预测。scripts/predict_block_oof40.py复用已QA的CB40/XGB40六块OOF和全标签最终测试概率，0新增拟合，固定40项/超参数/严格过去历史不变。按队友原best_threshold选择全部OOF阈值，并独立tie-safe复核；最终仍为全部1,402,996标签训练的单模型，不是六折融合。

outputs/submission_block_oof40_20261023/保存两份469843行、各4587333字节CSV及protocol/results/README。CB阈值0.15021418804362022、标记21395(4.55%)；XGB阈值0.09516046941280365、标记19884(4.23%)。原OOF460220/471080仅阈值开发分数，非网站分数；同OOF选阈值评估存在选择偏差、较早块有未来训练标签。测试标记率不是FPR且未用于选择。OOF行ID/标签/原六块/各折哈希、固定参数、全标签模型来源与旧CSV决策一致性、来源哈希、Dummy顺序和二元格式QA通过；旧文件未覆盖。未新训练、提交/查分、push或封存。公开最佳仍旧CB40=135310，不把队友149210归因于验证方法或赋给新文件。


## Six-block OOF public results (user screenshot)

用户截图：CB40 sixblock OOF=133345，XGB40 sixblock OOF=133205。相对原preJune/June方案135310/133025为-1965/+180；CB相对同一全标签预测、June阈值132905为+440。XGB全标签June阈值仍无已报公开分，不能将+180全部归因于阈值。图片与本地文件名相符，实际上传字节/时间未独立核验；未调用Kaggle。当前公开最佳仍CatBoost40=135310，距队友报告149210差13900。新阈值候选未填平差距；不能证明所有验证/训练方式均无作用，也不能将既有三向前窗口上删除的变量称为普遍无效。下一步尚未授权运行，建议以队友原始管线为锚点进行特征集/参数互换隔离，避免继续仅优化反复使用的旧窗口。


## Six-block feature selection authorized and running (2026-10-23)

用户要求改用六块OOF，当前CB40/XGB40逐列单删，再逐项加入队友变量与历史近似持平删项。新目录models/block_feature_selection/，run_block_selection.py，execution_context.json为运行入口，session14340，6进程×4线程。预检通过：1,402,996行/10,593正例、六个三月块ID/标签/时间一致；原12折基线复用且score精确复现CB460220/XGB471080。当前固定40项参数/seed/未加权loss，不自动调整队友参数。主排序改为pooled OOF官方总score，不与旧3窗等权平均混用；一组共同OOF上选一个tie-safe阈值，六块增益辅助、不作未披露否决。

阶段1各40次独立drop，共80配置/480新拟合，不机械合并删除；全部完成QA后，分别从原始或实际测过的单删中锁定最高pooled分候选。阶段2以该候选为共同基准，对队友全部50项来源逐一添加缺席信息，及context_ablation/earlier_engineering_ablation/leave_one_out历史单删近似持平列（原均值±5、每窗±10/万笔）。来源已冻结，实际缺席候选和拟合数仅在阶段1QA后锁定；各项独立，不累加、不自动联合。队友列peer__保留原始缓存语义/同秒先前行，与自己严格同秒排除明确区别；精确值且分类角色同一才去重，目前peer amt和new_merchant有精确别名，其他相近历史仍测。数值peer hour与分类own hour不同。

columns/按列npy mmap约1.29GB，逐任务仅加载所需列，6进程；每成功折保存概率/schema/参数/hash，可恢复不重训。pipeline.lock阻止重复controller。所有80单删结束才读结果，阶段2自动接续；无反复轮询中间score。OOF用于变量和阈值选择非独立评估，早期块使用未来标签。无官方test读取/新预测、Kaggle提交查分、push、HPO、权重或新特征工程。此授权只覆盖这两阶段；结束后FINDINGS.md/selected_models.json/qa/verification.json和progress.json记录，不自动扩量。旧阶段文件不变。


## User-paused ablation; lightweight six-block search authorized (2026-10-23)

用户明确暂停旧消融，优先保持六块OOF和当前40项feature测试轻量化参数并记录训练时间。session14340已终止，PID53412已在非隔离进程检查中确认退出、无遗留多进程子进程；旧block_feature_selection成功6折保留，pause_record/progress/execution_context标记paused_by_user，旧pipeline.lock留为.paused记录。不得自动恢复单删/加回，也不把暂停称实验失败。

新models/block_lightweight/run_lightweight.py固定CB40/XGB40输入/原seed/L2/has_time/学习率/未加权loss，六个三月块及pooled官方score/tie-safe共同阈值。CB depth6/8×400/800树，XGB depth6/8×800/1200树，8配置48拟合，复用原depth10的12折基线；6进程每模型4线程。每组6折完成后再派发下一配置，所有分支完成后统一读score。复用1.29GB原列缓存中所需40项，不复制大缓存，不读取official test。

纯model.fit训练时间、数据适配、predict和整折墙钟分别记录，逐折与候选总和/均值/跨度均报告。原历史fit_seconds含训练/预测/检查点，不能伪称纯fit加速比；6进程并行计时并非独占机器性能。参数/特征/原生配置/概率/元数据/阈值QA后汇总FINDINGS.md/results.json/timings.csv。主排序仍pooled score，耗时独立呈现，不新增隐性选择门槛。无队友变量、早停、权重、额外HPO、官方test预测/提交/查分、push或权重封存。旧消融保持暂停，搜索完成不自动恢复。


## Lightweight search directory recovery

原轻量化session20853在17/48折后因child mkdir WinError5中断；原failure.json/execution.log/冻结run_lightweight.py和protocol不改。resume_directories.py在主进程顺序预建并写入探测全部48输出目录，逐折复核17成功折/参数/schema/概率hash，保留全部成功折，不重训。qa/directory_recovery.json记录成功折来源/冻结脚本与协议/hash；最新session42489，resume_execution.log，从剩余31折继续同8配置。失败原因的底层来源未证实，不断言必然是并发目录竞争。没有改模型/参数/特征/OOF或线程，也不恢复旧变量消融。

恢复时catboost d8/n400只剩1折，该折并发负载与原5折不同；该候选六折开始至结束跨度包含中断停机，不能当连续训练时长。逐折纯fit计时仍真实，比较速度要说明负载/恢复差异，不据此宣称严格加速倍数。旧运行已退出；不要启动旧入口或重复训练。


## Six-block lightweight search complete

48/48拟合与QA通过，固定当前40项与六块OOF，仅测试更小depth/tree；纯训练/预测/整折计时见models/block_lightweight/timings.csv，结果与局限见models/block_lightweight/FINDINGS.md。旧block_feature_selection仍按用户要求暂停，不自动恢复；无官方test/提交/push。


## Fine lightweight search authorized (2026-10-23)

用户要求在现有轻量化最佳基础上更细搜索，争取分数不降而更快。models/block_lightweight_fine/run_fine.py保持当前40/40输入、六块OOF、原其余参数。CB depth7×600/700/800与depth8×600/700；XGB depth5×1000/1200与depth6×900/1000/1100。10新配置60折，6进程每模型4线程。前轮最佳CB8/800=467730、XGB6/1200=477635及12折概率/纯fit计时复用，不重训已成功基线。

新选择规则严格要求本地pooled OOF score>=冻结前轮最佳，且观察到平均纯fit时间更短；合格中选最快，另列最高score和Pareto候选，无合格保留原基线。不用容差偷换分数不降，不把OOF声明成public保证；逐块增益辅助。旧基线与新计时同6进程×4线程但负载不同，观察加速不代表严格独占硬件速度。逐折训练/预测/适配/整折计时保存。本轮60拟合，以progress为准；qa/preflight通过，全部输出目录已在父进程顺序预建并写入探测，规避上次mkdir失败的触发条件；原脚本/数据/协议不变。

大消融仍用户暂停，不自动恢复。无官方test读取/预测/提交查分、push、新权重、特征工程或额外调参。完成后FINDINGS.md/results.json/selected_models.json/timings.csv统一汇总；不读取中间分数或频繁检查。


## Fine lightweight search complete

60/60拟合与QA通过。结果models/block_lightweight_fine/FINDINGS.md；严格以前轮OOF分数不降为门槛，在达标配置中比较平均纯训练时间，最高分候选另存。timings.csv保留逐折计时，旧基线负载差异仍需说明；旧变量消融保持暂停，无官方test/提交/push。


## Fast model feature campaign restarted by user (2026-10-24 America/New_York)

用户接受速度优先CB depth7/600与XGB depth5/1000，要求搭配六块OOF重启先前实验并估时。新models/block_feature_selection_fast/run_fast_selection.py，configs/speed_screening_models.json记录此工作配置；6进程×4线程，40项特征/其他参数/六个三月块与pooled tie-safe阈值固定。轻量基线从fine原12折复用并独立重算CB464850/XGB477360；原高分参考CB8/800=467730、XGB5/1200=478655的12折也复用。原depth10消融已成功6折保持暂停历史，不混用新配置，源码/protocol/缓存不改，1.29GB缓存原地复用。

阶段1当前各40项独立drop，共480拟合，原始模型及实际单删中最高pooled score锁定，不机械合并。阶段2以各自锁定候选为基准，逐项加队友原50项中缺席/非精确重复信息，及原历史near-zero列，原候选来源/别名规则沿用；实际候选数在阶段1QA后冻结，目前估CB49、XGB56配置，约630拟合。所有分支独立，不累计添加。两阶段最终实际最优如果特征变动，按用户认可的“重要候选高分复核”，再用CB8/800与XGB5/1200各最多6折复核（总<=12），与各自高分基线比较，不能混用轻重参数增益。

逐折纯fit/predict/适配/整折时间、原生参数/schema/预测概率hash保存。全部目录主进程顺序预建写入探测，按配置六折派发，成功折可恢复。预检QA通过，冻结来源不改；最终以qa/completion.json（而非仅qa/verification.json，两核心阶段）为全部结束标志。estimated runtime按已测174.3/121.1秒每折：单删3.5–4.5小时，加回4.5–6小时，两阶段8–11小时，高分复核另最多约30–60分钟；候选数、机器负载和QA开销不确定，runtime_estimate.json记录依据。不要频繁查看中间score。

本授权重新启动的是新速度配置实验，不自动恢复旧depth10进程。不读取official test/生成提交、Kaggle上传查分、push、模型封存、新特征工程或额外HPO。OOF反复选择不是独立盲测，未来标签训练较早块的局限保留，所有结论仅本地。完成后FINDINGS.md/selected_models.json/confirmation_results.json与timings.csv统一汇报。


## Fast six-block feature campaign complete

速度优先配置单删/逐项加回及条件高分复核完成，QA见models/block_feature_selection_fast/qa/completion.json；结果FINDINGS.md/selected_models.json/confirmation_results.json，逐折耗时timings.csv。原depth10实验仍保留暂停记录，无test/上传/push。


## Previous-positive-only followup authorized (2026-10-24)

用户限制本轮：不要全测，优先上一轮单删/单加有正增益但未入选的变量。models/block_positive_followup/run_positive_followup.py固定当前最佳40项CB477600/XGB492855与速度配置CB7/600、XGB5/1000、同六块OOF/其他参数。候选依据上一轮pooled整数score gain>0，不额外套显著性/topK阈值。仍在当前模型的删除非赢家CB1（past_count）、XGB14；未在当前模型的添加正增益非赢家CB39、XGB25。共79配置474折，前轮185配置1110核心拟合的43%（减少57%）；正增益添加较多，不宣称只剩少数几个。

先90折独立条件单删，选当前或最佳实际单删；随后锁定共同基线对64正增益候选做384折独立条件单加，不做全量、负/零增益、机械合并、笛卡尔积或额外联合搜索。上轮正增益仅筛选来源，不表示新背景仍有效。预检QA复现新轻量40项基线及高分同40项基线，24折复用；按ordered feature lists核查所有可能阶段2基线，无重复旧已测集合。全部目录父进程顺序预建/探测，6进程×4线程，逐折概率/schema/native/hash/纯fit计时，可恢复成功折。

最终如输入变化，每模型最多6折高分复核（总<=12），参照的是上一轮同40项高分复核CB477280/XGB493025，而非更旧原始输入；不混用差值。估核心4.5–6小时、复核15–30分钟，依据上轮全campaign平均CB236.3/XGB127.8秒每折，runtime_estimate.json详列。全部结束以qa/completion.json为准。保持安静，不频繁读取中间score；完成统一FINDINGS/results/confirmation/timings汇报。不读official test/生成提交/上传查分/push/封存/调参，新旧源码和缓存不改，旧depth10实验仍暂停。


## Previous-positive conditional followup complete

models/block_positive_followup/完成条件第二步单删/单加及条件高分复核，最终QA见qa/completion.json。FINDINGS.md/selected_models.json/confirmation_results.json与timings.csv记录结果；只测上一轮正增益非赢家，无负/零候选、机械合并或新test/提交/push。


## Conditional iteration3 authorized (2026-10-24)

用户要求继续：仅XGBoost在当前最优上复测上轮正增益删项，然后两个模型复测仍可提分的添加项。models/block_positive_iteration3/run_iteration.py固定CB7/600与XGB5/1000、相同六块OOF与其他参数。最新轻量基线CB483335/XGB494070各40项，从block_positive_followup概率独立重算/复用；同当前输入高分参数参考CB481340/XGB494070也复用，24折来源通过QA。configs/speed_screening_models.json同步当前已完成基线，活动实验尚未选赢家。

阶段1仅XGB分别删除past_count、amount_to_past_mean（上轮+365/+155），2配置12折；CB不新增删除。选当前或实际最佳单删。阶段2固定该XGB参考及原CB参考，逐项复测上轮正增益非赢家添加：CB29，XGB2（peer__lcnt_state_1d、peer__rel_state_1d），31配置186折。合计198核心折；不回测负/零增益，不机械合并、不做额外联合、笛卡尔积或新变量。所有可能添加参考已核查无旧已测ordered集合重复，候选/来源在protocol冻结。添加后输入可能41，不强制40。

6进程×4线程，父进程提前顺序创建/写入探测目录，保存概率/schema/nativehash/纯训练等计时，成功折恢复不重训。最终输入变化候选高分参数各最多6折复核（总<=12），对比的是本轮起点同输入高分参考，不混旧更早基线。预估核心2.5–4小时、复核15–30分钟，旧耗时有单折很长离群，负载/休眠会改变ETA；runtime_estimate记录均值/中位/最大值。完成以qa/completion.json为准，FINDINGS/selected_models/confirmation/timings统一汇报，不频繁读中间score。

本地OOF重复用于选择、早期块使用未来标签局限保留。无official test读取/预测生成/提交查分、push、权重封存、参数搜索或新工程；旧depth10实验仍保留暂停，不自动扩量。


## Conditional iteration3 complete

models/block_positive_iteration3/完成仅XGB两项条件单删、CB/XGB正增益条件添加及条件高分复核。最终qa/completion.json、FINDINGS.md/selected_models.json/confirmation_results.json/timings.csv记录结果；无新test/提交/push或自动扩量。


## Current highest-OOF predictions authorized (2026-10-24 America/New_York)

用户要求当前最优模型预测，scripts/predict_selected_oof_best.py选择已测最高本地pooled OOF：CB40 depth7/600=483335（block_positive_followup selected），XGB41 depth5/1200=494305（block_positive_iteration3 high_confirmation）。虽然上次建议40项保守版本，此次按用户“最优”以最高score选择，XGB41只较同40项高分参考+235且1/6块提高，不宣称稳定增量。各阈值先独立重构6折并精确核验，CB0.032313011052014645、XGB0.011160393711179495。

新outputs/submission_oof_best_20261024/输出两CSV、protocol、feature QA、schema/native参数与紧凑测试概率；new final fits2，所有1402996标签拟合，阈值来自此前OOF不在训练内重选。原own joint缓存复用，new_context原函数重建joint own背景及原QA；只选用peer全局频率按原cnt/total与平滑公式重构，不重建无关队友个人特征。peer同秒先前行语义、own排除整个同秒语义分别保留。完整训练前缀/官方test独立点/合成边界/未来前缀QA；最终fit输入来自冻结OOF列精确复用（推理builder训练前缀核验旧own历史容差、newfloat32/peer精确），不默改原历史实验。source/参数/阈值/格式/Dummy顺序/重复推理QA后才提供文件。script/log/execution_context见输出目录，session59232勿重复启动。无Kaggle上传查分、push或原生权重封存，旧提交不覆盖。


## Highest-OOF prediction files complete (2026-10-24 America/New_York)

scripts/predict_selected_oof_best.py已完成2次全标签最终拟合和全部QA。outputs/submission_oof_best_20261024/catboost/submission_catboost40_oof_best_ready.csv：CB40 depth7/600，本地OOF483335，冻结阈值0.032313011052014645，标记18215；xgboost/submission_xgboost41_oof_best_ready.csv：XGB41 depth5/1200，本地OOF494305，阈值0.011160393711179495，标记15988。每份469843行/4587333字节，Dummy顺序ID/is_fraud整数0/1。全标签1402996拟合，无训练内阈值重选。

完整own joint历史/未来前缀、peer全训练前缀逐值、官方test19独立点（4同秒）和7合成边界检查通过；最终所有选用输入的重建训练前缀均bitwise精确匹配冻结列（含旧own列），fit仍使用冻结列。原生参数/顺序/fit-only词表/重复推理/全部来源hash和格式QA通过。纯fit CB130.69秒/XGB77.13秒，是本次顺序单模型4线程计时，不与先前6并行拟合时长直接宣称加速。记录results/qa/schema/native参数及紧凑测试概率，无原生模型权重。XGB41选择依最高本地score，不宣称其小幅单项增量稳定；未上传/查分、push，无新publicscore，已知public champion仍原CB40=135310。session59232完成，勿重复运行。


## New public scores reported by user (2026-10-24)

截图：submission_xgboost41_oof_best_ready.csv=145385，submission_catboost40_oof_best_ready.csv=141160。当前自身public champion改为XGB41=145385，距队友报告149210差3825（约2.56%）；CB差8050。相对原XGB40=133025增加12360，CB相对原135310增加5850。都是跨训练/参数/特征阶段的组合变化，不能归因于单一改动。对应outputs/submission_oof_best_20261024/，本地OOF494305/483335与public不同；标记率不是FPR。证据archive/leaderboard_evidence_20261024/user_oof_best_scores.png，data/leaderboard_results.json记录本地sha与来源，未独立核实上传字节/时间，无Kaggle调用。

用户提出下一方向：暂缓新增变量，考虑更宽范围精简、训练方式、不平衡处理。当前回合记录结果与提出具体方案，不默默启动新的大规模训练。可优先以public champion XGB41/5depth1200trees固定六块OOF复测全41项单删，覆盖此前负增益而被排除的变量；容忍小幅局部损失时须预先披露容差，不机械合并；随后少量训练正则/随机性与新条件下温和类别权重。旧cost30试验在61/60项+3向前窗口无稳定增量，不能直接否定现在41项+6OOF，但不应默认必有提升。所有加权版本都须各自OOF重选score阈值，不保持旧概率阈值或固定0.5。继续遵守上传查分门槛，暂无新执行入口。


## Current submitted feature EDA + all-single-drop authorized (2026-10-24 America/New_York)

用户要求对当前两个模型变量简要EDA，检查多重共线性等，再单删找冗余。models/current_feature_audit/run_audit_lofo.py固定刚提交模型：CB40 depth7/600，public141160/OOF483335；XGB41 depth5/1200，public145385/OOF494305（不是1000树速度版）。相同六块OOF、其余参数/seed/未加权loss，不加变量、不改训练/权重。准备阶段EDA和baseline QA已通过；数据仅1402996训练行，无official test读取。

EDA全量统计缺失/无穷/常数/精确重复/共享缺失模式，固定seed7406样本200000行Pearson/Spearman、数值列中位数填补VIF及跨月中位数/IQR漂移。分类列不编码成连续数计算VIF。两模型无精确重复和无穷值，最大缺失约1.00036%（seconds_same_category），has_customer_history最常见值占99.92167%。CB count_1h与distinct_merchants_1h Pearson .9979845、Spearman .9998524；count_24h/personal_nmerch_24h .98864。XGB global_state_share_1d/peer__rel_state_1d Pearson .9999999225、Spearman .9999997604，主要语义差为同秒排除与精度；VIF两者约645万。金额差额/原额/相对值也存在强关联。树模型不会按线性回归方式因共线性失效，EDA不直接删除输入，实际冗余靠score单删，近常数/冷启动缺失可能仍有信息。

单删81配置486折评估，发现2配置完全匹配旧有有序输入+全部参数可复用12折（CB删peer__lcnt_merchant_1d，XGB删peer__rel_state_1d），另复用12原基线折，实际新增474拟合。6进程每模型4线程，逐配置六折、父进程先预建目录/写探测；每折概率/schema/nativehash/纯fit等计时，成功折可恢复不重训。相关性/VIF不作隐性筛选。pooled官方score主排序、原基线保留；近似持平沿用pooled±5且每块±10/万笔；另标注总score损失不超过0.1%候选仅辅助，不自动采用负增益或机械合并删除。baseline_timing_reference.json给历史同参数计时，负载变化需说明。预计约4–6小时，EDA/EDA.md可先读，结果FINDINGS/results/selected_models/timings与qa/completion统一汇总。

不自动联合删除/添加/权重/调参/新特征/高分额外复核/official test预测/提交查分/push/封存。此前各轮源码/协议/metrics和原缓存不改，无大缓存复制；旧depth10仍保留暂停。正常训练不读中间score，只在完成/失败/用户请求时检查。


## User stopped all singles; joint correlation prune authorized (2026-10-24 America/New_York)

用户明确中断全部单删，先去每个高相关pair一端与has_customer_history等高重复变量看效果。session99043已Ctrl-C终止，PID47900在非隔离进程检查确认不存在且无遗留训练子进程；current_feature_audit成功42折保留，pause_record/progress/execution_context标记paused_by_user，锁保留为pipeline.lock.paused_by_user，不自动恢复。

新models/correlation_joint_prune/run_joint.py只做两套联合删除/12新拟合，参数、源列、六块OOF与独立tie-safe阈值规则不变。EDA阈值冻结|Pearson|>=.97或|Spearman|>=.98，高相关图每条边覆盖至少一端，qa/graph_coverage通过。近常数阈值最常见值>=99.9%，实际只有has_customer_history；没有扩大删除其他88%或74%多数值列。

CB40→34删除distinct_merchants_1h、personal_nmerch_24h、seconds_same_category、amount_excess_category、amount_to_shrunk_category_mean、has_customer_history。XGB41→34删除peer__rel_state_1d、personal_nmerch_24h、seconds_same_category、amount_excess_personal、amount_excess_category、amount_to_shrunk_category_mean、has_customer_history。保留raw amt、直接交易频次、amount_to_past_mean、近期绝对偏离等代表；州频率保留原strict-past版本。gap_seconds/seconds_same_category仅Spearman高、Pearson很低，此处是积极秩相关精简，不声称语义完全重复；其余金额派生/冷启动也可能有预测信息，实际结果判定。具体保留理由protocol记录。

原基线CB483335/XGB494305与12折来源沿用current_feature_audit，只比较联合效果，不隔离列贡献，不根据未完成单删score挑方案，不做新增单删、额外变体/组合/权重/HPO。6进程×4线程父进程预建目录写探测，成功折可恢复，记录native/schema/概率hash及纯fit耗时；完整qa/completion后FINDINGS/results统一汇报。无official test/生成提交/上传查分/push/封存，旧source/manifest/metrics不改。


## Correlation joint-prune complete

models/correlation_joint_prune/12折联合精简与QA完成，CB40→34、XGB41→34。结果FINDINGS.md/results.json和timings.csv；未自动恢复单删或扩展组合，无official test/提交/push。


## Correlation joint-prune result: reject tested34-input bundles

12/12拟合与QA通过。CB40→34：483335→474295，-9040（-1.87%），2/6块提高；TP10425→10339，FN168→254（+86），FP4223→3451（-772）。XGB41→34：494305→485910，-8395（-1.70%），0/6块提高；TP10472→10410，FN121→183（+62），FP3439→3258（-181）。减少误报收益不足抵消增加漏报：CB -150*86+5*772=-9040；XGB -150*62+5*181=-8395。说明这套联合精简代价过高，不证明每个被删列都必要，也不能把降分归因has_customer_history或任一特定列。

models/correlation_joint_prune/FINDINGS.md/results.json/timings.csv记录全部结果；selected_models保留原CB40/XGB41，不替换公开最佳，不生成新提交。纯fit平均CB249.87/XGB138.80秒，历史负载不同不夸大速度收益。所有全量单删保持用户暂停，42成功折保留，不自动恢复或新增拆分实验。相关性/VIF提供线索而非树模型删项充分条件，本地结果不代表网站score。无official test/上传查分/push。


## Pruned34 predictions explicitly requested (2026-10-24 America/New_York)

用户明确要求精简模型预测，即correlation_joint_prune/results.json的CB34 depth7/600（OOF474295）、XGB34 depth5/1200（OOF485910），不是selected_models.json保留的原40/41项。scripts/predict_pruned34.py在outputs/submission_pruned34_20261024/生成两CSV，全部1402996标签拟合、各自冻结OOF阈值，不训练内重选，不更改公开最佳或旧文件。session34740/log outputs/predict_pruned34_execution.log，勿重复运行。

复用先前审计预测器的模型/推理/格式QA；重新执行相同own历史builder一次、fresh全量独立点/合成测试、精确全训练前缀、peer同秒先前行/未来前缀、原生参数/fit-only词表/重复推理和Dummy格式QA。own全35特征未来前缀性质明确从先前成功QA复用：raw CSV、shared cache、builder/audit源文件hash必须逐字一致，不伪称本轮重新计算此前昂贵prefix；该复用和新的运行时adapter记录在protocol/qa中，原脚本不改。最终fit仍用精确冻结OOF列。输出名为submission_{catboost,xgboost}34_pruned_ready.csv，少量紧凑概率和参数/schema保留，无原生权重或大新特征缓存。

用户要求本地较低分版本的预测不等于提升为最佳；public未知，未上传/查分、push/封存。全量单删仍暂停，不新增训练搜索。


## Pruned34 prediction files complete

用户要求的outputs/submission_pruned34_20261024/两个34项CSV已完成全标签拟合/冻结OOF阈值/全部QA，详情results.json/README；不是替换原公开最佳。own未来前缀QA按相同raw/cache/source hash显式复用，其余特征/训练前缀/peer前缀/格式/参数QA新执行。无Kaggle/查分/push/原生封存；全量单删仍暂停。

精简预测细节：CB34阈值0.055035943348530264，标记13099；XGB34阈值0.022603649646043777，标记12023；均4587333字节。纯fit约124.79/69.71秒，本次单模型顺序4线程；概率、参数、schema与QA紧凑保留，无原生权重。标记率不用于选择或推断FPR，public未知。


## User-reported pruned34 public scores (2026-10-24 America/New_York)

截图：submission_xgboost34_pruned_ready.csv=145080；submission_catboost34_pruned_ready.csv=139000。相对最新未精简XGB41=145385为-305（-0.210%），相对CB40=141160为-2160（-1.530%）。XGB34不是超过最新41项，而是公开数值接近；若用户与更早133025相比确有跨阶段提升，但不能归因于本次精简。当前public champion仍XGB41=145385，距队友149210差3825；XGB34距队友4130。不能声称统计等效或隐藏榜改善。

本地OOF XGB494305→485910（-8395/-1.70%）与public -305幅度不同，不能将训练全量OOF与30%public绝对分差直接同比或拟合映射；方向均下降。CB本地-9040（-1.87%）/public-2160方向一致。保留34项为更精简近分候选，不覆盖41项公开最佳，也不以test标记率反推FP/FN。记录data/leaderboard_results.json及archive/leaderboard_evidence_20261024/user_pruned34_scores.png；未查Kaggle，无新增训练/提交/push。全部单删仍保持用户暂停。


## Fixed pruned34 training/policy search authorized;41 assumption explicitly corrected

用户先要求固定XGB输入调整训练设置/参数，随后明确“不要用最佳的，用精简的；也不要假定六块OOF最佳”。此前41项只被读取讨论，未创建/启动41搜索。新models/xgb34_training_search/run_search.py严格固定精简34项（public145080、原18月6块OOF485910），configs/xgb34_fixed_inputs.json记录输入约束。所有单删保持暂停，不做CatBoost/新变量。

先base参数depth5/1200/LR.03/lambda10/child1对比5流程：最近1月阈值+校准月留出、同阈值纳入校准月refit、blocked OOF阈值+全可用历史fit、strict forward OOF阈值+全历史fit、6折分层随机OOF阈值+全历史fit。不把OOF当最终模型融合；三种OOF只改变阈值来源，外层final预测共享，另两流程隔离实际训练范围影响。

共同后续外层是2024Q4/2025Q1/2025Q2，每次仅其之前标签可fit和校准，全部方法同outer ID，pooled官方score主排序。历史可用过去只有3/4/5个3月块，blocked实际内层3/4/5，不冒称每次六块；完整18月才六块。forward只在已有历史的block1起校准，最早block0无前推预测；随机分层6fold仅在可用past中做，不能混入该outer及之后行。原固定34特征/历史不动、fit-only词表，不读official test。月份过去已多次查看、特征曾按这些数据筛过，且本轮outer用于流程/参数选择，不能称无偏嵌套CV或新盲测。

首阶段35唯一模型，其中prefix5精确复用原pruned6块最后一折，其余34新fit；多策略相同fit/score ID集合自动去重。共同outer结果QA后按pooledscore锁定流程，然后8个预声明参数对照：depth4、depth6、lambda30、child5、subsample/colsample各.8、LR.05/800树、正类权重3和10。每个配置独立用更早概率重新选阈值，原cost score不再次加权，基准包含在选择中，辅助指标不做隐性否决。不预设6block或任何流程胜出，也不全量交叉所有流程×参数。

阶段2根据获胜流程每配置3（留出）/6（refit）/13（blocked）/5（forward）/21（stratified）唯一fit，8配置最多168新fit，整个campaign最多202，6进程×4线程。阶段2计划在parameter_lock.json冻结，不无限扩量；当前全部源/索引/34列cache哈希、fold/无outer label设计预检通过。小月份与随机fold映射新增约7MB，旧大缓存不复制。原生每参数/fit样本/score ID/schema/nativehash与timing验证、断点成功模型复用，不存原生weights。正常不看中间score；policy阶段全部QA后汇总再接参数阶段。最终以qa/completion.json为准，FINDINGS/policy_results/parameter_results/selected_model/timings。

无official test读取/新预测生成、Kaggle上传查分、push、额外HPO/weight grid/重采样/新特征或恢复已停单删。2026-10-24 America/New_York记录，source资料当前真实本地，不把旧public绑定新候选。


## XGB34 training search complete

models/xgb34_training_search/5种流程在共同后续时间块比较、选中流程下8参数对照完成，qa/completion通过。FINDINGS/policy_results/parameter_results/selected_model/timings记录，固定精简34项、没有预设六块OOF最佳。无official test/生成提交/上传查分/push或恢复单删。


## XGB34 training/policy result review (2026-10-25)

74新拟合全部完成，最终QA通过：34流程阶段+40参数阶段（strict forward获选后每配置5模型）。固定34项无变化。共同2024Q4/2025Q1/2025Q2上的pooled score：forward254795，stratified254685，blocked254590，lastmonth refit254555，lastmonth leaveout253175。前三仅差110/205，不能宣称前推普遍最优；外层月份/特征曾被反复查看，方法/参数也依此选择，仍非新盲测。各OOF方案的full-prefix最终模型共享，主要隔离阈值来源；留出月/refit才改变训练范围。

在选中forward流程下，LR.05/800树（depth5/lambda10/child1，权重1）最好255225，较同流程基准+430、三个块均增[160,105,165]；depth6为+365但[-180,520,25]。权重3/10分别-1505/-4280且三块均降，不启用。其他参数对照也未胜LR.05/800。相同prefix1..5规模纯fit均值从76.62秒到58.21秒（约-24%），含1历史复用基准折且负载不同，不能声称严格加速基准。所选候选源models/xgb34_training_search/selected_model.json，完整FINDINGS/policy_results/parameter_results/timings。共同外层255225不与原18月六块OOF485910直接比较。

没有生成新的official-test预测/上传/查分/push，当前公开最佳仍XGB41=145385；固定本实验34项已报public145080。新的训练候选网站表现未知，全单删保持暂停，不自动扩大搜索。后续预测如用户要求，应按forward OOF阈值来源和对应拟合范围构造，不能回退六块阈值。

## XGB34 forward prediction complete (2026-10-25)
User-requested outputs/submission_xgb34_forward_20261025/xgboost/submission_xgboost34_forward_ready.csv completed and all QA passed. Fixed34 depth5/800/LR.05/lambda10/child1 unweighted; threshold0.020028505474328995 from1220690 strict forward rows (blocks1..5); all1402996 labeled rows final fit,46.14 seconds, no native weights. CSV469843 rows/4587333 bytes,12585 flags (not FPR); sha2567adeb889418a42805cbe945a7b72c05a074954807925e2a312ce5af73f40da0b. Local outer255225 is selection evidence, calibration416800 reuses threshold labels, public unknown. No upload/read/push, old files unchanged. Session70379 complete; do not rerun.


## XGB34 fixed-parameter single-drop authorized (2026-10-25)
User explicitly requests single drops at depth5/800/LR.05/lambda10/child1. models/xgb34_forward_single_drop/ fixes pruned34 and current strict-forward calibration/common2024Q4/2025Q1/2025Q2 evaluation.34 independent drops,170 fits,6 processes x4threads. Baseline255225 reused and preflight exactly verified. Each candidate selects its prior-only threshold, official pooled score primary. No combined removals, extra stages/HPO/weights, official-test reads, predictions, upload/read scores, push or native weights. Other paused old ablations remain paused. Read complete results only after all fits/QA; successful fold checkpoints resumable, no duplicate controller.



XGB34 forward single-drop COMPLETE: 170 fits and QA passed. models/xgb34_forward_single_drop/FINDINGS.md and selected_model.json record local candidates; no automatic combined deletion, predictions or submission.

## XGB33 conditional drops authorized (2026-10-25)
User fixes removal personal_amt_rank then independently drops each of six prior positive variables: peer__lcnt_category_7d, hour_cos, global_state_share_1d, personal_amt_z, personal_night_share, past_count. New models/xgb33_conditional_drop/run_conditional.py reuses frozen prior worker and QA, baseline33 score255555 exactly reproduced from prior5 fits, six32-input candidates/30 new fits. Fixed depth5/800/LR.05/lambda10/child1, unweighted, original strict-forward thresholds/common future blocks.6 processes x4threads; successful folds resumable, read final scores only when all complete. No automatic merged deletions/further stages, HPO/features/official test/predictions/Kaggle/push/native weights. Old paused experiments stay paused. This is a local tested simplification, not proof of globally minimal inputs.



XGB33 conditional-drop COMPLETE:30 fits/6 candidates and QA passed. models/xgb33_conditional_drop/FINDINGS.md and selected_model.json contain local results; fixed removal personal_amt_rank, no automatic merged deletions or further iterations, predictions or submission.

## Autonomous overnight XGBoost feature campaign authorized (2026-10-25)
User authorizes8-9h autonomous novel feature design/single-add positive-only sequential selection, extra batch, and proactive monitoring. models/xgb_overnight_features/run_campaign.py controller session70205 active. Initial fixed32-input XGB, depth5/800/LR.05/lambda10/child1/unweighted/seed7406, common-future score255625 exactly reproduced.147 first candidates passed full independent/synthetic/same-second/5000-prefix QA,735 initial fits; second47 robust/conditional/transition candidates predeclared and synthetic-tested, built/audited automatically after first-batch convergence.6 processes x4threads, mmap columns, successful fits retained. Each COMPLETE round adds highest strictly positive pooled gain, then ONLY retests remaining positive candidates from that round. No simultaneous merge, no extra HPO/weights, no CatBoost/test/prediction/submission/readscore/push/native weights. New label-free histories exclude entire current second. Historical months repeatedly selected, no independent-generalization claim. Frozen plan deadline2026-10-25T14:43:22Z dispatch, hard15:15:22Z; don't reset budget. Incomplete round not promoted; batches may stop earlier on exhaustion. Read AGENTS plus plan/state/progress/execution_context, do not duplicate controller. Heartbeat automation xgboost ACTIVE every30min monitors and handles meaningful changes/failures, silent if unchanged. Delete heartbeat after final QA/report. Old paused experiments remain paused.


## 首轮完成（2026-10-25）

147个单加候选/735拟合全部完成并通过QA。55项在原32项基准上为正收益。最高nf_seq_last5_category_diversity（严格早于当前秒的最近5笔交易不同类别数/实际历史笔数）单加+3630至259255。各期增益[1225, 2490, -85]。已锁定33项，再独立复测其余54个正收益项（270拟合），不机械合并。仅本地重复选择的开发结果，无新公开分数。

## 条件迭代第2、3轮完成（2026-10-25）

54候选/270拟合中nf_last5_mean_regime最高+505至259760；随后27候选/135拟合中nf_seq_previous_amount_z最高+435至260195。两轮QA均通过。当前累计三项新增、35输入，相对起始+4570；下一轮仅复测剩余6个正收益项（30拟合），不读取中间分数。三项都属近期序列背景，本地开发增量不保证网站。

## 首批收敛、第二批启动（2026-10-25）

首批最后6项条件单加均无正增益，30拟合QA通过，保留35项/260195。第二批47项已完成全量1402996行独立抽样、同秒、5000行精确前缀和标签拒绝QA，开始47项独立单加/235拟合。不读取该轮中间分数、不改变设计。


## Overnight XGB feature campaign complete

models/xgb_overnight_features/FINAL.md; stop=BATCHES_EXHAUSTED; completed rounds=6; accepted=['nf_seq_last5_category_diversity', 'nf_last5_mean_regime', 'nf_seq_previous_amount_z', 'n2_person_merchant_weekend_shrunk_z']; final inputs=36; local common-future score=260310. QA passed, no official-test inference/upload/read/push/native weights. Do not restart completed controller.


## Overnight final acceptance

194 unique candidates,6 complete rounds/1410 fits; independent1410-fit post-run audit passed.32→36 inputs; local255625→260310(+4685,1.83%), block gains[1685,2780,220],FN36→11/FP485→298. See models/xgb_overnight_features/FINAL.md and completion_summary.json. Converged early after4.5h, no extra training/prediction/submission/public score. Heartbeat to be deleted after final report.

Heartbeat automation xgboost was successfully deleted after final QA. No further polling or duplicate training.

## XGB35 requested prediction complete (2026-10-25)

outputs/submission_xgb35_forward_20261025/xgboost/submission_xgboost35_forward_ready.csv,469843 rows/4587333 bytes,sha2566cce7e0ba8295e59a9a621e655356f0b10095678ed92d6e7873f5fe173ea6e54. Fixed35 selected3 sequence additions,depth5/800/LR.05/lambda10/child1 unweighted,all1402996 labels fit47.79sec. Own strict-prefix calibration1220690 rows threshold0.01634467113763094; local outer260195/calibration425765 are separate nonpublic metrics. Newthree full train-prefix bitwise QA plus46 independent points(16 same-second),lateprefix rows1161367/1403995/1871839,9row synthetic and label-rejection passed. Dummy/schema/nativeparams/repeated inference/source hashes passed. Flags12016(2.55745%) are not FPR. No upload/readscore/push/native weights,old CSV preserved. Session89998 complete; do not repeat.


## XGBoost35公开新纪录（2026-10-25，用户截图）

submission_xgboost35_forward_ready.csv公开score150005，较此前自身最高XGB41=145385提高4620（约3.18%），超过队友报告149210共795。当前自身公开最佳更新为XGBoost35，36项候选尚无公开结果，隐藏榜未知。证据archive/leaderboard_evidence_20261025/user_xgboost35_forward_score.png；没有调用Kaggle，实际提交时间/上传字节未独立核实。

对应outputs/submission_xgb35_forward_20261025/，35项=精简32项加3个近期序列背景（最近5笔类别多样性、最近5笔平均金额相对个人长期变化、当前金额相对前一交易时刻的标准化偏离）。depth5/800/LR.05/lambda10/child1，未加权，全部标签fit；自身前推阈值0.01634467113763094。本地共同未来score260195和前推阈值校准score425765均不等于网站分数。CSV本地SHA2566cce7e0ba8295e59a9a621e655356f0b10095678ed92d6e7873f5fe173ea6e54。

本次公开结果支持近期序列特征与当前精简/训练组合方向，不能把较旧41项的全部4620增益孤立归因3项新特征：输入删除、树数/学习率、阈值来源等跨阶段同时变化。尚无完全相同生产条件的32项公开分数，不能量化新3项的单独公开增量。不从score/标记率反推FP/FN，不自动扩训或提交；提交/查分仍须用户明确授权。

## Peer-behavior engineered additions authorized (2026-10-25 America/New_York)

User requests another meaningful feature-engineering/iteration round using previously weak raw/engineered third-tier variables combined with current inputs. models/xgb_peer_behavior/ DESIGN.md freezes40 peer-conditional behavior delta/z candidates on current public-champion35 inputs.4 peers(agebandgender/job/state/population)×5 existing behavior targets(amount logratio/last5 mean regime/last5 category diversity/cadence scale/log distance)×2 metrics,grouped by6h band,strict-past7day valid moments with20 global-band pseudo observations. Raw peer IDs/category not added as model inputs.40-feature QA passed32 real/7 same-second,20 synthetic,3 mature exact prefixes and label rejection;35 baseline260195 exactly reproduced from5 cachedprefix fits. Fixeddepth5/800/LR.05/lambda10/child1/unweighted/seed7406;pooled same future blocks primary;6process×4threads. First200fits,then only highest positive addition and remaining positive candidates retested per complete round; no automatic merging or extra batches. Session4842 active, automation xgboost every30min, do not duplicate. Plan4h SOFT dispatch budget (not hardkill guarantee), incomplete round never promoted. sources/folds/probabilities/schema/nativehash/time checkpointed; no model weights/test/prediction/Kaggle/push/HPO/weights/CatBoost. Current user-reportedpublic35=150005 unchanged; new local candidates have no public score. Delete follow-up after final QA/report. Old paused controllers stay paused.

## Continue peer-behavior until local convergence authorized (2026-10-25)

Latest user explicitly requests ongoing progress monitoring and iteration until no score improvement. Supersedes only the original4h soft dispatch cap in xgb_peer_behavior. Do not edit frozen plan/source or interrupt active session4842. Current40-candidate positive-only loop continues as designed; no extra batch/HPO. If original controller first finishes SOFT_TIME_BUDGET, confirm lock/process ended then run resume_until_convergence.py, which preserves prior budget-stop artifacts and all successful fits, verifies frozen hashes, and overrides dispatch clock only. continuation_authorization.json is explicit scope. If it converges normally, do NOT run recovery. Automation xgboost must continue until all rounds QA complete and local pool has no positive candidate, then final report/delete. Cannot claim global optimum or public improvement. No new officialtest/prediction/upload/readscore/push.


## Peer-behavior iteration complete

models/xgb_peer_behavior/FINAL.md;2 rounds/210 fits; additions=['pb_demographic_recent_cadence_scale_delta'];final inputs=36,local score=260395,gain=+200. QA passed. No new prediction/public score,upload/readscore,push or weights. Do not restart completed controller.


## Peer-behavior final acceptance

40 unique candidates/2 rounds/210 fits converged; all210 post-run native/probability/ID/schema/source hashes and winner thresholds QA passed. One new peer36=public35+pb_demographic_recent_cadence_scale_delta; local260195→260395(+200), blocks[110,45,45],TP/FN unchanged,FP321→281. Other2 initially positive candidates became negative on winner. Newpeer36 differs from earlierovernight36(260310). Scope is current positive-only path, not global optimum. Public35=150005 remains champion; no newprediction/submission/readscore/push. Summary models/xgb_peer_behavior/FINAL.md and completion_summary.json. Follow-up to be deleted.

Peer-behavior automation xgboost successfully deleted after final audit/report; do not resume polling or launch convergence recovery.

## Latest peer36 prediction complete (2026-10-25 America/New_York)

outputs/submission_xgb36_peer_forward_20261025/xgboost/submission_xgboost36_peer_forward_ready.csv,469843 rows/4587333 bytes;sha256817f9319a7ba13fd3602be6f876ed90ae312f5c0c19f175a507f9d300dc9964f. Public35+pb_demographic_recent_cadence_scale_delta,not earlier merchantweekend36. Fixeddepth5/800/LR.05/lambda10/child1/unweighted,all1402996 labels finalfit52.55sec. Own5-prefix threshold0.020189189352095127(cal1220690rows);localouter260395/calibration425780 differ from unknown publicscore. New3sequence and1peer full trainprefix bitwise QA;peer42 independent/14same-second points,3mature prefix rows1161367/1403995/1871839,10synthetic/order invariance/label rejection passed. Parameter/schema/source hashes/Dummy order/binary format/repeated inference all passed. Flags11878(2.52808%) notFPR. No upload/readscore/push/native weights;35champion CSV preserved. Session41282 complete,do not duplicate.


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

Screened sequence automation-2 deleted after final QA/report. Do not poll or restart completed pipeline.

## Trend36 requested prediction complete (2026-10-25 America/New_York)

outputs/submission_xgb36_trend_forward_20261025/xgboost/submission_xgboost36_trend_forward_ready.csv,469843 rows/4587333 bytes,sha25640ce237cd4a883939ec797efb869951460be42459680a48ad1c0689c7df6b60b. Public35+sq_amount_order_corr10 only,not peer36/merchantweekend36. Fixeddepth5/800/LR.05/lambda10/child1/unweighted,one all1402996-label finalfit52.44sec. Own5prefix threshold0.022466687485575676(cal1220690rows),localouter260420/calibration426690 distinct from unknown publicscore. Selected3sequence+trend full training-prefix bitwise and three latecuts passed;trend42 independent/12same-second points,18synthetic andconstantamount/labelrejection QA passed,correlationgate membership verified(maxassociation.465456). Schema/parameters/sourcehashes/Dummyorder/binaryformat/repeatedinference allpassed. Flags11873(2.52701%) notFPR. No upload/readscore/push/nativeweights,previous35/36 CSVs preserved. Session86242 complete,do not duplicate.

## Trend36 public result and small-gain hypothesis (2026-10-25 America/New_York)

User reports trend36 submission149110,895 below public35=150005;localgain+225 did not transfer. No Kaggle query,actual upload time/bytes unknown. Peer36 previously148825;two examples do not establish localgain<1000 impliespublicloss. Local/public sample sizes andcalibration differ,threshold is not scale-free. User now authorizes removing nf_last5_mean_regime and nf_seq_previous_amount_z from publicbest35 to test hypothesis; separately andjointly compared,parameter/evaluation unchanged. All3 exact ordered feature+parameter/prefix runs exist in overnight round001/round002 andcan be revalidated,0newdevelopmentfits;generate3own-threshold full-label prediction candidates forpublictest,not automaticupload/readscore. Public35 remainschampion,no newHPO/weights/push/nativeweights.

## Full public35 LOFO authorization supersedes2-feature focus (2026-10-25 America/New_York)

Latest user requests all35 independent deletions ranked by increasing score loss for noise clues. models/xgb35_full_lofo/run_lofo.py session37541 active. Baseline35=public150005/local260195 fixeddepth5/800/LR.05/lambda10/child1/unweighted/seed7406 and strict-prefix thresholds/common future3blocks.35x5=175 candidate fits,10 exact ordered-feature+params+split cachedsource fits reused,165new;5baseline reused/reproduced.6process×4threads,successfoldcheckpoint/locks,no duplicate. Ranking loss=260195-drop_score ascending,negative improves;FP/FN/blockloss andauxmetrics recorded,not hidden vetoes/no auto deletion. Source schema/prob/native/IDhashes verified,aftercomplete run audit_completion.py(readonly175fit+35metric/threshold verification). Old3prediction session41229 CtrlC exitedcode1 before any finalfit;execution_context/pause_record records scopepause,localcachedresults retained,no autorestart. No newprediction/Kaggleupload/readscore/push/HPO/weightsealing. Old priorcampaigns remaincomplete/paused. Need30minactivefollowup quiet unchanged,finalreport/delete.


Public35 full LOFO complete:models/xgb35_full_lofo/FINDINGS.md/results.json/ranking.csv;35 independent removals ranked ascending score loss,165 new+10 reused fits andQA passed. No auto deletion, predictions or public promotion.


## Public35 full LOFO final acceptance

models/xgb35_full_lofo/FINDINGS.md and ranking.csv sort all35 single deletions by ascending loss.165new+10reused candidate fits;postrun rechecked175fits/35thresholds+metrics/hashes,allpassed. Only drop amount_to_past_mean gains5;next losses75/90/105/120/135. Previousamount_z loss435(rank22),last5regime loss505(rank24);strongest peer_category_share6090/categorydiversity5 3905. Conditional noise/redundancy clues only,no automatic deletion/newpubliccandidate/prediction/submission. Public35=150005 unchanged;old3predictions remainpaused. Follow-up to delete.

Public35 LOFO automation35 deleted after final QA/report;do not repeat polling or training.

## Nine conditional drops after amount ratio removed authorized (2026-10-25 America/New_York)

User annotation specifiesONLY9 variables:hour_sin,gap_recent_activity_scale,global_state_share_1d,weekday,merchant_speed_kmh,personal_amt_z,logamt_vs_global_category_7d,count_1h,home_merchant_km. Fixed amount_to_past_mean removed;baseline34 local260200 exactly reproduced from5 earlier full35LOFO prefix fits;each independently deleted to33inputs. models/xgb34_nine_conditional_drop/run_drop.py session82403 active,45newfits,6process×4threads;fixeddepth5/800/LR.05/lambda10/child1/seed7406/unweighted,strictpastcalibration/common3futureblocks unchanged. Rankascending loss=260200-drop_score,negative improves. No othercolumns/auto merges/extraiterations/prediction/Kaggle/push/HPO/weights. Successfits resumable;read scores afterall45/QA. Aftercompletion audit_completion.py readonlyrevalidates45fits/9thresholds+metrics. Currentpublic35=150005 unchanged;old3predictions remainpaused. Need15minquietfollowup,meaningfulcompletion/failure only,finalreport/delete.


Nine conditional drops complete:models/xgb34_nine_conditional_drop/FINDINGS.md/results/ranking.csv;45fits/QApassed,amount_to_past_mean fixedremoved,no auto extra deletion or prediction.


## Nine conditional drop final acceptance

models/xgb34_nine_conditional_drop/FINDINGS.md:45fits/9thresholds+metrics/postrun source/probability/ID/schema/nativehash verified. amount_to_past_mean fixedremoved baseline34=260200. Independent dropweekday+215 to260415(3/3wins),dropspeed+70 to260270(3/3wins),othersnegative. Bestlocal33 removesamount_ratio+weekday,vsoriginal35+220;no joint weekday+speed test. Only local conditional clues,public35=150005 unchanged. No autoextra deletion/iteration/prediction/submission/push. Follow-up to delete.

Nine conditional drop automation-2 deleted after final audit/report;do not resume completed controller or polling.

## Six user-selected conditional drops authorized

Latest user annotation selectsONLYhome_merchant_km,count_1h,personal_amt_z,global_state_share_1d,gap_recent_activity_scale,hour_sin at best33baseline260415,which fixes removal amount_to_past_mean+weekday. models/xgb33_six_conditional_drop/run_drop.py session44320 active.33-input baseline5prefix fits reused andexactly reproduced;6 independent furtherdrops to32inputs/30newfits,6process×4threads,depth5/800/LR.05/lambda10/child1/seed7406/unweighted andstrictprefix/commonfuture3blocks unchanged. No testing speed orothercols,no cumulative/automaticjoint/extraiterations/prediction/Kaggle/push/HPO/weights. Rankloss=260415-drop_score ascending,FP/FN/periodloss auxiliary notveto. Inputorderedprotocol.features33 authoritative;inheritedevaluationdescription mentions original35 source only,notactualinputcount. Cachecolumns shared/successfolds resumable/lock no duplicates. Postcomplete audit_completion.py recomputes6thresholds/metrics and30fit/sourcehashes. Currentpublic35=150005 unchanged,old3predictions remainpaused. Need15minquietfollowup,finalQA/report/delete.


Six conditional drops complete:models/xgb33_six_conditional_drop/FINDINGS.md/results/ranking.csv;30fits/QApassed,amount_to_past_mean fixedremoved,no auto extra deletion or prediction.


## Six conditional drop final acceptance

models/xgb33_six_conditional_drop/FINDINGS.md:6drops/30fit pluspostrun QA passed. Fixedamount_to_past_mean+weekday removed,baseline33=260415. Droppingcount_1h yields32 score260415,all3outer probabilities bitwise equal(maxdiff0/decisionflips0),recordedseparatelyscore_tie_candidate.json;strict-positive bestfile retains33. Otherlosses95/140/195/500/710,no positive deletion. Onlylocal candidate,not generalpredictionequivalence/public improvement;public35=150005 unchanged. No extraexperiment/prediction/submission/push. Follow-up to delete.

Six conditional drop automation-2 deleted after finalQA/report;do not resume controller/polling.

## Full32 LOFO supersedes unstarted3-variable trial (2026-10-26 America/New_York)

Latest user requests ALL32 single deletions and score-change ranking. models/xgb32_full_lofo/run_lofo.py session62740 active. Baseline32 removesamount_to_past_mean/weekday/count_1h,local260415 exactly reproduced from5cachedprefix fits.32independent drops to31inputs/160newfits,6process×4threads;fixeddepth5/800/LR.05/lambda10/child1/seed7406/unweighted,strictpastcalibration/common3futureblocks unchanged. Sortloss=260415-drop_score ascending;negative improves,FP/FN/periodloss auxiliary. No cumulativejoint/extraiterations/HPO/weights/officialtest/prediction/Kaggle/push/nativeweights. Three-variable trial neverstarted(no process),old3predictions staypaused. Userrequested waitforcompletionthisturn beforefinalsummary;no newheartbeat. Preserve/checkpoint successfulfits,noduplicates. Aftercomplete audit_completion.py revalidates160fits/32thresholds+metrics,then report fullranking. Currentpublic35=150005 unchanged.


Full32 LOFO complete:models/xgb32_full_lofo/FINDINGS.md/results/ranking.csv;160fits/QApassed,amount_to_past_mean/weekday/count_1h fixedremoved,no auto extra deletion or prediction.


Full32 LOFO final acceptance:160/160fits and independent post-run audit passed;32 thresholds/metrics,source/ID/probability/schema/parameter hashes and ranking cost decomposition rechecked. Baseline260415 retained:all32 single removals reduce score. Smallest losses category_mean_to_recent_mean5,personal_amt_z95,hour_activity_acceleration125,gap_recent_activity_scale140,hour_cos150. Largest peer__rel_category_1d6145,nf_seq_last5_category_diversity3595,amt1185. Complete ranking models/xgb32_full_lofo/FINDINGS.md and ranking.csv. Local repeatedly selected development evidence only;no automatic further deletion/prediction/submission.


## Nine conditional drops after category ratio removal

User selected9 variables personal_amt_z/hour_activity_acceleration/gap_recent_activity_scale/hour_cos/past_mean_amt/personal_sum_24h/hour_sin/gap_seconds/merchant. models/xgb31_nine_conditional_drop/run_drop.py session24026 running45fits;31baseline260410 exactly reused after fixing removal of category_mean_to_recent_mean plus amount_to_past_mean/weekday/count_1h. Independent drops to30,6process×4threads,same parameters/strictprefix/outer3blocks. No cumulative deletions/predictions/submission/push/HPO. Read scores only after all complete,then audit_completion.py.


Nine conditional drops complete:models/xgb31_nine_conditional_drop/FINDINGS.md/results/ranking.csv;45fits/QApassed,amount_to_past_mean/weekday/count_1h/category_mean_to_recent_mean fixedremoved,no auto extra deletion or prediction.


Nine conditional drop final acceptance:45/45fits and independent post-run audit passed in models/xgb31_nine_conditional_drop. Fixed31baseline260410 excludes amount_to_past_mean/weekday/count_1h/category_mean_to_recent_mean. Only past_mean_amt deletion improves +5 to260415 (FP-1/FN unchanged;period gains[-25,0,30]),30inputs;remaining losses gap_recent_activity_scale55,merchant280,personal_sum_24h280,personal_amt_z330,gap_seconds430,hour_cos520,hour_activity_acceleration670,hour_sin695. Best30ties original32 score,not proven superior. No automatic combined deletion/furtheriteration/prediction/publicsubmission;publicchampion35=150005 unchanged. Source/parameters/probability/ID/schema/threshold metrics rechecked.


## 29-input full LOFO authorized

User requests removal gap_recent_activity_scale from selected30 (already removes amount_to_past_mean/weekday/count_1h/category_mean_to_recent_mean/past_mean_amt),then ALL remaining29 single drops. models/xgb29_full_lofo/run_pipeline.py session15972 runs models/xgb30_gap_drop 5baseline fits+audit,then xgb29_full_lofo145fits+audit.30baseline260415 exactreuse passed;29baseline score not assumed until evaluated.6process×4threads,fixeddepth5/800/LR.05/lambda10/child1/unweighted/seed7406,old strictprefix/commonfuture evaluation.150newfits total,rankloss baseline minus drop ascending,no cumulative merges/automatic extraiteration/predictions/officialtest/Kaggle/push/HPO. Check pipeline_failure plus stage logs if needed;no duplicate launch.


xgb30_gap_drop complete:5fits and QA passed; models/xgb30_gap_drop/FINDINGS.md. No automatic predictions/submission.


xgb29_full_lofo complete:145fits and QA passed; models/xgb29_full_lofo/FINDINGS.md. No automatic predictions/submission.


## 29-input full LOFO final acceptance

models/xgb30_gap_drop and models/xgb29_full_lofo completed150fits(5+145),both independent post-run audits passed. From selected30=260415,removing gap_recent_activity_scale costs215 to29baseline260200(FP+13/FN+1).29 independent further drops:gap_seconds+80 to260280,home_merchant_km+50,past_count+45,personal_std_prior+25,personal_sum_24h+20;hour_activity_acceleration-5 nearflat. Best28 remains135 below30. home distance deletion gains[35,10,5] all3periods;gap_seconds gains[45,100,-65],FP+44/FN-2. No automatic joint deletion or extraiteration;public35=150005 unchanged. Full loss-sorted ranking and QA models/xgb29_full_lofo/FINDINGS.md/results.json/qa/post_run_audit.json. Fixed parameters,strictprefix,allIDs/hashes/schema/nativeparams/thresholds/score decomposition verified. No officialtest/prediction/Kaggle/push/HPO/nativeweights. Controller session15972 exited0;do not restart.


## Corrected full30 LOFO authorized and running

User confirms return to selected30baseline260415 after past_mean_amt removal,KEEP gap_recent_activity_scale and independently drop ALL30 features before selecting next deletion. models/xgb30_full_lofo/run_pipeline.py session36427;145newfits for29unmeasured branches plus reuse5 audited gap-drop fits(score260200,-215).30baseline5fits exactreuse verified.6process×4threads,fixeddepth5/800/LR.05/lambda10/child1/seed7406/unweighted,strictprefix/commonfuture3blocks unchanged. Ordered features/protocol frozen;fixedremoved amount_to_past_mean/weekday/count_1h/category_mean_to_recent_mean/past_mean_amt. Reused gap branch read directly from original source,no copy/retrain. Do not merge prior xgb29_full_lofo conditional results into current30ranking. After completion pipeline automatically audits all150candidatefits,30metrics/thresholds/hashes and reused branch identity;read full ranking only then. No automaticjoint/extra iteration/prediction/officialtest/Kaggle/push/HPO/weights. No duplicates;previous runs complete.


xgb30_full_lofo complete:145new+5reusedfits and QA passed; models/xgb30_full_lofo/FINDINGS.md. No automatic predictions/submission.


## Full30 LOFO final acceptance

models/xgb30_full_lofo complete145new+5reused candidatefits,30 independent drops,post-run audit passed all150fits and thresholds/metrics/hashes/IDs/schema/nativeparams.30baseline260415 retained: no positive deletion. Lowest losses personal_amt_z30,past_count105,amount_to_mean_7d190,personal_ncat_24h210,gap_recent_activity_scale215,merchant225. Highest peer__rel_category_1d4615,categorydiversity3700,amt1210,previousamountz1210. Full ranking FINDINGS.md/results.json/ranking.csv;strict30baseline distinct from29conditional experiments. No further automatic deletion/iteration/prediction/submission;public35=150005 unchanged. Session36427 completed;no restart.


## XGB29 autonomous behavior campaign authorized

User authorizes8-9h XGBoost-only new-feature iteration. models/xgb29_behavior_campaign/run_pipeline.py session39586 active;heartbeat xgb29-8 every30min. Baseline29 after personal_amt_z removal(local260385) exactly verified fromfull30 fiveprefix fits;gap_recent_activity_scale retained. Fixeddepth5/800/LR.05/lambda10/child1/seed7406/unweighted,6process×4threads,original strictprefix/commonfuture3blocks/calibration. Six batches208 declarations: innovations32,persistence/interactions36,conditional behavior40,state/tails32,comovement36,multiscale32. Eachbatch QA independenttoy/real/same-second/matureprefix/labelwhitelist;fulltrainingabsPearson/Spearman orcategoricaleta>=.95 excludes before training,updated after accepted input. Eachcomplete roundhighestgain>=200 accepted then ALL remaining eligible retested;below200 advances batch. Never promote incomplete round or mechanically union gains. Budgetoriginal06:31:28Z,dispatch14:46:28Z,hardtraining15:26:28Z2026-10-26;do not reset. Initial reference emptytransitionmask dtypebug fixed beforeanyfits,oldsources/manifest/lock/logs retained qa/empty_history_reference_recovery;session49141 exit1,owner29428absent;all6batch toy/orderQApassed thenresumed39586. No model rerunsuccess. Source/catalog/protocolfrozen;use independent minimum recoveryiferror. Only completed rounds read scores;normal unchanged stayquiet. Afterall/budget stop pipeline audits allfits/thresholds/selection;update finalMD then deletefollowup. No officialtest/prediction/Kaggle/push/HPO/weights/CatBoost/nativeweights;public35=150005 unchanged.


XGB29 behavior stage1 complete:32declared/5highcorrelationexcluded/27tested135fits;round000QApassed. Highestpeer-category-frequency z10+35(period5/60/-30),allother26negative;no>=200 acceptance,baseline29=260385 retained. Controller39586 automatically preparing batch2,past featurecausalQApassed/currentcorrelationscreen. Do not alter running design or restart. STAGE_FINDINGS.md records complete phase;public35=150005 unchanged.


Behavior campaign stage2QA passed36candidates/180fits;bestpersonal-night stressinteraction+140 periods[-20,155,5],below200,no acceptance.29baseline260385 unchanged. Batch3 causal/fullscreenQA passed26of40(14excludedhighcorr),training130fits now;no intermediate score read or frozen design change. Controller39586 healthy.


Behavior stage3 complete26first-add/130fits +20remaining-retests/100fits,allroundQApassed. First>=200 winner bc3_category_past_share_transition_context_z +370 periods[140,180,50],29→30/local260755,FP253→239,FN12→10,maxcurrentassociation.86547. Five remaining near-correlated new-input variants excluded before retest;all20retests negative,max-225. Alreadyselected variant close toother contextualz variants,record sensitivity limitation;do not call website improvement. Controller39586 automatically batch4QA/screen,545successfulfits total. No parameters/design changes,prediction/test/submission.

Behavior stage4 complete32candidates/160fits/QApassed,allnegative best-75;30score260755 retained. Controller39586 preparing fifth batch;705successfulfits,noerror/no newtest.

Behavior stage5 complete36candidates/180fits/QApassed,allnegative best-280;30score260755 retained. Controller39586 sixth batch healthy,do not read unfinished scores.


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


## Fixed current30 small retuning authorized

User requests smalloptimization combining prior hyperparameter/structure evidence. models/xgb30_small_retune/run_pipeline.py:fixedfinal30 fromxgb29_behavior_campaign/selected_model.json,baseline260755 fiveprefix exactQApassed.13configs:depth4/5/6×lambda5/10/20(includingreusedbaseline),n600LR.06,n1000LR.04,child3,sample90(row/col).12new60fits+5reusedbaseline,6process×4threads,seed7406/unweighted/originalstrictprefix/commonfuture3blocks/prior-onlythresholds. No featurechange/reopeningoldablation/validationmethodorweightsearch/officialtest/prediction/Kaggle/push/sealing. Allcomplete before readscores;pipeline independently audits65fits/13configthresholdmetrics/hashes andtimings after. Reusedtimings notisolatedspeedcomparison. Public35=150005unchanged;new30localdevelopmentonly. No duplicate launch.


## Current30 bounded retuning COMPLETE

models/xgb30_small_retune/FINDINGS.md/results.json/selected_model.json:13configs,60new+5reusedfits,independent final audit passed65fits/13thresholdmetric recomputations/fixedordered30/nativeparameters/IDs/schema/probability/source hashes. All12new configs below260755 baseline(depth5/800/LR.05/lambda10/child1/unweighted/seed7406/originalforward calibration). Bestnew depth6lambda20=260565(-190;period[-165,-10,-15]);depth4lambda10-550;n1000LR.04-555;child3-1125;n600LR.06-1595. Baseline retained,no broader automatic search. Purefit timing recorded,baseline reusedfromolderload/notisolatedspeedbenchmark. Report-only CSV constructor duplicateid error occurredAFTERall60fits;independent finalize_results.py repairedruntime report field candidate_id,keptfrozen run_search.py/oldfailurelogs,all60result hashes unchanged andfinal auditpassed,no fitsrerun. pipeline56058exit1(reporterror),finalizer20470exit0,lockreleased,noactivetraining. Usefinalize_results.py ifreportrebuildneeded,notpipeline restart. Local repetitive-development evidence only;notglobaloptimal/public. No newfeatures/test/prediction/Kaggle/push/weights/native sealing.


## Requested current30 prediction authorized

User requests current30 retained baseline prediction after bounded retuning. scripts/predict_xgb30_context_forward.py session58418 running,outputoutputs/submission_xgb30_context_forward_20261026. Fixed30selected frommodels/xgb30_small_retune/selected_model.json(local260755),depth5/800/LR.05/lambda10/child1/unweighted/seed7406.5prior-prefix calibration probabilities fromsourcebehaviorcache verified/reused,all1402996labels onefinalfit,notin-fitthreshold. Original26inputs reconstructed,audited3sequenceattached,andselectedbc3 conditionalcategorycontext builtalone;newcolumn exactfloat32signal/trainprefix plusindependentpoints/same-second/maturefutureprefixQA beforefit. Oldowncontextprefixaudit reused onlyafterexactfrozenhashmatch,notfalsefreshcheck. No duplicate/predictiontest-featureselection/Kaggle/push/nativeweights. ProvideCSVonlyafterformat/source/schema/native/repeatedpredictQA.


## Current30 submission ready (2026-10-26)

outputs/submission_xgb30_context_forward_20261026/xgboost/submission_xgboost30_context_forward_ready.csv:469843rows/4587333bytes/DummyIDorder/ID,is_fraudbinaryinteger QApassed. Fixed30/d5/800/LR.05/lambda10/child1,unweighted;all1402996labels onefinalfit45.67s,strictfiveprefixcalibration threshold.020733166486024857(calibration425190 distinctlocalouter260755).12629flags(2.688%,NOTFPR),publicunknown. Exacttrainingprefix selected3+conditionalcontext,42independentcontextspots12same-second/3maturefuturecuts/80toy/order/labelrejectQApassed. Extra float32inputcast stopped firstattempt BEFOREfit;original category_past_share float64 restored via independent recoveryentry,source/log kept,tolerancesnotrelaxed,0successfulfitsrerun. Originalowncontextprefix audit explicitlyreusedafter exactsourcehashchecks. Recovery22668exit0;finalCSVhasha1b561e11cdcf0567e7b5699c9b4c154fd6ebb722b7a24de4f4c52f4ff359858. No nativeweights/Kaggleupload/read/push. Existingpublic35=150005 unchanged. Both scripts andQA trace retained;do not restart completedprediction.


## Current public30 champion full LOFO authorized and running

User reports uploaded latest30 public150945(+940vs35),leader156465/gap5520,goal outperform;no independentKagglecall/uploadtime/bytesverified. data/leaderboard_results.json anddocsLEADERBOARD updated,currentpublicchampion30. Latestuserauthorizes ALL30 independent drops withfixedcurrentdepth5/800/LR.05/lambda10/child1/unweighted/seed7406/originalstrictprefixcalibration/commonfuture3periods. models/xgb30_context_full_lofo/run_pipeline.py session38190 active,6process×4threads.30baseline260755 exact5prefix reuse;drop bc3_context reuses exactold29score260385 fiveprefix frommodels/xgb30_full_lofo/full30_19 source;29otherdrops145newfits.150candidatefits total plus5baseline reused;rankloss=260755-drop score ascending. Sourceordered30 includesmerchant_speed_kmh/excludesweekday. Earliermodels/xgb30_speed_increment onlypreflight0fits,now superseded(no duplicate). Donot confuse newexperiment withold30baseline260415 or29conditionalbaseline260200. Completeall before readscores;pipeline audits150fits/30thresholdmetrics/reusedbranch/orderedfeatures/params/IDs/hashes/schema. No automaticjointdeletion/extraHPO/features/predictions/Kaggle/push/weights. Preservecheckpoints/frozen source,recover minimallyiferror. Publicscore wholepipeline notcausalindividualdeletion;hidden70unknown.


xgb30_context_full_lofo complete:145new+5reusedfits and QA passed; models/xgb30_context_full_lofo/FINDINGS.md. No automatic predictions/submission.


## Public-champion30 full LOFO COMPLETE

models/xgb30_context_full_lofo/FINDINGS.md/results/ranking.csv andqa/post_run_audit.json:30independent drops,145new+5exactreusedcandidatefits,all150candidatefolds/30thresholdmetrics/fixedfeatures/parameters/native/ID/probability/schema/hash finalQApassed. Baseline260755 retained;all30dropsnegative gains. Smallestloss personal_std_prior340(score260415),bc3context370,hour_activity_acceleration385;speedloss930(score259825),3periodloss[660,215,55],deleteFP+156/FN+1(addback reverses). Largestpeerrelcat5225/diversity3155. No automaticextra deletion/joint/HPO/prediction/Kaggle/push. Public30=150945,userreportedleader156465/gap5520,sourceusernotindependentquery;actualuploadtime/bytesunknown. Prior speedpreflight superseded withouttraining,coveredbycurrentfullbranch andcoverage.json. Session38190exit0/lockreleased,do not restart. Currentbestproduction30unchanged;this islocaladaptive selection evidence.


## Population/network autonomous single-add campaign authorized

User requests continue autonomous feature design anditeration,allnewfeatures mustpasssingle-add. models/xgb_population_network/run_pipeline.py session6665 active;newheartbeat automation-2 every30min(authoritative current run;oldxgb29-8 deleted).30baseline260755 frombehaviorselected exact5prefixQApassed,public userreported150945/leader156465gap5520. New66candidates in2batches48populationcomposition(4context×1d7dunique/HHI/newrelationshiptransactionfraction/currentcustomerweight/transactionspercustomer plus1h1dchanges) and18bipartite-neighborhood7d30dfeatures(Jaccard/cosine/coverage/degrees/customerpreferred5othermerchants). Querymerchant customer sets excludequerycustomer. No rawID predictors/target encoding. FIELDSlabelwhitelist,stateviafraudTrainIDaligned,noofficialtest. Synthetic+same-secondreorderbothpassed;realpoints/matureprefix/labelreject/fulltrainingcorrelationQAautomaticbeforefits. Same>=200highestoneonly/allremainingeligible refit/dynamic.95PearsonSpearmaneta/fixeddepth5/800/LR.05/lambda10/child1/seed7406/unweighted/6x4/strictprefix/commonfuture3periods. New boundedbudgetstart2026-10-26T15:24:06.789825Z,stopdispatch21:24:06.789825Z,hard22:04:06.789825Z;two batches exhaustedearly =>finalaudit/report/deletefollowup,no blindextraextension. Baselineerrorread-onlydiagnostic10FN4categories and239FP inerror_context.json,usedhypothesisguidanceonly/noerror-ratefeatures;adaptivevalidationbiasacknowledged. Latestauthorization supersedespriorcampaignclosed/noexecution onlywithinthisnewscope. No previouscontrollerrestart/duplicates/extraHPO/weights/test/predict/Kaggle/push/sealing. Normalquiet,noincomplete scores;checkpoint and minimal recovery iffailure,complete-roundQA then finalindependentaudit.

Population/network batch1 complete48/240fits/fullroundQApassed,allnegative best-190;30local260755 retained. Controller6665 building graphbatch2,normal/no error. No frozen design change/test/predict/upload.


## XGB population/network campaign complete

models/xgb_population_network/FINAL.md;stop=ALL_DECLARED_BATCHES_EXHAUSTED;2 complete rounds/330 successfulfits. Initial30=260755 from first campaign winner;accepted=[];final30 inputs/local260755. Independent final audit passed,all gains>=200/causal/fit-only vocabulary/correlation gates verified. Historical repeated selection only,public30=150945 userreported unchanged. No test/prediction/Kaggle/push/HPO/weights/native sealing. Do not restart completed controller.


## Population/network campaign final acceptance COMPLETE

models/xgb_population_network/FINAL.md/completion_summary.json/qa/post_run_audit.json:66declared/all66passed correlation+causalQA,330fits/2complete rounds,all66singleadds negative. Composition48bestmerchant1dHHI-190,network18best30d supportedneighborfraction-495(3period[-370,-130,5]). No additions;current30local260755/public150945 userreported remains. All330fit probabilities/IDs/schema/native params/hashes and66candidate threshold/metric recomputations QApassed. Sourcefeatures/config/pooled baseline unchanged. Session6665confirmedexit0,lockreleased,normalcompletion~1h51 afternewbudgetstart;two finitebatchesexhausted,no needfill6hlimit. No errors/retraining/test/predictions/Kaggle/push/HPO/weights/native sealing. Follow-up automation-2 todeleteafterfinalreport;do not restartcompleted controller.


## Current30 error distribution analysis COMPLETE (read-only)

models/xgb30_error_analysis/FINDINGS.md and INTERPRETATION.md:720005outerrows exactscore260755/TP5259/TN714497/FP239/FN10. All30inputs profiled,249errors matched to sameclass/fold then category/band/amount controls(exclude samecustomer;236level1/5level2/8level3),raw/matched rank effects/missingness/context denominators/output margins.9of10FN amount18.86-23.17,9outputs<.1threshold,noFN within.5-1threshold;allFN personalhistory378-2482/0unknownmerchant. FP recentmeanregime/categorydiversity elevated aftermatching;86FP at1-2threshold/22p>=.5/5p>=.9. Criticalsupportaudit:6categories onlyfraud inouter3blocks(3803/5269=72.18%),10FN allmixed8categories. RawCSV all1402996 ID/label/category/time matchescache;normalclassstructure trulychanges fromJan-Jul2024(allnormalin6cats) toOct2024-Jun2025(nonein6),Aug-Septransition. No labelmisalignment;notproofsourcefraudmechanism/publicgap. Read-onlymapsidentify small-amount andlegitspendingshift hypotheses;no newtrain/thresholdsearch/featurechanges/test/predictions/Kaggle/push. FPRunknownmerchant.0634%vsseen.0321%,19FPonly;notdominantcause. InitialreportformatNone-denominator errorrepaired toNA,oldsource/log archived,no model execution. Histories/reuseddev selection andFNn10 limitations explicit.


## Error-informed24 independent single-add authorized and running

models/xgb_error_driven_single_add/run_pipeline.py session72194. One finite batch24:16 small/near-amount history and8 sustained spending-shift/context retention features based on completed temporal error distribution analysis. Fixed current30/local260755/public150945 userreported/depth5/800/LR.05/lambda10/child1/seed7406/unweighted/strictprefix,6processesx4threads. Each candidate independently added to same30baseline,not cumulative;no automatic follow-up/union/production replacement. Synthetic24 QA passed;real/matureprefix/whole-second exclusion/label whitelist/fulltrain absPearson or Spearman or categorical eta>=.95 exclusion run before training. Max120newfits;5prefixbaseline exactly reused. All results including gains<200 reported;>=200 recommendation flag only. Pipeline independent final audit mandatory. No officialtest/prediction/Kaggle/HPO/push/weights. Preserve frozen sources and successful checkpoints;do not duplicate active controller.


## Error-driven independent single-add complete

models/xgb_error_driven_single_add/FINAL.md;stop=SINGLE_ADD_COMPLETE_NO_AUTOMATIC_ITERATION;1 complete rounds/120 successfulfits. Initial30=260755 from first campaign winner;accepted=[];final30 inputs/local260755. Independent final audit passed,all gains>=200/causal/fit-only vocabulary/correlation gates verified. Historical repeated selection only,public30=150945 userreported unchanged. No test/prediction/Kaggle/push/HPO/weights/native sealing. Do not restart completed controller.


## Error-informed single-add final acceptance

models/xgb_error_driven_single_add/FINDINGS.md and ranking.csv:24 declared/all24 QA+correlation passed,120/120 fits and independent post-run audit passed. All24 gains negative(range -175 to -1060);best ef_small30_24h_small_samecategory_share=260580(-175),period[-120,-25,-30],FN unchanged10,FP239->274. No additions;original30/local260755/public150945 userreported retained. Controller72194 exited0/lockreleased;one-round scope complete,no automatic iteration/joint/prediction/test/Kaggle/HPO/push.


## Current30 temporal training and threshold platform authorized

User authorizes directions1/2. models/xgb30_temporal_policy/run_experiment.py session90801,9new fits/11 exact policy-prefix reuse,6x4. Fixed30/local260755/depth5/800/LR.05/lambda10/child1/seed7406/classweight1. allhistory vs recent6/12calendar months vs half-life182.625day mean1 fit sampleweights;full strictpast unlabeled feature histories retained,fit-only vocab. Each4policy exact calibration maximum vs fixed connected max-150 plateau geometric midpoint threshold,8combinations. Every outer3/4/5 uses only earlier prefix1..k-1 labels/cal probabilities;no outer optimization of threshold or150width. Actual pooled officialscore main,period/FPFN auxiliary. Preflight passes,baseline5prefix bytes frozen/reused,checkpoints/lock. No automatic production adoption/newfeature/HPO/test/prediction/Kaggle/push/weights sealing. Complete all before reading results,validate native/schema/prob/ID/source hashes and explicit raw sampleweight hash.


## Current30 temporal training/threshold experiment COMPLETE

models/xgb30_temporal_policy/FINDINGS.md:9new fits/11 exact policy-prefix reuses,4trainingx2threshold rules=8comparisons. Both QA/completion and independent post_run_audit passed;controller90801exit0/lockreleased,no failures or retraining. recent12+exact260760(+5,FP-1,onlyQ2 actually restricted),all+exact260755 baseline,all+plateau150260745(-10),recent6+exact260610(-145,period[-135,140,-150],FP-1/FN+1),decay6+exact260595(-160,all3negative,FP+32/FNsame). Fixed connected max-150 calibration platform did not improve any policy vs exact;current exact threshold .020733166486024857 all3periods,platform .020447-.020510 only2extraFP. Source/native/schema/ID/prob/hash and all12calibration curves independently revalidated,normalized half-life weights checked. Numerical research winner recent12+exact retained in registry,production30/public150945 unchanged;not independent holdout or website evidence. No additional HPO/features/test/predictions/Kaggle/push/weights sealing;no pending controller or follow-up.


## Current30 CatBoost prior-best full LOFO authorized and running

User requests CatBoost using current30 inputs and prior best CatBoost settings,then rank all single drops. models/catboost30_full_lofo/run_pipeline.py session22941;config fromblock_lightweight_fine selectedhighest CBscore d8/800/LR.05/L2=30,has_time=True/Plain/SkipTest/seed7406/classweightsnone,not speed compromise d7/600. Original source highscore467730 is old40 OOF,not assigned current30. Same exact currentXGB30features/order/sharedsources,forwardprefix1..5,own strictly earlier thresholds forcommon2024Q4/2025Q1/2025Q2. New5baseline+30x5drops=155fits,6x4. Rank baseline-minus-drop score ascending(negative=improve),report all/period/FPFN and XGBsameinput260755 diagnostic. Preflight source hashes/ordered30/parameterprovenance/disjointfit/score passed,allfoldersprobed. Eachfit schema/native/prob/ID/constructor/threadcount checks,checkpoints/lock,final independent31thresholdmetrics replay mandatory. No mechanicalmerge/automaticproductionadoption/additionalHPO/weights/newfeatures/test/predictions/Kaggle/push/nativeweights. Fixedparams not guaranteed optimal current30;features selected withXGB createsmodelcomparisonlimitation. Do not duplicate or restart completedoldcampaigns.


## Latest disk cleanup supersedes historical cache/weight retention

User explicitly requests per-stage best only,MD exploration/formula records,and no discarded-variable values. outputs/workspace_cleanup_20261026/README.md and deleted_files.jsonl:9181 files/26956918662 bytes removed,free10099060736->37072420864;285 raw/protected SHA256 unchanged. Native nonwinner search weights,nonwinner per-row predictions,unused NPY and all unprotected PKL feature caches removed. Best original run folders retained per docs/STAGE_BEST_MODELS.md;candidate feature formulas/operations catalog in docs/FEATURE_EXPLORATION_ARCHIVE.md;allsource/MD/smallJSONmetrics/locks/QA preserved. Canonical current30 numeric/categorical arrays +ID/y/fold/month retained at original paths,configs/current30_inputs.json indexes precise hashes. No model execution/copies/newsealing. Historical full manifests intentionally not rewritten;old QA success is historical,full old verifiers/replay may need regenerated removed intermediates. Do not auto restore/retrain old campaigns or claim weights exist for stages that never stored them. Read per-directory CLEANUP_20261026.md before reuse. CurrentCB complete prior to cleanup,155fits/31recomputedmetrics independentQApassed,session22941exit0/lockreleased/followupcatboost30deleted;baseline andbestdrop five-prefix probabilities retained,nonwinner prediction binaries removed afterQA. CB30baseline256715(FP87/FN42),dropmerchant258130(+1415),drophour257535(+820),droppersonal_sum_24h257465(+750);allotherdropsnegative. XGB30/local260755/public150945 unchanged,no auto combineddeletion/test/prediction/Kaggle/push.


## CatBoost29 d7/600 full LOFO user-authorized and running

User explicitly changes CatBoost todepth7/600trees,removesmerchant fromcurrent30 thenrequests allremaining single drops. models/catboost29_d7n600_lofo/run_pipeline.py session26110,5new29baseline+29x5drop=150newfits,6x4. RestLR.05/L2=30/has_timeTrue/Plain/SkipTest/seed7406/Loglossunweighted fixed.29inputsfromconfigs/current30_inputs.json hasheschecked;no restore of cleanedPKL/unusedcolumns,originalsource30order lessmerchant. Baseline29 vsdrop28,currentmerchantarray retained forXGBnot inputCB. Same5strictprefix models and earlierthresholdpool/common2024Q4/2025Q1/2025Q2 pooledscore main,lossascending. Oldd8/80029reference258130(FP?seeoriginalregistry)forparamtimediagnostic only;do not compare toXGB30 asidenticalinput. Preflightpassed150dirsprobed,currentcanonicalhashes,sourceparams,allfitbeforetarget. Checkpoints/lock,nativeconstructor/thread/seed/600trees/schema/ID/probhash eachfit,independent30candidate thresholdmetricQAafterall. No incomplete score reads,no automaticjointdrop/iteration/productionadoption/HPO/classweight/newfeature/test/prediction/Kaggle/push/nativeweightsealing. AfterfinalfullQA latestcleanup policykeepbaseline+bestcompactprobabilities/code/MD/smallJSONanddropnonwinnerpredictionbinarieswithlog;do notrewritefrozenmanifest orretrain. OldCB30completed/closed/followupdeleted,no resumption.


## CatBoost29 d7/600 full LOFO COMPLETE

models/catboost29_d7n600_lofo/FINDINGS.md/results.json/ranking.csv:150fits and independent30candidate QApassed. Fixed29nomerchant baseline258010(FP218/FN29),old same29d8/800258130(-120).16positive singledrops;bestpersonal_std_prior->28score259480(+1470,period[330,975,165],FP254/FN18);hour+1285,amount_to_mean_7d+985,hour_sin+945,global_state_share_1d+895. No joint deletion. Baselinepurefit observed88.91s vsold236.29s (~62.4% reduction;differentbatchload notisolatedbenchmark). All150fits finished beforevalidationfailure:allnumeric hourdrop nativeomits has_time/counter_calc_method butconstructorTrue/SkipTest recorded. Frozen source/oldfailures kept;independentmetadata recovery onlyhandles these omittedkeys whennocategorical,allother checks unchanged,150result hashesunchanged,0retraining. Initialmetadataattempt/logarchived qa/metadata_recovery_initial;finalrecovery29400exit0,original26110exit1metadata,lockreleased. PostQA cleanup140nonwinner scoreNPZ,keepbaseline+best10compactprob,allMD/code/smallJSON/schema/native/oldmanifest/QA retained,qa/post_cleanup passed. Wholeoldverification needsremovedintermediates,notfreshreplayaftercleanup. OriginalXGB30/local260755/public150945userreported remains,noextraHPO/features/weights/test/predictions/Kaggle/push/nativeweightsealing. Follow-upcatboost29todeleteafterfinalreport.


## CatBoost-selected40 revisit with missing-XGB add stage authorized/running

User requests start from oldCatBoostbest40,prune then add variables presentXGB butabsentCB. models/catboost40_revisit/run_pipeline.py session24400 running. Sourceblock_positive_iteration3.selected_models.CB40 (oldOOF483335/public141160userreported),d7/600/LR.05/L2=30/has_timeTrue/Plain/SkipTest/seed7406/unweighted. Currentforward5prefix andcommon2024Q4/2025Q1/2025Q2,prior-onlythreshold;do not resumeoldbidirectionalOOF. Stage1 new40baseline+40independentdrops,selectonebestactuallytested includingbaseline (max1drop,no merging);205uniquefits with1verifiedsamefeatures/params/schema/IDs originalOOFblock5==prefix5reuse=>204new. Stage2 freezeactualstage1winner thenindependently add currentXGB30 absentfields,initial10(up to11ifdropwasXGBfield),<=55additionalfits/<=259newtotal,6x4. No cumulativeadd/auto furtheriterations. Missing14oldcolumns reconstructed fromfraudTrainonlyusingfrozenformula,originalNPYSHA256exact,real/same-second/5000prefix/labelrejectQApassed;existing6othercolumns reused,notduplicate;nooldbulkPKL/testread. Onlyneeded14NPYstorednewdir,allXGB30existingreferences used. Preflightreusevalidator splitinitialization fixbefore0newfits archivedqa/preflight_reuse_recovery,no trainedfoldrerun. OriginalCB30/CB29finished andcleaned,do notrestart. Frozennewsource/protocol/hash andcheckpoint/lock,knownpure-numericnativeomissions checkedviaexplicitconstructor. Finalindependentstage/threshold/metric/native/ID/prob/schema/hashes auditautomatic. AfterfinalQAcleanupnonwinnerbinarypred/cacheskeepingstagewinners+necessarybaseline/new40inputs onlynotnewsealing,retaincode/MD/smallJSON/QAanddonotchangehistoricalmanifests. No HPO/newfeatureformula/weights/test/predictions/Kaggle/push. ProductionXGB30local260755/public150945 stays,allnewresultsadaptive-localnotwebsite.


## Latest user replaces CB40 flow: iterative full single-drop until loss>200

models/catboost40_backward/run_pipeline.py session8751 active. User supersedes prior once-drop-then-add:each complete round independently drops EVERY remaining variable,choose highest gain/lowestloss,accept ifgain>=-200 including -200,thenrepeat allremaining;stopifbestgain<-200withoutthatdeletion (oronefeature remains). Per-step200,nottotal40-baseline loss;keepfinalslim andhighest-scorepath separately;no addition stage pending authorizationlater. ParamsCBd7/600/LR.05/L2=30/has_timeTrue/Plain/SkipTest/seed7406/unweighted/6x4/samestrictforward andpriorprefix threshold/common3periods fixed. Ties currentinputorder. Oldtwo-stagecontroller54712/parent4492/6workers terminated asnecessaryauthorizedflowchange,verifiedexternally allgone;14successfulnewfolds+1oldOOFprefix5 exactlyreused innewpreflight,0successfulretraining,unfinishedworkers mayrerun. Oldlock renamed.pipeline.lock.superseded_by_user,sourcecode/plan/manifest/records preserved,user_flow_switch.json;oldautomationcatboost40-xgbdeleted,do not restartoldpipeline/addstage. Newcolumnsreuse14 rebuiltoriginalhash-exact/sourceexistinginputs,nonewcache reconstruction. Newprotocol/manifest/source frozen,atomicstate/checkpoint/lock,round0existingfolds reused viaexternalrunfolders,perroundcompleteQAthenstepanddynamicfullpool. Independent finalaudit replaysallcandidates/native/schema/ID/prob/hashes/thresholdscore/strictprior/acceptedstepsandstop,thenretainper-roundwinners+baseline/final/bestpathcompactprob cleanupnonwinner ownbinary evidencewithlog,notrewritingmanifest;smallMD/JSON/code preserved. No extraHPO/weights/newfeature/test/predictions/Kaggle/push/nativeweights. PublicXGB30=150945userreported unchanged,localadaptive scoreonlynotwebsite/globalopt.


## CurrentXGB30 historical high-correlation/nearconstant add-back authorized/running

User asks single-add formerly jointly pruned vars into currentbestXGB. Exacthistoryis41->34,not40->36,frommodels/correlation_joint_prune:7fields peer__rel_state_1d,personal_nmerch_24h,seconds_same_category,amount_excess_personal,amount_excess_category,amount_to_shrunk_category_mean,has_customer_history. Allabsentcurrent30;has_historyoriginal>=99.9%dominant value. models/xgb30_pruned_addback/run_pipeline.py session79591 active. Baselineproduction/publicbestXGB30fullhistory260755/public150945,notrecent12+5numericalcandidate. Fixeddepth5/800/LR.05/lambda10/child1/seed7406/scale_pos_weight1,sevenindependent31inputsets,35newfits+5exactbaselineprefixreuse,prior-onlythreshold/common3futureperiods/pooledscoremain.1workerx4threadsreducescontentionwithongoingCB40backward(session8751),CBuninterrupted/no settingschange. Only2newNPY (peerstate,personalabsoluteamt),5sharedCB40reconstructedinputs;all7exactoriginalNPYhashes,independentpeerreal/same-second/prefix/labelrejectQApassed,no rawtest. Code/params/schema/native/ID/prob/sourcehash checkpoints/lock andindependent8thresholdmetric/fitvocabreplayafterall35;no incomplete scores. No union/automaticproductionadoption/HPO/weights/newfeatureformula/test/prediction/Kaggle/push/nativeweightsealing. AfterfinalQAcleanupownnonwinnerpredictionbinarieskeepbest+baselinecodeMDJSONandhashlog,neverdeleteCBsharedcolumnsorcurrent30sources. Localrepeateddevscore notwebsite.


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

## XGB30 targeted context (2026-10-29)

User-authorized monthly/category stress and three strictly-past targeted additions completed. 15 new prefix fits, independent audit passed; none positive: near-amount same-category 24h count -545, recent-vs-older amount dispersion -595, near-amount recency -765 versus baseline 260755. XGB30 remains unchanged, public 150945 user-reported. Full `models/xgb30_targeted_context/FINDINGS.md` and `models/xgb30_error_analysis/STRESS_20261029.md`. Retrospective outer-label category groups are diagnostic only, not a deployable rule or independent holdout. QA before cleanup verified; 15 own nonwinner probability files removed with hash/byte inventory, baseline and inputs retained. CatBoost backward search remains paused by user.

## XGB30 depth8 existing single-add contrast (2026-10-29)

User-authorized 30 fits, depth8 baseline and five independent existing teammate features, with depth5 five-prefix baseline and historical single-add results reused. Independent audit passed. Depth5 30=260755, depth8 30=260140 (-615); depth8 + peer__rel_hour_7d=260525 (+385 conditional on depth8, -230 vs original depth5), historical depth5 addition -155, descriptive interaction +540. Other four candidates gain 0,0,0,-5 vs depth8. No automatic adoption/prediction/submit. Full results models/xgb30_depth8_existing_add/FINDINGS.md; local repeated-development results not holdout/public. After QA removed 20 nonwinner probabilities with hashes, kept depth8 baseline/best and external depth5 baseline; prior audit replay needs rebuilding removed intermediates.

## XGB30 depth8 + CatBoost46 missing union (2026-10-29)

User requested joint addition of current CatBoost46 absent XGB30 to original XGB parameters with depth8 only. After 2 exact same-role exclusions, add 44 columns simultaneously (74 total), numeric peer hour distinguished from categorical own hour; same-second teammate semantics preserved. Five new strict-prefix fits; five depth8 baseline fits reused. Independent source hash/vocab/native/ID/probability/threshold/metrics audit passed. Depth5 baseline260755 FP239 FN10; depth8 baseline260140 FP302 FN12; 74-input union259660 FP188 FN19 (-480 vs depth8; -1095 vs depth5). Repeated local dev, not public or independent holdout; no automatic prediction/upload. See models/xgb30_depth8_catboost_union/FINDINGS.md. Retain five union compact probabilities as requested comparison and shared baselines.


## XGB30 depth8 CatBoost46 single additions

44 independent candidates: 195 new folds plus 5 previously audited candidate summaries, depth8 baseline260140. Best peer__rel_hour_7d +385, score 260525. See models/xgb30_depth8_catboost_single_add/FINDINGS.md and qa/post_run_audit.json. Local repeated-selection development only; prior 4 nonwinner probabilities already removed, historical summaries reused without claiming recomputation. No production adoption, test, submission, or CatBoost restart.


## 2026-11-07 public151190 and planning-only hold

User reports sequence32/lambda5 submission public151190, +245 vs originalXGB30 public150945; local261195,+440. Champion data updated with localCSV SHA256 and unknown upload timestamp. Generation-time results/protocol/QA remain historical records; public report is supplemental public_result_20261107.json. Prioritize paired feature×L2/seed robustness, then sequence representation and first-stage provenance. All further training, inference and model experiments on hold by user request; this turn records score and revises plans only. outputs/submission_sequence32_lambda5_20261107/REMAINING_DIRECTIONS.md contains revised plan.


## Paired sequence/L2 check COMPLETE (2026-11-07)

models/sequence32_seed_check completed2sentinel+40main fits with independentQA. Original seed-only representative30lambda10/32lambda5 prefix3 probabilities bitwise unchanged; predeclared commonsubsample.9/colsample1 used for7407/7408 four-cell main experiment. Frozen7406first-stage signals. Sequence gains atL2=10 +365/+570,atL2=5 +1215/+1085;lowerL2 gains30 -740/-270,32 +110/+245. Full32lambda5 vs same-seed30lambda10 +475/+815,periods[180,140,155]/[295,275,245]. Active sampling seeds differ. This is a changed-training-condition paired stress check, not independent replication of full-row151190 scheme. Best sampledscore261140 belowexistingfull-row261195;publicchampion151190file preserved. Raw inheritedprotocol has unusedparentmetadata;effective_execution_protocol.json explicitly records actual2+40 scope. Source/native/schema/ID/probability/32calibrationcurves/80fit-vocab/pairedperiodaudit passed. Controllercomplete/lockreleased/no backgroundtask. No officialtest/newpredictions/Kaggle/push/weights. Nextplannedpriority risk-sequence timescale/decay,thenfirst-stage source;neitherstarted.


## Risk sequence timescales COMPLETE (2026-11-07)

models/sequence_timescales completed30/30new fits and independentQA(30native/prob/ID/schema,60fit-vocab,28thresholdcurves/metricsets,60literalhistories,56syntheticboundaryrows). Fixedfirst-stage7406risk andsecond-stagefullrow/fullcolumn7406/depth5/800/LR.05/L2=5/child1/unweighted. Baseline261195 retained:short6h−870,long48h−450,last5−415,decay6h−335,span−115,decay_span−190. SpanFP144/FN11 vsbaseline151/10;no newwinner. Originalpublic151190file unchanged,noofficialtest/newsubmissionprediction/Kaggle/push/weights. Controllercomplete,lockreleased,no backgroundtask. Nextresearchpriority first-stage risk source withfrozen sequence/second-stage controls;notyetstarted. Do not rerun this finite design or autoexpand windows.


## Autonomous risk campaign COMPLETE (2026-11-07)

models/autonomous_risk_campaign完成约104分钟自主研究，495成功fit/99唯一完整候选，独立总审计通过。最初90分钟派发时限后，在用户允许的两小时总预算内补齐已声明容量20配置池；qa/first_time_cutoff保存首轮结束记录，qa/capacity_completion_authorization.json记录补齐范围，未扩展新候选。无未完成候选池，无后台任务，lock已释放。

公开151190对应本地261195(TP5259/FP151/FN10)。新最高为33项XGB261650(TP5262/FP150/FN7)，+455，相对原30项260755 +895。新候选合用ownXGB30与peerCatBoost46各自的历史风险强度/异常距今时间（共4项），在实际条件单删中删第二阶段logamt_vs_global_category_7d，第二阶段depth5/800/LR.05/L2=5/child1/seed7406/未加权不变。该列仍为冻结第一阶段原模型输入，不称全管线删除信息。来源联合+360，单删+95；随后33项全单删与20配置均无新增益。本轮10个LightGBM配置无胜出。逐期增益[15,435,5]集中2025Q1，早期2024Q3压力−315，仍为反复使用的本地研发证据。

FINAL.md、selected_model.json、RESEARCH_SUMMARY.json、qa/independent_final_audit.json为入口。第一阶段peer缓存是严格前推46项模型（非原双向OOF），原same-second输入语义保留，新风险历史整秒排除。当前公开冠军151190未被新模型赋值，未读取officialtest/生成新提交/Kaggle/push/权重封存。初始基线元数据修复档案保留，2成功折复用。任务已完成，不重复启动原controller；后续根据用户指令选择公开检验或新的研究范围。


## Current33 prediction COMPLETE (2026-11-07)

用户请求的最高33项预测已完成，scripts/predict_risk33.py及scripts/audit_risk33_prediction.py全QA通过。outputs/submission_risk33_20261107/submission_xgboost33_dual_risk_ready.csv，469843行/4587333字节/Dummy顺序/ID,is_fraud整数，阈值.018828515894711018，标记12592。local261650，public未知。SHA25690e4f4c58fee26b725d9ca5457460ba6136bc34cd61ce555a3e81bcc36d8ecca。peer第一阶段与33项第二阶段各一次全标签fit，own第一阶段复用缓存；peer新历史风险严格前推阈值，旧sixblock阈值仅验证旧46CSV全部判定复现。peer46全训练/成熟prefix、peer风险全训练逐值/测试literal/futureprefix、两阶段native参数/fit-only词表/独立thresholdcurve/格式/重复推理通过。checkpoint包括peer_scores.npz及test_inputs.pkl，勿重复拟合。lock释放，无后台模型任务。未上传/查分/push/原生封存，原公开151190文件保留。


## Dual-source public150210 and own-XGBoost focus (2026-11-07)

用户报告最新双源33项公开150210，比自身风险32项151190低980，比原30项150945低735；本地261650比32项261195高455，排名反转。来源用户文字及Kaggle链接，无独立Kaggle调用/上传时间或字节核验。data/leaderboard_results.json与outputs/submission_risk33_20261107/public_result_20261107.json记录，原生成结果与QA不改。当前公开冠军仍outputs/submission_sequence32_lambda5_20261107/submission_xgboost32_sequence_lambda5_ready.csv，151190。

用户倾向集中研究自己的XGBoost。后续以自身XGB30第一阶段＋自身历史风险32项/L2=5为锚，降低CatBoost历史风险、多模型扩展优先级；保留已验证的原始输入，包括标签无关peer__rel_category_1d，这不等于继续使用CatBoost打分。优先改进跨期迁移诊断及自身第一阶段风险生成方式。33项同时改peer风险、删一背景列、重选阈值，不能把−980全归因单个组件。本地增益435/455集中2025Q1，早期压力−315要保留。当前回合仅更新记录/计划，没有新训练、预测、Kaggle或后台任务。用户这里只询问研究方向，后续执行待明确继续指令。


## Own-XGBoost teacher-risk experiment authorized (2026-11-09)

用户指示推进“固定第二阶段，研究自身第一阶段风险生成方式，小批单因素对照”。models/own_teacher_risk/run_experiment.py固定公开151190对应的32项第二阶段结构/depth5/800/LR.05/lambda5/child1/seed7406/未加权全采样。第一阶段独立比较lambda5、lambda20（原lambda10）及最近6个月标签（原全部历史），不组合。各候选各自前推阈值，风险仍为同cc_num、严格过去24h最近10笔、整秒排除的强度/距今；recent6不截断原始历史输入。

第一阶段13新增拟合+2缓存复用，第二阶段15新增拟合，5进程×4线程。28新增拟合成功折保留；历史清理的概率在新目录重建，旧记录不改。主排序Q4/Q1/Q2 pooled官方score、2024Q3压力及月度/类别支持诊断单列，无隐性辅助否决。当前运行session88949，execution.log/progress.json/pipeline.lock跟踪，勿重复启动。无officialtest/新提交预测/Kaggle/push/原生封存，不自动扩展。


## Own teacher risk experiment COMPLETE (2026-11-09)

models/own_teacher_risk完成28/28新增拟合（teacher13+stage2 15，另复用2），独立QA通过：60 fit-only词表、16阈值曲线、严格前推/ID/native/probability/source哈希、last10/整秒/24h边界；风险特征13188历史回放及原版数组逐值一致。所有controller完成、pipeline.lock释放，无后台任务。

固定公开151190对应第二阶段32项/depth5/800/LR.05/lambda5/child1/seed7406/未加权全采样。仅第一阶段lambda10→5降180至261015，→20降330至260865；recent6标签窗口本地261345（+150），TP5260/FP151/FN9，对原261195多TP1、相同FP，逐期[-5,+155,0]，2025年3月+160、其他月份合计−10；早期2024Q3全为89470。挽回1欺诈/无新增漏报、移除12并新增12误报。recent6不截断原始历史输入，只改变第一阶段标签训练期；第二阶段保持全历史。

recent6为有限设计内本地最高，仍集中2025Q1，不证明跨期稳健或公开提分。selected_model.json production_adoption=false，公开冠军保持151190，不自动替换。FINDINGS.md/results.json/qa/independent_final_audit.json为报告入口。没有officialtest/新提交预测/Kaggle/push/原生权重封存；不重复拟合或自动扩网格。


## Teacher window sensitivity running (2026-11-09)

用户继续指令授权models/teacher_window_sensitivity：固定原始全历史XGB30教师参数与公开151190第二阶段32项/lambda5，独立比较第一阶段最近3/9/12个月标签，对照原全历史和上轮recent6。每候选自身严格前推阈值，原始无标签历史不截断。前缀完全相同者复用，第二阶段实际风险输入逐值验证；7 teacher+7 stage2新增拟合，16等价前缀复用，5进程×4线程。session93262，execution.log/progress.json/pipeline.lock跟踪，不重复启动。主排序既定三季度pooled score，月度/类别支持/早期压力独立描述。上轮recent6只+150且集中Q1，当前并不视为公开改善。不读officialtest、不生成提交/上传查分/push/原生封存，不自动扩网格。


## Teacher window sensitivity COMPLETE (2026-11-09)

models/teacher_window_sensitivity已完成14新拟合（teacher7+stage2 7）、16等价前缀复用，5进程×4线程；controller93262退出0、lock释放。新3个月260995/−200，季度[-170,+125,−155]；9个月261160/−35，[0,0,−35]；12个月261185/−10，[0,0,−10]。旧6个月261345/+150仍是本地最高，[-5,+155,0]，3月单月+160。长窗口早期前缀本来相同，0不是独立稳定性证据。未支持扩展时间窗口网格或自动采用6个月。

独立审计qa/independent_final_audit.json通过：14新增、60 fit-only词表、20阈值曲线、分割/ID/native/prob/source哈希、整秒/last10/24h；风险13188回放与复用前缀逐值检查。FINDINGS.md/results.json为入口。residual_diagnostic.json显示5窗口共同漏报7笔，原版10漏报仅1无已知历史风险、4无此前异常标记，另6笔已有异常历史仍漏报。诊断标签知情、不是独立验证；目标季度降阈值oracle仅诊断，不得作为校准/部署规则。

下一优先级研究第二阶段如何利用已有风险及共同漏报机制，未启动额外实验。公开冠军仍151190；无officialtest、新提交预测、上传查分/push/原生封存。不要重复运行本有限设计或自动扩量。


## Stage2 risk-use research running (2026-11-09)

用户继续指令授权models/stage2_risk_use：固定公开151190自身原XGB30教师/24h最近10笔风险，第二阶段depth5/800/LR.05/lambda5/seed7406/未加权全采样。独立比较历史风险强度正向单调、强度正向+异常年龄负向单调，以及仅加入当前交易自身第一阶段严格前推logit。3分支×5前推=15新候选拟合；另3个primary prefix按原版重建，逐值复现概率后做样本SHAP和风险置缺失敏感性，共18拟合。5进程×4线程，controller16300，execution.log/progress.json/pipeline.lock，不重复启动。

已有历史异常仍漏报不等于忽略风险：SHAP是拟合模型解释，风险置缺失是分布扰动诊断，均非因果证据；单调假设可能损害误报控制。当前first-stage logit来自各quarter之前标签训练，fold0缺失，不用当前标签拟合或目标季度选阈值。候选不组合、不修改窗口、不增加CatBoost、不使用ID规则。主排序既定三季pooled官方score，早期Q3/月度辅助，无隐性否决。无officialtest/新提交/Kaggle/push/原生权重封存。


## Stage2 risk use COMPLETE (2026-11-09)

models/stage2_risk_use完成18/18拟合（3候选各5+3基线诊断重建），controller16300退出0、lock释放，无后台任务。固定原own教师/24h最近10笔、第二阶段depth5/800/LR.05/lambda5/seed7406/未加权全采样。monotone_strength260865/−330，双单调260915/−280，当前teacher前推logit260665/−530，原版261195在本有限设计内保留；不扩约束网格/自动组合。独立QA通过36fit-only词表、16阈值曲线、来源时间/ID/hash/native/单调行为、3baseline概率逐值复现。

诊断修正“第二阶段未利用好风险”假设：6笔已有异常标记的原版漏报，两风险SHAP合计全部为正，置缺失后分数全部下降；10漏报中7正SHAP、8去风险降分、0去风险被挽回。负向贡献多为金额/类别背景/时段，但不能因此断言这些证据错误。置缺失模型score259305（−1890）是分布扰动敏感性，不是重训因果效应。按历史异常额外OR全拦截会挽回6却新增1894FP，净−8570，仅描述性诊断，未部署/调目标阈值。

FINDINGS.md/results.json/diagnostic_summary.json及runs/diagnostic_*/diagnostic.json为入口。当前本地5269正例完美score263450，原版距上限2255；已反复研究，不宜围绕10个错误无限定向修补。后续优先历史压力分组与局部/公开迁移审计，尚未启动。旧category/金额与序列关系实验保持不变，不简单重做。公开冠军151190、全历史第一阶段原32项不变，recent6仍仅前轮本地候选。无officialtest/新提交预测/Kaggle/push/原生封存。


## Research reset / planning only (2026-11-09)

用户认为局部修补不足以填平公开约5000分差，要求重新规划。docs/RESEARCH_RESET_20261109.md为新路线。暂停围绕10漏报的特征/风险/正则/窗口微调；不启动新训练。优先数据生成/采样支持反转→冻结机制压力评价→覆盖均衡训练×削弱构成代理输入的有限2×2，先自身单阶段XGB30隔离，支持后才回32项风险链。具体列组/权重/拟合数须数据审计完成后锁定，目前只是方案。

本轮直接读取fraudTrain.csv复核：2024Jan–Jul511837正常全部在六类gas_transport/grocery_net/grocery_pos/misc_net/misc_pos/shopping_net；2024Oct–2025Jun这些类0正常、3803欺诈，占5269的72.18%。这条此前已有证据但未提升优先级；不直接等同泄漏或公开差距原因。局部完美score263450、原261195，剩余2255只说明本地目标接近上限，不能与公开5000换算。

下一步计划先只读数据/规则/无标签test支持审计、利用缓存评估不同历史构成与混合类别风险。没有test标签就不能识别条件标签漂移或推断FP/FN，重加权不能补出无支持正常样本。旧标签重划不称新盲测，不反向拟合已知公开榜排序。本轮未读取officialtest、未新拟合/预测/Kaggle/push/封存，线上评价页不可读取，公开分数范围/缩放待官方材料核验。公开151190锚点保持。


## Stage1 data mechanism audit COMPLETE (2026-11-09)

用户授权“按阶段推进，先看阶段一”，并提供竞赛Overview链接。models/data_mechanism_audit_20261109/完成原始1402996训练/469843无标签test只读审计，无fit、推理、新提交或新分数查询；FINDINGS.md/RESULTS.json/stage1_decision.json为入口，qa/independent_final_audit.json通过16成本曲线/4模型原分数/来源哈希/分组加总/身份130literal回放。阶段二未启动，用户先审阅阶段一。

构成：252类别×月格中正常仅50格，fraud全252；8486/10593(80.11%)欺诈处于当月无正常类别。主验证4842/5269(91.90%)欺诈处于此类格，混合同月标签类别仅427欺诈。更粗六类别主验证3803/5269(72.18%)、0正常事实复核。test整体更接近全18月train：类别TV.00695/小时TV.00859，对现9月主验证为.45999/.31788。正常train与无标签test的14类别时间中位顺序rankcorr1；相对进度6bin类别JS.09051，对同日历月.40361，支持阶段构成而非单纯季节漂移，但不证明生成代码/条件标签相同。test全693商户已见、469292行静态客户已见、仅551行新客户。未知test标签不得估FP/FN或先验。

新增风险链确认测试端客户混合：scripts/predict_sequence32_lambda5.py新增2风险按原始cc_num，而基础30项使用静态客户键。test466881行卡号含科学计数格式，22rawcard组对应多个静态客户(18922行)。保持概率/阈值/历史规则，只改group key：训练两风险逐值不变；原test风险逐值复现，静态key版本有9180行(1.95%)输入变化，8627处于混合组；强度9179/年龄476行变化，priorflag+9/−461。无新模型推理或修正CSV，公开作用未知，不能声称能补5000分；旧QA只验证rawcard定义未验证客户语义。不要无声覆盖旧151190产物。

压力缓存四模型/五prefix全部复用；Jul own32比dual33+290，AugSep+25，原primary却−455；直接扩展JulJun后dual仍高140，不能声称新面板已修复public排序，更不能调权拟合旧榜单。JanMar无缓存前推模型，AprJun仅校准概率，无更早校准阈值，不冒充全时期独立验证。目标月纯/混合类别是标签知情事后诊断，不能做部署信息。

规则于公共KaggleOverview浏览器正文核实：https://www.kaggle.com/competitions/transaction-fraud-detection/overview 。TP+50/FN−100/FP−5，公开30%/隐藏70%，未写额外缩放；后台metric代码未审计。页面写每队每天4次，必须与用户滚动2h4次同时遵守，未来任何明确授权上传前核查真实时间/日界线/额度，仍不得自动上传或读取新分数。PDF/页面示例469842而原test与Dummy469843，三CSV均完整ID集合+精确Dummy顺序/hash；Dummy是raw顺序置换，无ID错位，不删1行迎合说明。

审计初次阈值端点与原中点不同，校准判定相同却改变风险归一化；保留源/日志后恢复精确中点。另初次误要求CSV按raw行序，修正为Dummy排列+rawID集合；记录qa/，原模型/CSV未改。原始CSV哈希前后不变。下一阶段应先建立风险客户一致性修正版对照，再冻结有数据依据的覆盖/转换压力评价；原2×2列组/权重仍待冻结。当前无新训练、无后台任务，不自动进入阶段二/三。


## Phase2 identity fix and evaluation freeze COMPLETE (2026-11-09)

用户继续阶段一后的工作。models/evaluation_reset_20261109完成两部分：修正版test风险客户键及覆盖评价冻结。独立QA通过，prepare60823/最终模型75687/audit20518均退出0，两个lock释放，无后台任务。仅1新原32全标签fit(约41.23s)，原XGB30 firststage缓存不重训；旧32输入全部469843概率及CSV判定逐值复现，旧schema/参数/阈值.015460439957678318不变。静态客户键修正两项test风险9180行，输出概率变5936行、最终判定57行（45由0→1，12由1→0）；标记12662→12695。未知标签不得称TP/FP/FN或提分。原151190文件保持，修正版production_adoption=false。

可交付outputs/submission_sequence32_identityfix_20261109/submission_xgboost32_identityfix_ready.csv，469843行/4587333字节/Dummy顺序，SHA25661f83f6bb5246dee8f6acc6b0dd9b84974737412489ebd255ed7622cea086143。scripts/predict_sequence32_identityfix.py、results/protocol/fit_checkpoint、qa独立审计和decision_changes.csv为入口，完成后再调用直接验证结果返回，不再fit。未存原生weights。

新evaluation_protocol.json/splits冻结：训练数据静态customer×7day week hash(salt7406)%5；outer i score组i，cal组(i+1)%5，其余3组fit。fit删除同客户距离score/cal任一事件≤24h的行，cal删除距score≤24h。各角色全部14正常类别/14欺诈类别/18个月；每行score一次。fit约79.5–81.1万、cal26.9–27.9万、score27.5–28.6万。此为有意包含早/晚月份标签的回顾性覆盖压力检验，不是前推/新盲测；客户周隔离不保证所有episode独立。

覆盖协议只允许单阶段原30项无标签历史输入，禁止直接复用监督teacher风险特征（需外层嵌套排除score/cal标签）。原三季度前推主分数及早期压力保留，覆盖分数另列，不按不同样本数直接相减/相加，不拟合旧公开排名权重；两轴Pareto报告，同向改善可称一致证据，冲突不自动采用/否决。新coverage模型0fit，阶段三未开始，列组/权重未冻结。下一步先在冻结覆盖划分跑原XGB30基线，再设计有限结构性对照，不能自动恢复旧消融/风险参数搜索。

FINDINGS.md/stage2_status.json与outputs README为完整交接。无Kaggle上传/新分数查询、push或封存；未来仍需明确上传查分授权并同时遵守官方4/day与用户4/滚动2h。


## Own32 nested coverage baseline authorized/running (2026-11-09)

用户明确要求继续、以公开最高32项为基线，取代上一轮先跑单阶段30的安排。models/coverage32_nested_20261109/run_baseline.py固定原own32架构：teacher原30 depth5/800/LR.05/lambda10，stage2原32 lambda5，seed7406/未加权全采样；复用冻结5外层customer×week及24h purges。30新增fit：每outer5个严格前推teacher+1个stage2，5进程×4线程，session63120，execution.log/progress.json/pipeline.lock，勿重复启动。

禁止直接复用旧风险NPY进覆盖CV：旧教师见过外层cal/score标签。新teacher仅outer.fit AND fold<k拟合，在整个quarter k打分；历史teacher阈值仅outer.fit且1<=fold<k的历史概率/标签。风险按static customer、24h最近10笔/整秒排除，允许早先无标签cal/score事件但不含其标签。stage2只fit outer.fit，阈值只cal，评估只score。原训练无排除风险定义逐值复现为预检；outer cal/score标签始终不进入teacher生成。

这只是在新评价下重建32基线，没有新参数/权重/特征候选；覆盖stage2使用跨早晚日期的历史fit标签，仍非严格前推/新盲测，保留原261195另列，不与全量覆盖总分相减。外层风险teacher须嵌套重建的旧限制被本协议满足，不改旧文件/划分/协议。无officialtest、新提交预测/Kaggle/push/原生weights。151190冠军保留，客户分组修正CSV仍是未知public候选，不另重训正式模型。


## Own32 nested coverage baseline COMPLETE (2026-11-09)

用户指定32为基线，models/coverage32_nested_20261109完成30/30fit（25嵌套前推teacher+5stage2），session63120退出0，独立audit82917通过，lock释放。固定teacher原30 depth5/800/LR.05/lambda10、stage2原32 lambda5、seed7406/未加权全采样。原冻结customer×week/24h purge不变。每teacher只用outer.fit AND fold<k，历史阈值只outer.fit且1<=fold<k；outer cal/score标签始终排除。旧teacher风险NPY未直接复用，无排除原风险定义逐值复现为预检。新风险static key训练等价，风险last10/24h整秒排除，raw30既有peer同秒先前行语义保留。

覆盖全1402996行：TP10490/FP1521/FN103，score506595。前6月424556行TP3363/FP1143/FN82/154235；后12月978440行TP7127/FP378/FN21/352360。原主验证月份在新覆盖划分下720005行TP5260/FP210/FN9/261050；原前推261195另列，不把两种训练/校准设计差异称生产提降分。覆盖student可能用晚于heldout记录日期的fit标签，故非前推/盲测；teacher始终前推且排外层标签。全标签生产模型数据量也不同。

前6月占79.61%FN、75.15%FP，原两风险按定义尚不可用；不能仅因早期错误多就改为修补早期或事后删预热期。混合类别×月2107fraud中FN101、FP1521，零正常格8486fraud中FN2；覆盖CV没有自动消除构成捷径。public测试成熟历史，不保证早期改进迁移。

QA30fits/60词表/25成本曲线/800历史回放、native/schema/ID/hash、outer cal/score标签隔离及扰动向量不变、每行score一次、月份/类别加总通过。FINDINGS.md/results.json/baseline_registry.json/月类CSV与qa为入口。原151190产物保留，身份修正版仍仅待公开检验候选。本轮无officialtest读取/新提交预测/Kaggle/push/weights封存，不重复fit。后续结构性候选以32出发，需在拟合前锁定影响teacher还是stage2；本轮未开始新候选。旧单阶段30-only协议字节保留，本次32扩展明确满足全嵌套条件。


## Own32 structure2x2 authorized/running (2026-11-09)

用户继续推进公开最高32基线后的结构性研究。models/structure32_factorial_20261109/run_experiment.py锁定stage2-only2×2：原32cell复用；balance、context_drop、joint三新候选，各5原前推+5冻结覆盖=30新拟合，5进程×4线程，controller20634，execution.log/progress.json/pipeline.lock，勿重复启动。teacher与两风险冻结；覆盖用已QA的outer-specific嵌套风险，前推用原风险，30个teacher源fit复用，无新teacher训练。

balance只用本次fit统计category×label×month，月质量从n温和到sqrt(n)，每category×label总质量保持原值（显式float32权重，relative1e-7核验）。不乘inverse prevalence、不resampling、scale_pos_weight仍1；cal/score原成本不加权，每候选自身更早/独立cal概率选阈值。实际权重预检范围约.627–96.494，稀少边界格可有较高权重，需报告effective_n，不能笼统称微弱干预。

context_drop联合删除第二阶段5项：category_past_share/category_history_count/logamt_vs_global_category_7d/peer__rel_category_1d/bc3_category_past_share_transition_context_z，32→27。原teacher仍含原30项，merchant与其他行为类别摘要保留，因此不是全管线删除类别信息；只检验stage2直接依赖。joint同时执行这组删除和同一fit-only覆盖权重，不机械合并历史单删。

参数depth5/800/LR.05/lambda5/child1/seed7406/全行全列不变。原前推261195和新覆盖506595分别比较，同批分数双轴/Pareto、显式季度/成熟/预热/早期Q3；不加权合成、不为旧public调评价权重、不设隐性辅助否决。完整30fit后统一读分数并独立QA/交互效应。无新特征组/HPO/权重grid、officialtest读取/新提交预测/Kaggle/push/nativeweights，公开151190与身份修正版CSV均保持。


## Own32 structural2x2 COMPLETE / NO_CONCORDANT_INCREMENT (2026-11-09)

models/structure32_factorial_20261109完成30/30新stage2 fit，controller20634退出0，独立audit5329通过，lock释放、无后台任务。以原32为基线，teacher固定/覆盖outer-specific嵌套风险复用。balance/category-context5列联合删除/joint三方案，原前推5节点+覆盖5outer。无新teacher训练/HPO/新增特征/官方test或提交。

baseline前推261195/覆盖506595；balance260725(−470)/506120(−475)，前推期[-545,+110,−35]，早期Q3+270；覆盖成熟+320（少94FP多1FN），预热−795。整体覆盖少265FP却多12FN，损失1800>节省1325，不按成熟片段重选。context_drop第二阶段32→27，前推233445(−27750，FN10→197/FP151→91)、覆盖477260(−29335，FN103→238/FP1521→3338)。joint227715(−33480)/478600(−27995)。原32唯一两轴Pareto，无新晋级。条件交互forward−5260/coverage+1815，不称统计显著或有效联合。

删除组：category_past_share/category_history_count/logamt_vs_global_category_7d/peer__rel_category_1d/bc3_category_past_share_transition_context_z。teacher仍用原30，merchant/其他行为类别摘要保留，不是全管线去类别信息，不能扩大结论。结果反对本轮“删除直接背景改善迁移”具体做法，不否认已观察漂移或证明所有背景永久有效。

balance仅fit category×label内按month做sqrt计数均衡，保持组总质量，float32输入relative1e-7守恒；不额外乘class imbalance、不resample，cal/score不加权。权重范围.627–96.494，effective_n/fit .761–.957；稀少边界格高权重如实记录，不自动扩强度grid。独立QA30fit/60词表/36成本曲线/10独立权重公式/heldout标签扰动不变/质量守恒/native/schema/ID/hash/交互与Pareto通过。

FINDINGS.md/results.json/monthly.csv/interaction_effects.json/selected_models.json/decision.json及qa为入口。公开冠军151190及身份修正版CSV不变，本轮无新预测/上传查分/push/nativeweights封存，不重复fit。下一方向保留背景信息研究条件建模/表达，先核对既有category金额画像实验避免改名重复；当前未启动新方向或权重网格。


## Own32 category experts COMPLETE / NO_CONCORDANT_INCREMENT (2026-11-09)

用户继续条件建模研究。models/category_experts32_20261109完成109专家fit（前推39=3/5/8/11/12，覆盖70=14×5；总训练行7439260），controller86794退出0，独立audit22460通过，lock释放无后台任务。不是重跑rawcategory加入（旧30项−1380）或正常金额CDF；保留全部原32输入/背景，按类别训练stage2同固定depth5/800/LR.05/lambda5/child1/seed7406/未加权模型。FIT缺任一标签精确回退原全局32。teacher与风险冻结，覆盖继续使用已排外层cal/score标签的nested risk。

2输出共用专家：hard直接路由；support_shrink固定alpha=min(n0,n1)/(min(n0,n1)+100)，logit向global32收缩，输入clip1e-6仅数值稳定，unsupported精确fallback，无类别阈值搜索/收缩grid。每候选各自更早前推/独立覆盖cal按原未加权utility选一个跨类别阈值。

global32 forward261195/coverage506595保留。hard254355(−6840，逐期[-3815,−2050,−975])/502185(−4410)，forwardFP1039/FN26，coverageFP1233/FN142；覆盖成熟−2665/预热−1745。shrink260090(−1105，逐期[-1000,+100,−205])/505470(−1125)，forwardFP252/FN14，coverageFP1266/FN119；覆盖成熟−520/预热−605。两方案均被原32双轴支配；收缩仅缩小损失未晋级。覆盖0fallback仍下降，不能只归因前推无正常支持造成fallback；不证明所有类别条件架构永久无效，不自动扩专家/收缩网格。

独立QA109fit/218词表/27成本曲线/fit-only支持alpha/角色时间排除/32项保留/native/schema/ID/hash/独立logit公式/精确fallback通过。FINDINGS.md/results.json/monthly.csv/routing_coverage.json/decision.json与qa为入口，成功专家概率和元数据保留不重训。无officialtest读取/新正式预测/Kaggle/push/nativeweights，public151190与身份修正版CSV不变。连续结构方向阴性，当前不自动开下一批；后续应有新证据/机制再锁定设计。
