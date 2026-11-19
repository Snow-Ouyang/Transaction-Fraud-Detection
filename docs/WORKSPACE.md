# 工作区整理记录

## 2026-11-19 清理及最终交付

以 [final/](../final/README.md) 为入口。三份关键提交及原概率导出已保留。清理分批核对路径、大小及 SHA256，共删除 3,931 个文件、7,262,081,646 字节。已核验 48 个受保护文件的哈希，包括两份 LFS 原始 CSV、项目 PDF、三份提交及其说明和 36 项管线。清单、执行日志及保留待确认项在本地 `cleanup_20261119/`。

历史概率规则回放与 158,745 原件字节一致。由原始 CSV 重新拟合再应用同一规则后相差 9 个测试 ID。报告及运行命令见 [最终复现说明](../final/README.md)。

## 历史整理记录

2026-10-22，用户取消模型封存并要求不再运行模型代码。此后仅执行文件整理和文档更新，没有再训练、预测或模型重放。

## 保留

- 原始训练/测试CSV，内容不变。
- 十二阶段原始训练权重、代码、schema、阈值、参数、汇总指标、选择记录与历史QA。
- 四份当前提交CSV（共约18.3MB）和原始权重（共约79MB），及当前关键预测记录。
- 行为背景、已选特征工程及完整训练/测试联合特征缓存。完整联合缓存约465MB，仅保留一份。
- 用户提供的三份榜单结果及截图来源，见[LEADERBOARD](LEADERBOARD.md)。

## 清理

- 取消的新增封存副本约10.4GB；原始权重未删除。
- 历史逐笔压缩预测1,329份，约2.17GB；对应汇总指标保留。
- 重复/过时缓存、初次尝试和旧复现逐笔结果、临时重放CSV等，约1.3GB。
- 封存工具与小型审计记录撤出正常入口，转入`archive/maintenance/cancelled_sealing_20261022/`。

操作日志见`outputs/workspace_tidy_20261022.json`。取消后没有继续封存、重训或重新选参。

## 复现边界

历史QA属于清理前的执行记录。依赖的逐笔预测和部分缓存已清理，需要时应重建生成数据；不能声称旧完整验证脚本现在仍可直接通过。原始权重及输入/阈值记录保留，没有改写历史manifest来掩盖已清理文件。

已提供公开榜score：XGBoost25为22,420，CatBoost26为−40,120，CatBoost16为−60,685；XGBoost15未提供。开发期、公开榜和隐藏榜口径不同。本次只整理，不执行新的模型改进。

## 整理后的新授权实验

用户之后授权继续本地特征增量实验，上文“只整理/不执行”仅描述整理阶段。`models/new_context/`已完成固定参数30次拟合，新增35项背景，联合候选61/60项，见[FINDINGS](../models/new_context/FINDINGS.md)。它没有新增原生模型封存副本，新增特征缓存约202MB，另保留紧凑概率与MD/JSON；四份既有提交和原始权重保持原路径。本轮没有上传、push或读取官方test。


## Latest disk cleanup supersedes historical cache/weight retention

User explicitly requests per-stage best only,MD exploration/formula records,and no discarded-variable values. outputs/workspace_cleanup_20261026/README.md and deleted_files.jsonl:9181 files/26956918662 bytes removed,free10099060736->37072420864;285 raw/protected SHA256 unchanged. Native nonwinner search weights,nonwinner per-row predictions,unused NPY and all unprotected PKL feature caches removed. Best original run folders retained per docs/STAGE_BEST_MODELS.md;candidate feature formulas/operations catalog in docs/FEATURE_EXPLORATION_ARCHIVE.md;allsource/MD/smallJSONmetrics/locks/QA preserved. Canonical current30 numeric/categorical arrays +ID/y/fold/month retained at original paths,configs/current30_inputs.json indexes precise hashes. No model execution/copies/newsealing. Historical full manifests intentionally not rewritten;old QA success is historical,full old verifiers/replay may need regenerated removed intermediates. Do not auto restore/retrain old campaigns or claim weights exist for stages that never stored them. Read per-directory CLEANUP_20261026.md before reuse. CurrentCB complete prior to cleanup,155fits/31recomputedmetrics independentQApassed,session22941exit0/lockreleased/followupcatboost30deleted;baseline andbestdrop five-prefix probabilities retained,nonwinner prediction binaries removed afterQA. CB30baseline256715(FP87/FN42),dropmerchant258130(+1415),drophour257535(+820),droppersonal_sum_24h257465(+750);allotherdropsnegative. XGB30/local260755/public150945 unchanged,no auto combineddeletion/test/prediction/Kaggle/push.
