# 最终提交与复现

| 用户报告的公开分 | 提交文件 | 用途 |
|---:|---|---|
| **158,745** | [submission_trajectory_cost_ready.csv](submission_trajectory_cost_ready.csv) | 当前最佳 |
| 158,725 | [submission_full_ready.csv](submission_full_ready.csv) | 主事件包络对照 |
| 158,465 | [submission_structural36_ready.csv](submission_structural36_ready.csv) | 36 项稳健备份 |
| **158,750** | [backup/submission_bagged36_rules_ready.csv](backup/submission_bagged36_rules_ready.csv) | 当前最佳：bagging 概率 + 原规则链，与 158,745 差 9 行 |
| 158,580 | [backup/submission_bagged36_ready.csv](backup/submission_bagged36_ready.csv) | 第二份最终提交候选：36 项模型 3 次 80% 子样本 bagging，无人工规则，季度 OOF 528,365（单模型 527,715），见 [backup/README.md](backup/README.md) |

## 正式选定的两份最终提交（2026-11-27）

| 顺序 | 公开分 | 文件 | 理由 |
|---|---:|---|---|
| 最终 1 | **158,750** | [backup/submission_bagged36_rules_ready.csv](backup/submission_bagged36_rules_ready.csv) | 公开最高；36 项模型 3 次 80% 子样本 bagging 的概率 + 原规则链（规则函数和分支未改） |
| 最终 2 | 158,745 | [submission_trajectory_cost_ready.csv](submission_trajectory_cost_ready.csv) | 与最终 1 仅差 9 行，集中在 4 笔"单笔小额开头、隔 ≥22h 才有后续"的事件起点；若这些在隐藏集为真欺诈，最终 2 胜出 |

Kaggle 按两份中隐藏 70% 更好的一份计分。截止 2026-12-08 上午 8 点前须在 Kaggle 手动勾选这两份。纯模型 bagging（158,580）保留为记录，不作最终提交：公开结果显示规则撤销基本正确，它的对冲价值低于最终 2。

## 公开分数演进

| 公开分 | 本步改动 | 目录和脚本 |
|---:|---|---|
| 151,190 | 严格历史的两阶段 XGBoost，32 项输入，包含自身风险强度和距今时间，第二阶段 L2=5。 | `models/sequence32_parameters/`，`scripts/predict_sequence32_lambda5.py`，本地 `outputs/submission_sequence32_lambda5_20261107/` |
| 158,295 | 改用 44 项 HGB。双向类别密度定位正常交易的类别时段，个人事件距离、持续时间和窗口内金额等描述欺诈集中爆发。 | 本地 `outputs/submission_structural_episode_20261110/code/`，`load.py → dens.py → burst.py → feats.py → feats2.py → cv.py` |
| 158,465 | 去掉 8 项时段外交易邻近特征，保留 36 项，阈值 0.01。 | [structural_model/pipeline.py](../structural_model/pipeline.py)，历史版本由上述 `code/fit36.py` 生成 |
| 158,630 | 同人同日混合标记时，最高概率 ≥0.50 则补齐。仅一笔有标记且日最高概率 <0.10 时撤销。 | [day_consistency36_20261113/evaluate_exports.py](../models/day_consistency36_20261113/evaluate_exports.py) |
| 158,655 | 用唯一的双日高置信锚点定位主事件，撤销过远和不相容边缘的标记，同时以日内平均 log-odds 补标。 | [episode_day_followup_20261113/run.py](../models/episode_day_followup_20261113/run.py) |
| 158,660 | 对主事件边缘的弱标记比较两套同类金额参照。金额更像其他人的近邻正常交易时撤销。 | [dual_amount_20261113/experiment.py](../models/dual_amount_20261113/experiment.py)，复用 [episode_routine_edge_20261113/run.py](../models/episode_routine_edge_20261113/run.py) 的加载逻辑 |
| 158,725 | 在唯一双日主事件成立时，完整撤销两日外的原阳性。本地共撤销 49 笔。 | [main_episode_envelope_20261113/experiment.py](../models/main_episode_envelope_20261113/experiment.py) |
| 158,745 | 枚举零至三个自然日的同人候选事件。剔除后正常轨迹的类别及 AM/PM 跨日单调。以 36 项 log-odds 给可行区间加权，再按边际概率 ≥1/31 标记，相对 158,725 新增 4 笔、撤销 17 笔。 | [one_hour_research_20261113](../models/one_hour_research_20261113/PLAN.md)，`prepare.py → evaluate_envelope.py`（调用 `envelope.py`）`→ export.py` |

`episode_routine_edge_20261113/run.py` 的独立候选和 `adjacent_ties_20261113/experiment.py` 是保留的旁支。公开分来自用户报告。[记录与证据](../docs/LEADERBOARD.md)

## 从原始 CSV 拟合并核对

在仓库根目录运行。验证环境为 Python 3.13.5。

```powershell
git lfs pull
python -m pip install numpy==2.1.3 pandas==2.2.3 scikit-learn==1.6.1 scipy==1.15.3 pyarrow==22.0.0
python -B final/structural_probabilities.py --out .repro-probabilities
python -B final/reproduce.py --work .repro-refitted --refitted-probabilities .repro-probabilities
```

`structural_probabilities.py` 直接调用原样保留的 `structural_model/pipeline.py` 的加载、36 项特征和模型函数，输出全训练集拟合的测试概率和六个季度留一的 OOF 概率。原入口 `pipeline.py` 输出阈值后的 CSV。重训回放使用历史选定的同日联合、事件边缘及日内聚合、双金额边缘、主事件完整撤销和轨迹成本规则，直接调用原规则函数。历史实验入口还断言旧 OOF 分数，所以重训回放使用固定分支，以便统计重训导致的标签变化。输出在 `.repro-refitted/`，核对数据见 `verification.json`。

本次实跑完成了 1 次全量拟合和 6 次季度拟合。用 `pipeline.py` 直接运行与概率导出入口的 0.01 阈值决策逐 ID 一致。重训后的 36 项提交与原 158,465 文件差 80 行（新增 42、撤销 38）。原规则跑完后，最终文件与 158,745 文件差 **9 行**（新增 3、撤销 6）。差异从重新拟合的概率开始，历史训练与本次拟合的概率差异根因尚未确定。 [重训核对](verification_refitted.json)

## 用历史概率精确回放公开提交

```powershell
python -B final/reproduce.py --work .repro-historical
```

此命令从原始 CSV 重建按 ID 对齐的事件键，并读取 [历史概率导出](probability_exports/README.md)。按顺序运行 `evaluate_exports.py → episode_day_followup/run.py → dual_amount/experiment.py → main_episode_envelope/experiment.py → one_hour_research/prepare.py → evaluate_envelope.py → export.py`。工作目录必须尚不存在。中间文件和最终结果写入该目录，保护原提交。已对比 469,843 个唯一 ID，158,725 和 158,745 均为零差异。158,745 的 SHA256 也与原文件相同。[历史概率回放验证](verification_historical.json)
