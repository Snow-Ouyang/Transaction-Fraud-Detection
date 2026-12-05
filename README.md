# Transaction Fraud Detection

当前最佳公开榜得分为 **158,750**（Team_10，公开榜第一）。正式选定的两份最终提交：

| | 公开分 | 文件 | 说明 |
|---|---:|---|---|
| 最终 1 | **158,750** | [final/backup/submission_bagged36_rules_ready.csv](final/backup/submission_bagged36_rules_ready.csv) | 36 项模型 3 次 80% 子样本 bagging 的概率 + 原规则链 |
| 最终 2 | 158,745 | [final/submission_trajectory_cost_ready.csv](final/submission_trajectory_cost_ready.csv) | 单模型概率 + 同一规则链；与最终 1 仅差 9 行，作为对冲 |

提交文件、方法演进及复现命令见 [final/](final/README.md)，bagging 模型见 [final/backup/](final/backup/README.md)，36 项梯度提升树基线见 [structural_model/](structural_model/README.md)。

## 方法一段话

正常交易随类别时段轮换（先上午后下午，类别按两段字母序依次出现），欺诈则均匀分布，84% 的欺诈落在其类别的正常时段之外。欺诈以个人事件出现：同一人在观测期内只有一次，持续约 48 小时内。36 项模型（sklearn HistGradientBoosting）利用双向类别密度、欺诈事件特征和个人交易行为识别欺诈；bagging 三次子样本拟合使边界交易更稳定。后处理规则枚举零至三个自然日内的候选事件，要求剔除事件后同一人的正常交易在类别顺序与 AM/PM 上跨日单调，再以模型概率和比赛成本（50·TP − 100·FN − 5·FP）决定标记。

## 演示材料

[presentation/](presentation/STORYLINE.md)：9 张图表（`make_figures.py` 可从原始数据重新生成）和按 15 分钟组织的故事线、证据与数字出处。幻灯片与讲解由团队自行制作。

## 其他

- [公开分数及证据](docs/LEADERBOARD.md)
- [历史研究日志](docs/HISTORY.md)
- [原 36 项模型](structural_model/pipeline.py)

原始训练和测试 CSV 使用 Git LFS。克隆后运行 `git lfs pull` 获取完整数据。
