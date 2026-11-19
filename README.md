# Transaction Fraud Detection

当前最佳公开榜得分为 **158,745**。提交文件、方法演进及复现命令见 [final/](final/README.md)，36 项梯度提升树基线见 [structural_model/](structural_model/README.md)。

正常交易随类别时段轮换。36 项模型利用双向类别密度和个人交易行为识别离开正常时段的活动，后处理利用同一人在观测期内通常只出现一次、持续约 48 小时内的欺诈事件。最终规则枚举零至三个自然日内的候选事件，要求剔除事件后同一人的正常交易在类别顺序与 AM/PM 上跨日单调，再以模型概率和比赛成本决定标记。48 小时是数据中观察到的规律，最终枚举使用自然日约束。

- [公开分数及证据](docs/LEADERBOARD.md)
- [历史研究日志](docs/HISTORY.md)
- [原 36 项模型](structural_model/pipeline.py)

原始训练和测试 CSV 使用 Git LFS。克隆后运行 `git lfs pull` 获取完整数据。
