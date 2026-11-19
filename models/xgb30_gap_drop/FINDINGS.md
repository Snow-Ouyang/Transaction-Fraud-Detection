# Single-drop ranking

Baseline inputs: 30; score 260415. Loss=baseline minus drop score; negative improves. Fixed parameters and strict-forward evaluation.

|Rank|Removed|Loss|Score|Period losses|FP delta|FN delta|
|---:|---|---:|---:|---|---:|---:|
|1|gap_recent_activity_scale|+215|260200|[10, 190, 15]|+13|+1|

FP/FN变化=删后−基线。这里只是当前组合的条件贡献/冗余线索，不证明噪音或全局最精简，不机械合并删除。历史月份反复选择，本地结果非网站成绩，公开35项150005保持。未测试其他变量、自动新增组合或预测/提交/查分/push/HPO/权重封存。
