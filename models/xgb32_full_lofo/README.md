# 32项精简版本完整单删

起点为已删除amount_to_past_mean/weekday/count_1h的32项模型，本地score260415。完整复用验证此前5prefix基线；全部32项各独立再删一次得到31项，共160新拟合。固定depth5/800/LR.05/lambda10/child1/seed7406、未加权、6进程×4线程，原严格前推阈值/共同未来三块不变。原始35项公开150005不变；当前32项没有公开结果。

按loss=260415-drop_score升序，负值删后提分；记录FP/FN/逐期变化及辅助指标。仅完整一轮单删，不联合/自动迭代/预测/提交/查分/push/HPO/权重封存。旧计划三项单删从未启动，被本授权替代；旧三个预测任务仍暂停。

run_lofo.py session62740，progress/execution_context；成功折保存，锁防重复。用户要求本轮直接等待全部结束再汇总，因此当前turn等待，无新增定时任务。最终FINDINGS/results/ranking.csv/qa/completion；audit_completion.py只读复算32阈值/指标及160fit哈希。条件贡献小只是噪音/冗余线索，不是噪音证明或独立泛化，不机械合并删除。
