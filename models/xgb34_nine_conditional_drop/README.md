# 固定删除amount_to_past_mean后的指定九项单删

基线34项score260200，复用并精确验证此前5个prefix拟合。仅测试hour_sin、gap_recent_activity_scale、global_state_share_1d、weekday、merchant_speed_kmh、personal_amt_z、logamt_vs_global_category_7d、count_1h、home_merchant_km，各独立再删一项得33项，9×5=45新拟合。6进程×4线程，原depth5/800/LR.05/lambda10/child1、seed7406、未加权及前推阈值/共同未来三块保持。

loss=260200-drop_score升序，负数表示提分；记录逐期loss和FP/FN变化；不测试其他列、不累积或自动联合删除、不自动推进更多迭代。来源/列缓存共享，成功折保存概率/schema/native参数哈希，无原生权重。

run_drop.py session82403，progress/execution_context记录；pipeline.lock防重复。最终FINDINGS/results/ranking.csv/qa/completion；audit_completion.py只读复算九项阈值指标和45fit哈希。旧实验保持完成/暂停状态。低loss仅条件贡献线索，不证明噪音或独立泛化；公开35项150005不变，无预测/officialtest/提交查分/push/HPO/权重封存。
