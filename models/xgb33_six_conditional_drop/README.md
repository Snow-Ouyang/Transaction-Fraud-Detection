# 固定删除金额比与weekday后的指定六项单删

33项基线260415，固定删除amount_to_past_mean、weekday；由前一轮5个prefix拟合复用并精确验证。仅测试home_merchant_km、count_1h、personal_amt_z、global_state_share_1d、gap_recent_activity_scale、hour_sin，各独立再删一项得到32项，共6×5=30新拟合。6进程×4线程；原depth5/800/LR.05/lambda10/child1、seed7406、未加权及前推阈值/共同未来三块不变。

loss=260415-drop_score升序，负数表示删后提分；记录逐期loss/FP/FN变化与其他指标。仅当前指定6项，不测merchant_speed_kmh或其他列，不合并，不自动继续下一轮。输入以protocol.features有序33项为准，evaluation字符串继承原35项源政策描述，实际模型输入并非原35项。

run_drop.py session44320，progress/execution_context状态；成功折复用，锁防重复，列mmap。完成FINDINGS/results/ranking.csv/qa/completion；audit_completion.py只读复核全部30fit和6阈值/指标。public35=150005仍为公开已测champion，此基线/后续候选没有网站分。不新增预测/officialtest/提交查分/push/HPO/类别权重/原生权重封存，不恢复旧暂停任务。
