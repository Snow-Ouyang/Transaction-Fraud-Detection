# 第三档原料×当前35项行为背景

见[设计与旧公式对比](DESIGN.md)。40项独立单加/首轮200fits，之后最高正收益逐项加入，只复测当轮剩余正收益项。固定35项原参数及前推评价，基线260195精确复现。6进程×4线程，列缓存mmap，成功折可恢复。

执行run_iteration.py，session4842，execution_context/state/progress/heartbeat记录状态；feature_manifest和qa/features为特征QA，最终FINAL/selected_model/qa/completion记录。自动跟进xgboost每30分钟检查、无变化保持安静，完成后删除。4小时软派发上限读plan，不恢复旧暂停实验、不重复controller。未读取official test、预测、提交查分、push或封存权重。

## Continue peer-behavior until local convergence authorized (2026-10-25)

Latest user explicitly requests ongoing progress monitoring and iteration until no score improvement. Supersedes only the original4h soft dispatch cap in xgb_peer_behavior. Do not edit frozen plan/source or interrupt active session4842. Current40-candidate positive-only loop continues as designed; no extra batch/HPO. If original controller first finishes SOFT_TIME_BUDGET, confirm lock/process ended then run resume_until_convergence.py, which preserves prior budget-stop artifacts and all successful fits, verifies frozen hashes, and overrides dispatch clock only. continuation_authorization.json is explicit scope. If it converges normally, do NOT run recovery. Automation xgboost must continue until all rounds QA complete and local pool has no positive candidate, then final report/delete. Cannot claim global optimum or public improvement. No new officialtest/prediction/upload/readscore/push.
