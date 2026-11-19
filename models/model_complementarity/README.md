# Prediction differences only

用户最新要求：先不要探索融合，只看两个模型的预测差异。

当前入口为 `prediction_differences.py`，随后执行 `describe_cases.py`。固定自身生产XGB30与队友精简46项CatBoost，补齐队友五个严格前推节点；XGB五个节点直接复用。两模型各自用更早预测选阈值，在共同2024Q4、2025Q1、2025Q2上比较错误重叠、分歧及逐笔概率。

`run_analysis.py`、`protocol.json`及原manifest保留初始方案记录与拟合辅助函数。其融合分析和主入口已被 `scope_override.json` 取消，不要执行旧主入口。首次控制器及其子进程已退出，无成功拟合可复用；新入口只运行五个必要的预测拟合，不执行融合。

完成结果：`PREDICTION_DIFFERENCES.md`、`prediction_differences.json`、`disagreements.csv`、`case_profiles.json`；验收：`qa/differences_audit.json`与`qa/case_profiles.json`。成功拟合有检查点，不重复训练。

`compare_saved_submissions.py`另比较现有XGB30和队友46的提交CSV；结果在`saved_submission_differences.json`及`saved_submission_disagreements.csv`。历史CSV哈希与ID顺序均复核；只比较既有预测，没有读取原始official test、生成新预测或运行融合。此处无真实标签，且两生产方案的阈值流程不同，与同口径本地诊断分开解释。

这些是被反复选择的本地研发时期，不是独立盲测。队友同秒先前行历史语义不改；官方test、提交、公开查分、旧暂停消融均不涉及。未保存原生模型权重。
