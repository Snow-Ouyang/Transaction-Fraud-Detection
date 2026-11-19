# XGBoost34 固定参数单删

固定精简34项，depth5/800树/LR.05/lambda10/child1，未加权。34个独立单删，每个5个严格前推prefix模型，共170新拟合。复用完整基线255225。

沿用共同2024Q4/2025Q1/2025Q2评价，各时间块阈值由之前的前推预测选择；不是双向六块OOF。pooled官方score主排序，逐块和其他指标辅助。6进程，每模型4线程；列缓存mmap共享，不复制大缓存、不保存原生权重。每成功折保留紧凑概率、schema、参数、哈希、时间以便恢复。全部完成后统一读取分数，不机械合并单删赢家。

这些月份已被反复查看，本地选择增益不是独立泛化证据。无调参、加变量、official test读取、预测或提交、查分、push。progress.json/execution_context.json记录状态，最终FINDINGS.md/results.json/selected_model.json/qa/completion.json记录结论。
