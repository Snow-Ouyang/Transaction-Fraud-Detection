# 当前公开最佳35项完整LOFO

固定35项(public150005/local260195)、depth5/800/LR.05/lambda10/child1/unweighted/seed7406。每项独立删除一次，得到35个34输入候选；5prefix拟合各自前推阈值，共175候选拟合，精确复用两已测删除分支10fit，新增165fit。另基线5fit复用且score精确重现。6进程×4线程，列缓存共享，成功折验证并复用。

按score_loss=baseline-drop_score升序排序；负数删后提分，正数为损失。输出逐期loss、FP/FN变化、AP/AUC/logloss及时间。小loss只是当前组合中的噪音/冗余线索，不等于变量无信息，不机械合并单删。辅助指标不作隐性否决。所有历史窗口反复选择，非独立泛化证据。

run_lofo.py session37541；progress/execution_context记录，pipeline.lock防重复。完成后FINDINGS/results/ranking.csv/qa/completion；audit_completion.py只读复算全35阈值指标与175fit哈希。不自动换模型/加删组合/预测/Kaggle查分提交/push/HPO/权重封存。旧三预测任务41229已按新方向暂停在最终fit之前；本地缓存对照保留，不恢复。
