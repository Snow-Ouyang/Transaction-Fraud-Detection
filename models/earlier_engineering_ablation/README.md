# Earlier engineering ablation

以当前CB41/XGB40为固定基线，检验更早两轮特征工程在新增背景存在时的条件贡献。第一轮当前保留CB7/XGB5项，第二轮各10项；不恢复历史已删除项。逐项删除、各轮整组删除、两轮联合删除，CB20/XGB18分支，共114次拟合。

6个ProcessPoolExecutor进程，每模型维持4线程；初始化仅保留当前输入及ID/时间/标签以降低内存副本。超参数、随机种子、三组前推窗口、fit-only词表、此前校准期选阈值均不变。保留最新15项背景和此前删除全局频率的改动。旧结果与注册表不覆盖。

协议protocol.json，冻结来源manifest.json，进度progress.json；最终RESULTS.md/FINDINGS.md及selected_models.json。所有分支完成后统一汇总，QA复核逐笔概率、阈值、score和模型参数。实践持平容差沿用均值±5/每窗±10分每万笔，不能机械合并单删集合。没有新调参、类别加权、官方test读取、提交、封存或Git push。

运行命令：`C:/ProgramData/anaconda3/python.exe models/earlier_engineering_ablation/run_ablation.py`；完成后运行同目录summarize_findings.py（仅汇总）。断点恢复复用成功折，不重复训练。用户要求避免反复查看进度，完成前不读中间分数。
