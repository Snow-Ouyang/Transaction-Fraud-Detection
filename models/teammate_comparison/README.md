# 当前40项模型与队友模型：原样复现与对照

用户明确授权原样跑队友最终模型并与当前两模型详细比较。本次授权取代此前“不要复刻队友”的限制，仅限本实验；Kaggle上传/读取仍需单独明确要求，不自动提交或push，不封存原生权重，不改原模型或历史文件。

## 版本与原样范围

GitHub连接器已核对ziang分支最终fraud_detection_final.ipynb的blob仍为dfa5b7e27e637c13fbdb6404ffba0d0f5499795e，与审阅提交b7861562d167e752a25d7728740ce6c1a4bdbc7a一致。本目录source/保存精确Git blob；旧审阅副本多一个结尾换行，code cells一致，旧文件不覆盖。

replay_notebook.py按序原样执行全部代码单元，未改源码、50项特征、seed42、800树/depth8/LR.05、thread_count=-1、六个三月块CV、原best_threshold或全标签最终拟合。工作目录native/中的原relative data路径用同卷硬链接指向原始CSV（只读使用），原输出留在native/outputs/。只在单元执行后记录cache/OOF/参数/概率/日志；native/executed.ipynb保留实际输出。原同秒按行处理和阈值tie问题保留并单独审计，不静默修正。

本地Python3.13.5/CatBoost1.2.8/NumPy2.1.3/Pandas2.2.3。原NotebookPython3.10.19、未锁依赖，故只能保证原样代码与参数，不能保证跨环境逐位重现原OOF492410，更不能把生成的CSV直接赋予用户报告public149210。

## 三种对照

|对照|队友|我们CB40 / XGB40|新增拟合|
|---|---|---|---:|
|原样Notebook|六块OOF+全标签最终预测|已有结果独立列示|7|
|同一向前fit/cal/dev|原50项和参数，3窗口|现有相同窗口的概率直接复用|3|
|同一六块OOF|原样OOF复用|固定各自40输入/原参数，6折各自排除验证行|12|

合计22新增拟合，当前六份自有向前拟合不重训。队友原样与向前模型保留thread_count=-1并顺序运行；之后自有六块对照6进程×4线程，避免与原样模型争抢CPU。每个成功折有result和紧凑概率，断点恢复不重复自有/向前已完成折。字节原样Notebook的CV是一个原单元，不对其循环打补丁。

同六块比较的三个模型使用同一个原阈值算法和全部相同OOF行；另用tie-safe规则审计实际utility。它用未来月份标签训练较早块，并在同一OOF上选择/评估阈值，不应当成无偏未来验证。向前比较的三个模型使用完全相同fit/cal/dev ID与原tie-safe前期阈值，队友50项特征/同秒语义仍保留。两个方向可区分验证口径对排名的影响，但不能一次性因果分离特征/参数/历史定义。开发窗口反复使用，仍非新盲测。

## 输出

主结果REPORT.md/comparison_results.json，特征/参数FEATURE_COMPARISON.md，每折TP/FP/FN/TN、score/万笔、precision/recall/F1/FPR、AP(PR-AUC)、ROC-AUC、logloss、Brier、阈值均记录。等窗口平均、pooled和public分开；官方test无标签，不报告其真实FPR/recall/score。原样生成CSV保留为未提交候选，额外按Dummy顺序格式化但不改原输出。运行时不读中间分数，完成后统一汇总。

protocol.json/manifest.json冻结来源，qa/preflight.json通过；progress.json/execution.log记录执行阶段。原样完成native/qa.json；全部完成qa/verification.json和REPORT.md。不新调参、换特征、上传或push。


队友复现启动时WinError5拒绝建立CSV硬链接，发生在任何模型拟合前。保留冻结原runner/protocol及失败日志；新增replay_paths.py在原配置单元后仅覆盖DATA_DIR/OUT_DIR，原算法单元代码不变，resume_comparison.py调用原互换验证/汇总函数。qa/runtime_path_repair.json冻结恢复来源；最新session75077，不重复启动。没有改变模型/参数/特征/原同秒或阈值语义，也没有重训成功部分。


队友原样7拟合已全部完成（6块OOF+全标签），结束元数据检查因CatBoost1.2.8在构造时规范化移除thread_count=-1而失败；已用finalize_native.py从保存的executed.ipynb/OOF/原CSV/原生参数恢复QA，原输出和紧凑概率逐值匹配，原构造调用明确传-1，非训练参数更改。原7拟合没有重跑，失败日志保留。实际pooledOOF492070，比Notebook保存492410低340，阈值约.0198，原扫描效用与实际阈值效用一致；跨依赖/硬件差异待完整对照，不能将CSV赋予public149210。现在仅用resume_after_native.py继续余3个队友向前拟合和12个本方6块对照；不要调用旧硬链接/元数据失败入口。最终报告仍待剩余15拟合和QA完成。


队友原样7拟合与3向前拟合均已完成；我们的12个6块对照在Windows spawn时因同名run_comparison导入到capacity_comparison脚本而中断，未开始成功自有拟合。冻结源未改，新增resume_block_comparison.py按绝对路径/唯一模块名加载主引擎并用于子进程，最新session32671。保留此前10次拟合不重训；只继续剩余12次，6进程×4线程。恢复日志block_resume.log及qa/spawn_recovery.json，勿用旧入口重启原样7拟合。

全部完成：22/22拟合与QA通过。以FINDINGS.md、REPORT.md、PARAMETER_COMPARISON.md为最终结论，不重复启动恢复入口。
