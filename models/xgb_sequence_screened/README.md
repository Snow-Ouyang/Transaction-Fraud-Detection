# 先筛相关性，再测试个人序列增量

见[设计、16项机制及相关性门槛](DESIGN.md)。numeric absPearson/Spearman>=.95或categorical eta>=.95即不训练，完整correlation_screen.json留证。原35项基线/参数/前推评价不变，只有筛选通过者做单加与正收益迭代，有限候选至局部收敛。

入口run_pipeline.py：等待既有feature session56538，不重构重复；controller session18290，先完成特征QA和相关性gate再训练与postrun审核。execution_context/progress/state记录状态，尚无state表示筛选未完成。最终FINAL/selected_model/qa/post_run_audit。无official test/预测/提交/查分/push/HPO/权重封存。
