# 未用变量的条件交叉

feature_builder.py定义6组24项，无标签、7日严格过去且同秒排除；合成cold/tie/boundary/prefix/whitelist审计已通过。训练全历史抽样审计由construct执行。人口年龄段25/40/55/70固定边界；人口规模2500/50000/250000固定边界，不用全样本分位点。peer金额向已有全局类别基准按固定alpha20收缩；原始身份和DOB不直接进模型。

run_cross.py等待现有category_frequency_depth QA后冻结CB新基线，XGB保持当前40。6组单加+全部联合，每模型7分支，共42拟合，参数/验证/阈值固定，6进程。新增量在完成后统一读取，锁定后六月诊断不重选；后续是否组消融见next_stage.json。无test读取/提交/push/封存。

模型选择/来源protocol.json与manifest.json，特征QA qa/features.json、执行feature_build.log/execution.log、最终FINDINGS.md/RESULTS.md/results.json/selected_models.json。由models/autonomous_iteration/run_pipeline.py顺序执行，不重复启动。
