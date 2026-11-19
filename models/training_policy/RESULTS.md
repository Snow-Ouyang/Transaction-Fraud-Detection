# 阈值历史与训练覆盖：固定40/40输入

两个阈值来源×两种训练覆盖，三组原开发窗口；14个新增拟合，复用其余概率。3个月阈值来自逐月前推OOF，不含各自模型见过标签的预测。每个开发窗的refit只纳入该窗之前的标签，测试阈值迁移。

|模型|训练方式|阈值月份|平均/万笔|增量/万笔|总分增量|提分窗|
|---|---|---|---:|---:|---:|---:|
|catboost|leave_calibration_out|latest_month|3557.75|+0.00|+0|0/3|
|catboost|refit_through_calibration|latest_month|3557.52|-0.23|+135|2/3|
|catboost|leave_calibration_out|pooled_forward_oof_3months|3548.45|-9.30|-335|1/3|
|catboost|refit_through_calibration|pooled_forward_oof_3months|3525.67|-32.08|-1200|0/3|
|xgboost|leave_calibration_out|latest_month|3567.45|+0.00|+0|0/3|
|xgboost|refit_through_calibration|latest_month|3562.56|-4.90|-300|1/3|
|xgboost|leave_calibration_out|pooled_forward_oof_3months|3561.27|-6.18|-410|1/3|
|xgboost|refit_through_calibration|pooled_forward_oof_3months|3562.11|-5.34|-340|1/3|

selection_lock.json同时记录总体最优和全标签重训方式下最佳阈值。用户要求的全标签最终模型会按后者生成；若总体最优仍留出校准期，应明确报告，不能称全标签必然更好。最终6月/4–6月OOF不参与开发策略选择；原旧方案两份预测保留。

开发窗口反复使用，不是独立验证；本实验仍是严格前推，没有复刻队友未来月份参与较早块训练的CV。参数和特征不变，无提交或push。
