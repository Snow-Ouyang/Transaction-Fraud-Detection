# CatBoost交互实验结论

完整2×2×2因子设计，8配置，21次新增拟合。1000树、LR.05、L2=30、seed7406和前推校准规则固定。当前40项基线保留；不改XGBoost。

基线平均3557.75/万笔；最佳已测试baseline，40项，均值3557.75，增量+0.00，总分增量+0，0/3窗改善。

|深度|category|全局频率20项|输入数|平均/万笔|增量/万笔|总分增量|提分窗|
|---:|---|---|---:|---:|---:|---:|---:|
|8|False|False|40|3509.36|-48.39|-1475|0/3|
|8|False|True|60|3507.08|-50.67|-2200|0/3|
|8|True|False|41|-11196.53|-14754.28|-646800|0/3|
|8|True|True|61|3455.37|-102.39|-5175|0/3|
|10|False|False|40|3557.75|+0.00|+0|0/3|
|10|False|True|60|3511.72|-46.03|-2175|0/3|
|10|True|False|41|-12196.67|-15754.42|-835575|0/3|
|10|True|True|61|3467.77|-89.98|-4290|0/3|

## 条件效应

|比较|条件|平均变化/万笔|
|---|---|---:|
|category_addition|{"depth": 8, "frequency_enabled": false}|-14705.89|
|category_addition|{"depth": 8, "frequency_enabled": true}|-51.71|
|frequency_addition|{"depth": 8, "category_enabled": false}|-2.29|
|frequency_addition|{"depth": 8, "category_enabled": true}|+14651.89|
|category_x_frequency|{"depth": 8}|+14654.18|
|category_addition|{"depth": 10, "frequency_enabled": false}|-15754.42|
|category_addition|{"depth": 10, "frequency_enabled": true}|-43.95|
|frequency_addition|{"depth": 10, "category_enabled": false}|-46.03|
|frequency_addition|{"depth": 10, "category_enabled": true}|+15664.44|
|category_x_frequency|{"depth": 10}|+15710.48|
|depth8_minus_depth10|{"category_enabled": false, "frequency_enabled": false}|-48.39|
|depth8_minus_depth10|{"category_enabled": false, "frequency_enabled": true}|-4.64|
|depth8_minus_depth10|{"category_enabled": true, "frequency_enabled": false}|+1000.14|
|depth8_minus_depth10|{"category_enabled": true, "frequency_enabled": true}|-12.41|
|depth_x_category_x_frequency|{}|-1056.30|

差异中的差异仅用于描述条件依赖，不是因果或统计显著性结论；不能从单项收益相加推断联合收益。完整逐窗变化见results.json/interaction_effects.json。六月仅锁定后复用诊断，开发反复被观察，公开/隐藏分数未知。无官方test读取、新提交、融合或其他调参；未封存原生权重。
