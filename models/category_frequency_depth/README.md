# CatBoost深度×category×全局频率交互

用户明确选择这一项实验；不启动融合或其他训练。固定当前CatBoost40基线，完整2×2×2因子设计：

|因素|取值|
|---|---|
|depth|8 / 10|
|原始category|不加入 / 作为分类输入加入|
|20项全局频率|不加入 / 原定义整组加入|

共8配置，输入分别40/41/60/61项。depth10且category/频率皆关的当前基线（平均3557.75/万笔，已知public135310）复用，新增7配置×3窗口=21拟合。1000树、LR.05、L2=30、seed7406、Plain/has_time/SkipTest、未加权loss和其余参数固定。6进程，每模型4线程。分类适配仅从fit行建立，category开启时按原适配分类，不进行全体目标编码。频率使用已有严格过去float32缓存，保留全部既有派生项，不重构特征。XGBoost与历史实验不变。

主排序原三个开发窗等权平均score/万笔，另记pooled总分。阈值只在各窗之前校准期用同概率成组的score最大值选定。同均值优先浅层、较少输入、run_id。全部拟合结束后统一读取结果；开发排序锁定后只对均值/总分候选和基线读取六月复用诊断，不据此重选。

除8组排名外，interaction_effects.json输出同深度/频率条件下category增量、同深度/category条件下频率增量，以及category×频率的差异中的差异、深度交互，含逐窗值。用于描述组合依赖，不是因果或统计显著性检验。不能机械相加单因素增益推断联合收益。

protocol.json/manifest.json已冻结，qa/preflight.json通过。进度progress.json，执行execution.log；最终RESULTS.md/FINDINGS.md/results.json、selected_models.json、interaction_effects.json与qa/verification.json。成功折断点复用，不重复启动。原精确浮点QA问题在本轮使用绝对1e-9容差，整数score/阈值/参数保持精确。

不读官方test，不生成/上传提交，不push、不新增原生模型封存，不改训练策略；开发和六月反复观察，不是独立验证。本轮不自动覆盖已有模型候选注册表。
