# 自主特征迭代：统一验收

已设计的10批全部完成。原计划为8–9小时预算，实际最后训练在约7小时后提前完成；本次检查时剩余派发时间不足90分钟，且后续三类扩展均无达标增益，因此结束已设计探索，没有凑时长或重跑旧候选。

**29项260385 → 30项260755，累计本地增益+370。** 唯一选入 `bc3_category_past_share_transition_context_z`：个人类别占比相对过去30日同一类别转移背景的收缩标准化偏离，三个共同未来时期增益[140,180,50]；FP253→239，FN12→10。

累计358个新候选，39项初始高相关/质量筛除，319项独立初次单加；加入赢家后5项因与新输入高相关再排除，20项重新单加。合计339个候选比较、1695次拟合、11个完整轮。基线复用折不计新拟合。

|阶段|批次|设计|通过初筛|拟合|首轮最高增益|选入|
|---|---:|---:|---:|---:|---:|---|
|xgb29_behavior_campaign|1|32|27|135|+35|无|
|xgb29_behavior_campaign|2|36|36|180|+140|无|
|xgb29_behavior_campaign|3|40|26|230|+370|bc3_category_past_share_transition_context_z|
|xgb29_behavior_campaign|4|32|32|160|-75|无|
|xgb29_behavior_campaign|5|36|36|180|-280|无|
|xgb29_behavior_campaign|6|32|32|160|+0|无|
|xgb_transition_continuation|1|42|42|210|-265|无|
|xgb_transition_continuation|2|24|4|20|-390|无|
|xgb_cyclic_continuation|1|48|48|240|-225|无|
|xgb_spatial_continuation|1|36|36|180|-115|无|

有效线索是个人类别行为的转移条件异常；一般指标再标准化、异常持续/共变、直接转移概率、条件金额、循环时间习惯与多地点空间熟悉度在本次已测组合下未再达到200门槛，不能泛化为这些信息永久无用。

参数始终depth5/800/LR.05/lambda10/child1/seed7406、未加权、6进程×4线程。新特征先进行独立参考、真实点、同秒重排/排除、成熟前缀、标签白名单QA，再以全训练Pearson/Spearman绝对值及分类eta>=.95筛除。每次仅选最高增益>=200项并复测全部剩余合格项，无机械联合。四个目录最终审计均通过，全部1695成功拟合概率/ID/schema/native参数/hash复核，完整轮阈值和指标重算，统一验收再次核对全部冻结来源哈希。

初始transition标量参考空mask布尔类型与新延续preflight来源文件名问题均在0拟合时修复，旧源码/manifest/日志保留，无重训成功折。低两两相关不等于独立信息；近乎共线的条件z变体出现分数差，存在数值切分及反复筛选敏感性。

**本地开发月份、阈值已反复用于选择，不是独立盲测或网站成绩。** 新30项不是公开150005分的旧35项模型，后者仍为公开champion。未生成新预测、未读取official test、未上传/查询Kaggle，未push/调参/加权/封存权重。

最终模型定义见本目录selected_model.json；各阶段FINAL.md与rounds保存完整指标，源目录另见models/xgb_transition_continuation、models/xgb_cyclic_continuation、models/xgb_spatial_continuation。
