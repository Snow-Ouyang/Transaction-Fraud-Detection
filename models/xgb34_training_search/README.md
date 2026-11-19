# 固定精简XGBoost34：训练/校准方式与参数对照

基准明确为用户指定的精简34项（public145080，本地原六块OOF485910），不是公开最佳41项。深度5/1200树/LR.03/lambda10/child1，seed7406，原类别词表fit-only和标签无关历史列保持。官方test不读取，不加删变量，不恢复单删，不做CatBoost。

先固定参数比较5种流程：最近1月校准且不纳入最终fit、冻结该阈值后纳入校准月重训、分块OOF阈值+全历史fit、严格前推OOF阈值+全历史fit、6折分层随机OOF阈值+全历史fit。OOF是阈值估计/验证方式，不是最终模型融合；不预设六块最好。

共同外层评估为2024Q4、2025Q1、2025Q2。每次仅用该块之前已知标签训练/选阈值，三种全历史fit的OOF方案共享同一个最终模型概率，隔离阈值来源；留出月与refit另外检验实际训练范围变化。历史分块在可用过去只有3/4/5个三月块，不能伪称每次都原六块；全18月生产时才有6块。严格前推校准不含最早无训练前史的一块。

按相同外层实际pooled官方score选流程，再该流程测试8个预声明参数对照：depth4、depth6、lambda30、child5、行列采样各.8、LR.05/800树、正类权重3、正类权重10；其余参数不动。每配置自己重选此前数据阈值，原score评价不加权、不固定旧概率阈值。原基准保留，辅助指标不作隐性否决。

阶段1共35唯一fit，其中原精简6块的最后一折可复用，新增34。前推prefix与分块重复训练集/目标集自动去重；阶段2按选中方法需要3/5/6/13/21模型每配置，上限168追加，总<=202新fit。6进程×4线程，成功结果可恢复，记录fit/predict/整折、schema、native参数/概率hash，预建目录。共享34列mmap，新增月份与随机fold映射约7MB，无重复大缓存或原生权重。

共同外层月份已在历史实验中被多次查看，固定特征也来自之前选择，所以不是新盲测或完整嵌套无偏估计。外层用于本轮方法/参数选择，本地优势不保证public/private。全部结果与QA完成后统一读分数，不频繁查中间。无official test预测、Kaggle上传查分、push、额外搜索或自动扩量。

方法依据：[时间顺序验证](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.TimeSeriesSplit.html)与[模型选择偏差](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)。这里保留反复查看/自适应选择的局限，不把诊断外层称为真正新盲测。
