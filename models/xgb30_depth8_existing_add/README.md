# XGBoost30 深度8与已有候选变量交互对照

用户授权深度8下克制加入已有depth5单加分数记录的变量。固定当前30项、800树、LR .05、lambda10、child1、seed7406、无权重及严格5-prefix前推；三个外层时期各用本候选更早prefix选阈值。depth8先测原30项基线，再独立加入5项，不机械叠加、不自动继续搜索。

预先冻结候选：`peer__amt_over_max`、`peer__ncat_24h`、`peer__new_category`（depth5均+0），`peer__cnt_24h`（-145）、`peer__rel_hour_7d`（-155）。选择包含不同的金额、类别、频率及时间背景，分数记录均来自 `../xgb30_teammate_single_add/results.json`。同秒语义沿队友原列，并与自有特征不同；不声称这些类似变量彼此独立或已验证机制。每项depth8自身收益与此前depth5收益相减，得到描述性交互差，不能当统计显著结论。

30个新拟合（depth8基线5+5候选各5），复用已审计depth5记录、原prefix及输入缓存，3进程每个4线程。所有配置完成后统一读取排名；不按外层个别期设置隐藏否决。训练成功折checkpoint，冻结输入/源码hash，禁止test/预测/上传/类别权重/额外HPO。先验收ID、类别词表、阈值/逐期pooled/FPFN、native/源hash；本地重复选择结果非独立盲测或网站分数。
