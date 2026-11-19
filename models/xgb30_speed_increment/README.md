# merchant_speed_kmh 条件增量

当前30项已包含merchant_speed_kmh，不能重复添加。固定其余29项与参数/前推/校准规则，新拟合去掉speed的29项作为对照；含speed的30项5prefix完整复用并精确复现260755。单加增量定义score(30含speed)−score(29不含speed)，并报告逐期/FP/FN变化。5次新拟合，6进程4线程。无新变量/权重/调参/官方test/预测/提交。
