# 24项误判背景特征：独立单加结果

120/120新增拟合及独立最终QA通过；24项均通过全量相关性筛查，无排除项。每项独立加入同一个30项基线，参数和向前阈值流程不变。

全部24项均降分（−175至−1060），无正收益项。保留原30项模型，本地pooled score260755；用户报告public150945保持，未产生新网站结果。

|排名|新增变量|score|变化|2024Q4 / 2025Q1 / 2025Q2变化|FP变化|FN变化|
|---:|---|---:|---:|---|---:|---:|
|1|`ef_small30_24h_small_samecategory_share`|260580|-175|-120 / -25 / -30|+35|+0|
|2|`ef_small50_6h_small_samecategory_share`|260555|-200|-100 / -60 / -40|+40|+0|
|3|`ef_small30_24h_small_merchant_diversity`|260510|-245|-40 / -160 / -45|+19|+1|
|4|`ef_shift_recent_above_old75_fraction`|260500|-255|-250 / +20 / -25|-9|+2|
|5|`ef_small30_6h_small_samecategory_share`|260495|-260|-45 / -175 / -40|+22|+1|
|6|`ef_shift_rise_x_plateau_stability`|260455|-300|-210 / -65 / -25|+60|+0|
|7|`ef_near50_6h_near_amount_merchant_diversity`|260415|-340|-210 / -70 / -60|+68|+0|
|8|`ef_small30_24h_small_logcount`|260390|-365|-175 / -175 / -15|+13|+2|
|9|`ef_shift_rise_x_oldmerchant_retention`|260380|-375|-220 / -80 / -75|+75|+0|
|10|`ef_small50_24h_small_merchant_diversity`|260375|-380|-320 / -60 / +0|+46|+1|
|11|`ef_near50_24h_near_amount_logcount`|260335|-420|-290 / -60 / -70|+54|+1|
|12|`ef_small30_6h_small_merchant_diversity`|260325|-430|-310 / -70 / -50|+56|+1|
|13|`ef_near50_24h_near_amount_merchant_diversity`|260315|-440|-265 / -20 / -155|-2|+3|
|14|`ef_small50_6h_small_merchant_diversity`|260310|-445|-210 / -185 / -50|+29|+2|
|15|`ef_small50_24h_small_samecategory_share`|260285|-470|-170 / -145 / -155|+4|+3|
|16|`ef_shift_rise_x_new_level_distance`|260255|-500|-170 / -160 / -170|+10|+3|
|17|`ef_near50_6h_near_amount_logcount`|260215|-540|-160 / -195 / -185|+18|+3|
|18|`ef_shift_plateau_run_above_old75`|260175|-580|-295 / -205 / -80|+56|+2|
|19|`ef_shift_rise_x_return_to_old75`|260165|-590|-370 / -120 / -100|+118|+0|
|20|`ef_small50_6h_small_logcount`|260100|-655|-230 / -285 / -140|-19|+5|
|21|`ef_shift_rise_x_new_category_share`|260075|-680|-400 / -210 / -70|+76|+2|
|22|`ef_small50_24h_small_logcount`|260015|-740|-525 / -90 / -125|+118|+1|
|23|`ef_small30_6h_small_logcount`|259910|-845|-430 / -375 / -40|+49|+4|
|24|`ef_shift_stable_shift_current_new_category`|259695|-1060|-585 / -300 / -175|+152|+2|

最好的是“小额<=30、24小时同类别占比”：260580（−175），三个时期分别−120/−25/−30，FN仍10、FP239→274。没有修复漏报，却增加35次误报。

这批结果不支持把这些小额序列或升档稳定性公式加入当前模型。错误分布差异能提出假设，但不保证新增特征有增量；低两两相关也不意味着有新增预测信息。不能据此否定全部行为序列方向。设计和筛选使用同一已反复观察的本地开发窗口，仍存在适应性偏差。

本轮只做独立单加，未联合加入或自动后续迭代，未改变生产模型、阈值策略或超参数；未读取官方test、生成预测、Kaggle提交/查分或push。所有代码、特征及拟合证据保留。
