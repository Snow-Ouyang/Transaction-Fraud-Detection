# 各阶段最佳候选保留索引

按原选择记录保留主score赢家；不同模型家族分别保留。完整参数、特征顺序、阈值与历史结果仍在原registry及MD。不生成新的模型副本，不对未存权重的阶段补训。

|阶段|最佳定义/选择记录|保留的原始run目录|
|---|---|
|autonomous_iteration|||
|behavior_context|`models/behavior_context/selection_lock.json`|`models/behavior_context/runs/CB__combined`; `models/behavior_context/runs/XGB__combined`|
|block_feature_selection|||
|block_feature_selection_fast|`models/block_feature_selection_fast/selected_models.json`|`models/block_feature_selection_fast/runs/catboost__add__peer__rel_merchant_1d`; `models/block_feature_selection_fast/runs/xgboost__add__peer__rel_category_1d`|
|block_lightweight|`models/block_lightweight/selected_models.json`|`models/block_lightweight/runs/catboost__d8__n800`; `models/block_lightweight/runs/xgboost__d6__n1200`|
|block_lightweight_fine|`models/block_lightweight_fine/selected_models.json`|`models/block_lightweight_fine/runs/xgboost__d5__n1200`|
|block_positive_followup|`models/block_positive_followup/selected_models.json`|`models/block_positive_followup/runs/catboost__add__peer__lcnt_merchant_1d`; `models/block_positive_followup/runs/xgboost__add__peer__lcnt_category_7d`|
|block_positive_iteration3|`models/block_positive_iteration3/selected_models.json`|`models/block_positive_iteration3/runs/xgboost__add__peer__rel_state_1d`|
|capacity_comparison|`models/capacity_comparison/selection_lock.json`|`models/capacity_comparison/runs/CB5`; `models/capacity_comparison/runs/X5__combined`|
|catboost30_full_lofo|`models/catboost30_full_lofo/selected_model.json`|`models/catboost30_full_lofo/runs/baseline__prefix1`; `models/catboost30_full_lofo/runs/baseline__prefix2`; `models/catboost30_full_lofo/runs/baseline__prefix3`; `models/catboost30_full_lofo/runs/baseline__prefix4`; `models/catboost30_full_lofo/runs/baseline__prefix5`; `models/catboost30_full_lofo/runs/drop05__prefix1`; `models/catboost30_full_lofo/runs/drop05__prefix2`; `models/catboost30_full_lofo/runs/drop05__prefix3`; `models/catboost30_full_lofo/runs/drop05__prefix4`; `models/catboost30_full_lofo/runs/drop05__prefix5`|
|catboost_progression|`models/catboost_progression/selection_lock.json`|`models/catboost_progression/runs/E3_behavior_history`|
|category_ablation||`models/category_ablation/runs/CB5_no_category`; `models/category_ablation/runs/X5_no_category`|
|category_frequency_depth|`models/category_frequency_depth/selected_models.json`; `models/category_frequency_depth/selection_lock.json`||
|context_ablation|`models/context_ablation/selected_models.json`; `models/context_ablation/selection_lock.json`|`models/context_ablation/runs/catboost__group__global_frequency`; `models/context_ablation/runs/xgboost__group__global_frequency`|
|context_addback|`models/context_addback/selected_models.json`; `models/context_addback/selection_lock.json`|`models/context_addback/runs/xgboost__single__global_state_share_1d`|
|context_retuning|`models/context_retuning/selected_models.json`; `models/context_retuning/selection_lock.json`||
|core_baseline|||
|correlation_joint_prune|`models/correlation_joint_prune/selected_models.json`||
|cost_sensitive|`models/cost_sensitive/selected_models.json`; `models/cost_sensitive/selection_lock.json`||
|current_feature_audit|||
|earlier_engineering_ablation|`models/earlier_engineering_ablation/selected_models.json`; `models/earlier_engineering_ablation/selection_lock.json`|`models/earlier_engineering_ablation/runs/catboost__single__amount_excess_personal`; `models/earlier_engineering_ablation/runs/xgboost__single__category_mean_to_personal_mean`|
|engineered_retuning|`models/engineered_retuning/selected_models.json`; `models/engineered_retuning/selection_lock.json`|`models/engineered_retuning/runs/CBE01`; `models/engineered_retuning/runs/XGE05`|
|fine_grid_26_25|`models/fine_grid_26_25/selected_models.json`; `models/fine_grid_26_25/selection_lock.json`|`models/fine_grid_26_25/runs/CBG02`|
|leave_one_out|`models/leave_one_out/selection_lock.json`|`models/leave_one_out/runs/XGB__joint__mean_positive`|
|new_context|`models/new_context/selected_models.json`; `models/new_context/selection_lock.json`|`models/new_context/runs/catboost__all_new_context`; `models/new_context/runs/xgboost__all_new_context`|
|new_feature_ablation|`models/new_feature_ablation/selected_models.json`; `models/new_feature_ablation/selection_lock.json`|`models/new_feature_ablation/runs/CBA__drop__hour_activity_acceleration`; `models/new_feature_ablation/runs/XGA__drop__supported_category_amount_deviation`|
|parameter_retuning|`models/parameter_retuning/selected_models.json`; `models/parameter_retuning/selection_lock.json`|`models/parameter_retuning/runs/CBT01`; `models/parameter_retuning/runs/XGT02`|
|raw_tier3|`models/raw_tier3/selection_lock.json`||
|selected_feature_engineering|`models/selected_feature_engineering/selected_models.json`; `models/selected_feature_engineering/selection_lock.json`|`models/selected_feature_engineering/runs/CBF__all_engineered`; `models/selected_feature_engineering/runs/XGF__all_engineered`|
|teammate_comparison|||
|training_policy|`models/training_policy/selection_lock.json`||
|unused_cross|`models/unused_cross/selected_models.json`; `models/unused_cross/selection_lock.json`||
|xgb29_behavior_campaign|`models/xgb29_behavior_campaign/selected_model.json`|`models/xgb29_behavior_campaign/runs/r002_c025__prefix1`; `models/xgb29_behavior_campaign/runs/r002_c025__prefix2`; `models/xgb29_behavior_campaign/runs/r002_c025__prefix3`; `models/xgb29_behavior_campaign/runs/r002_c025__prefix4`; `models/xgb29_behavior_campaign/runs/r002_c025__prefix5`|
|xgb29_full_lofo|`models/xgb29_full_lofo/best_tested_local_candidate.json`|`models/xgb29_full_lofo/runs/conditional03__prefix1`; `models/xgb29_full_lofo/runs/conditional03__prefix2`; `models/xgb29_full_lofo/runs/conditional03__prefix3`; `models/xgb29_full_lofo/runs/conditional03__prefix4`; `models/xgb29_full_lofo/runs/conditional03__prefix5`|
|xgb30_context_full_lofo|`models/xgb30_context_full_lofo/best_tested_local_candidate.json`||
|xgb30_error_analysis|||
|xgb30_full_lofo|`models/xgb30_full_lofo/best_tested_local_candidate.json`||
|xgb30_gap_drop|`models/xgb30_gap_drop/best_tested_local_candidate.json`||
|xgb30_small_retune|`models/xgb30_small_retune/selected_model.json`||
|xgb30_speed_increment|||
|xgb30_temporal_policy|`models/xgb30_temporal_policy/selected_model.json`|`models/xgb30_temporal_policy/runs/recent12_5`|
|xgb31_nine_conditional_drop|`models/xgb31_nine_conditional_drop/best_tested_local_candidate.json`|`models/xgb31_nine_conditional_drop/runs/conditional04__prefix1`; `models/xgb31_nine_conditional_drop/runs/conditional04__prefix2`; `models/xgb31_nine_conditional_drop/runs/conditional04__prefix3`; `models/xgb31_nine_conditional_drop/runs/conditional04__prefix4`; `models/xgb31_nine_conditional_drop/runs/conditional04__prefix5`|
|xgb32_full_lofo|`models/xgb32_full_lofo/best_tested_local_candidate.json`||
|xgb33_conditional_drop|`models/xgb33_conditional_drop/selected_model.json`|`models/xgb33_conditional_drop/runs/conditional00__prefix1`; `models/xgb33_conditional_drop/runs/conditional00__prefix2`; `models/xgb33_conditional_drop/runs/conditional00__prefix3`; `models/xgb33_conditional_drop/runs/conditional00__prefix4`; `models/xgb33_conditional_drop/runs/conditional00__prefix5`|
|xgb33_six_conditional_drop|`models/xgb33_six_conditional_drop/best_tested_local_candidate.json`||
|xgb34_forward_single_drop|`models/xgb34_forward_single_drop/selected_model.json`|`models/xgb34_forward_single_drop/runs/drop26__prefix1`; `models/xgb34_forward_single_drop/runs/drop26__prefix2`; `models/xgb34_forward_single_drop/runs/drop26__prefix3`; `models/xgb34_forward_single_drop/runs/drop26__prefix4`; `models/xgb34_forward_single_drop/runs/drop26__prefix5`|
|xgb34_nine_conditional_drop|`models/xgb34_nine_conditional_drop/best_tested_local_candidate.json`|`models/xgb34_nine_conditional_drop/runs/conditional03__prefix1`; `models/xgb34_nine_conditional_drop/runs/conditional03__prefix2`; `models/xgb34_nine_conditional_drop/runs/conditional03__prefix3`; `models/xgb34_nine_conditional_drop/runs/conditional03__prefix4`; `models/xgb34_nine_conditional_drop/runs/conditional03__prefix5`|
|xgb34_training_search|`models/xgb34_training_search/selected_model.json`|`models/xgb34_training_search/runs/lr05_n800__77c3740609e23bff`; `models/xgb34_training_search/runs/lr05_n800__9c6b05aee7ce2b8d`; `models/xgb34_training_search/runs/lr05_n800__e4c7672ceb2693f8`; `models/xgb34_training_search/runs/lr05_n800__ea5e30890780e4b4`; `models/xgb34_training_search/runs/lr05_n800__f880be0e58f1b8e1`|
|xgb35_full_lofo|`models/xgb35_full_lofo/best_tested_local_candidate.json`|`models/xgb35_full_lofo/runs/drop02__prefix1`; `models/xgb35_full_lofo/runs/drop02__prefix2`; `models/xgb35_full_lofo/runs/drop02__prefix3`; `models/xgb35_full_lofo/runs/drop02__prefix4`; `models/xgb35_full_lofo/runs/drop02__prefix5`|
|xgb35_small_gain_drop|||
|xgb_cyclic_continuation|`models/xgb_cyclic_continuation/selected_model.json`||
|xgb_error_driven_single_add|`models/xgb_error_driven_single_add/selected_model.json`||
|xgb_overnight_features|`models/xgb_overnight_features/selected_model.json`|`models/xgb_overnight_features/runs/r004_c009__prefix1`; `models/xgb_overnight_features/runs/r004_c009__prefix2`; `models/xgb_overnight_features/runs/r004_c009__prefix3`; `models/xgb_overnight_features/runs/r004_c009__prefix4`; `models/xgb_overnight_features/runs/r004_c009__prefix5`|
|xgb_peer_behavior|`models/xgb_peer_behavior/selected_model.json`|`models/xgb_peer_behavior/runs/r000_c024__prefix1`; `models/xgb_peer_behavior/runs/r000_c024__prefix2`; `models/xgb_peer_behavior/runs/r000_c024__prefix3`; `models/xgb_peer_behavior/runs/r000_c024__prefix4`; `models/xgb_peer_behavior/runs/r000_c024__prefix5`|
|xgb_population_network|`models/xgb_population_network/selected_model.json`||
|xgb_sequence_screened|`models/xgb_sequence_screened/selected_model.json`|`models/xgb_sequence_screened/runs/r000_c004__prefix1`; `models/xgb_sequence_screened/runs/r000_c004__prefix2`; `models/xgb_sequence_screened/runs/r000_c004__prefix3`; `models/xgb_sequence_screened/runs/r000_c004__prefix4`; `models/xgb_sequence_screened/runs/r000_c004__prefix5`|
|xgb_spatial_continuation|`models/xgb_spatial_continuation/selected_model.json`||
|xgb_transition_continuation|`models/xgb_transition_continuation/selected_model.json`||

|catboost29_d7n600_lofo|models/catboost29_d7n600_lofo/selected_model.json：28项，删merchant+personal_std_prior，local259480；原生权重未存|baseline与drop17五前缀紧凑概率保留；其余清理|

|xgb30_pruned_addback|无正收益，保留原30项260755；selected_model.json|复用xgb29_behavior_campaign原5前缀；本轮探索二进制已清理|


2026-10-27: CatBoost40 backward complete: 40->32,253345->256110;9 rounds,324 candidate sets,1625 total fits, independent audit passed. Rejected final deletion home_merchant_km gain -365. Postprune additions running session22155: 31 candidates (14 XGB difference +17 weak-positive), all17 restored NPY hashes exact and causal QA passed. Reuse final32 five prefixes; greedy highest gain>=200 then retest all remaining. No new public score.


2026-10-27 CatBoost35 validation/parameter screen complete: 5 policies and 6 configurations, 59 new fits/6 reused. Forward OOF d7/600/L2=30 baseline 259850 best, all six alternatives lower; independent audit passed. See models/catboost35_validation_search/FINDINGS_AUDITED.md. Local repeated-selection development scores, not public results.


2026-10-27 XGB30 teammate single-add complete: 48 candidates, 240 new fits,5 reused; independent 49 threshold/metric set audit passed. No positive candidates; seven ties, best score260755. User-reported public XGB30=150945 remains. Original teammate histories use earlier-row same-second semantics. Full ranking models/xgb30_teammate_single_add/FINDINGS.md. Local adaptive score not public/holdout. 240 nonwinner own scores removed after QA; external baseline and teammate columns retained.
