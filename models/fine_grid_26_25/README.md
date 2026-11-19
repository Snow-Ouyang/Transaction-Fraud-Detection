# Fine local grid on fixed CatBoost26 / XGBoost25

Two complete 3x3 Cartesian grids around current pruned-input configurations:

- CatBoost iterations1000/1200/1400 x l2_leaf_reg20/30/40; hold depth10 and LR0.05.
- XGBoost n_estimators1400/1600/1800 x reg_lambda5/10/15; hold depth10, LR0.03, min_child_weight1.

The existing center models are reused exactly: CBA__drop__hour_activity_acceleration and XGA__drop__supported_category_amount_deviation. Eight new configurations per family, sixteen total / forty-eight fits. Fixed exact ordered26/25 inputs, cached feature values, seed, chronological windows, natural prevalence and native categorical adapters. No adaptive search or feature changes.

Preceding calibration alone chooses the exact official-score threshold. Mean absolute score per10000 is primary, pooled leader separately locked. Lock choices before new reused June diagnosis; no reselection. Development and June are repeatedly observed, not blind validation. No official-test prediction or push.

Run `run_grid.py --stage prepare`, `train`, `select`, `finalize`; then `verify_grid.py` and `run_grid.py --stage refresh`. All fitting/verification completes before consolidated interpretation. MD/JSON/CSV, no plots. Models/predictions stay local.
