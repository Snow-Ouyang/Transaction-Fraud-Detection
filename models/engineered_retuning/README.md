# Capacity retuning after selected-feature engineering

Fixed CatBoost27 / XGBoost26 ordered inputs, exact existing engineered cache, chronological windows and natural prevalence. Eight new configurations per family plus its reused current baseline: 16 new configurations / 48 fits. No feature selection in this round.

CatBoost depth10–12, 800–1600 trees, learning rate0.03–0.05, L2 10/30/60; XGBoost depth10–12, 1200–2000 trees, learning rate0.02–0.03, L2 10/30/60, child weight1/5/10. This is a predeclared finite candidate list, not a Cartesian grid. All candidates have at least current depth/tree budgets; stronger penalties are regularization, not added capacity. See protocol.json for exact combinations.

Run `run_retuning.py --stage prepare`, `train`, `select`, `finalize`, then `verify_retuning.py` and `run_retuning.py --stage refresh`. Exact calibration-only score thresholds; equal-window mean official score ranks candidates, pooled-score leader reported separately. Both choices locked before reused June diagnosis; no reselection. All runs finish before consolidated analysis. No official-test predictions or push. Models/cache/per-row predictions remain local.
