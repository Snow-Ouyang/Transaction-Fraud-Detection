# Cost-sensitive training

User authorized aligning the training objective with official score and auditing current imbalance settings. Existing CB61/XGB60 use ordinary, unweighted binary Logloss; CatBoost no class/automatic weights, XGBoost scale_pos_weight=1, no class resampling or sample_weight. Score previously affected only calibration thresholds and model selection.

For fixed positive-label count P, score=50P−150FN−5FP. Thus the mistake-cost ratio is30:1. This experiment changes CatBoost class_weights to[1,30], XGBoost scale_pos_weight to30, and no other model parameters or inputs. No inverse-prevalence multiplication or automatic balancing; these represent different goals and must not be conflated. Weighted Logloss is a cost-sensitive surrogate, not exact optimization of the hard decision score.

Two new configurations × three forward windows =6 fits. Reuse unweighted baseline metrics from new_context. Evaluate original unweighted score with thresholds chosen only in preceding calibration. No fixed0.5 cutoff, dev threshold fitting, official test, upload or push. June is reused diagnosis after development decisions locked.

Run from root: `C:/ProgramData/anaconda3/python.exe models/cost_sensitive/run_cost.py`.

Reuses frozen `new_context/run.py` fit routine and audited feature caches, loading original base data plus35 context columns without copying/rebuilding features. Keeps compact per-row probabilities and schemas for exact metric/parameter checks, no extra native model copies. Source/cache hashes frozen in manifest.json. Results.md/JSON and QA generated after both families finish; no intermediate-score-driven candidate changes.
