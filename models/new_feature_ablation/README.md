# Ablation of the eleven new engineered inputs

Fixed current mean-leader parameters CBE01 CatBoost27 / XGE05 XGBoost26. Per family: eleven single new-column deletions, five whole natural-group deletions, and all-eleven deletion. 34 initial branches / 102 fits. Original16/15 columns untouched.

After all initial results, predeclared additional sets: jointly delete mean-positive singles; jointly delete positive singles with >=2/3 window gains; keep only three new columns with largest mean conditional loss upon deletion (ties original feature order). Deduplicate all sets against initial/prior conditional sets. At most six additional branches / eighteen fits, no iterative subsets. Top-three-only probe tests a concrete small-subset hypothesis, not exhaustive optimality.

Delete model inputs only; cache and remaining transforms unchanged. Same time windows, seeds, native fit-only vocabularies and preceding-calibration score thresholds. Primary equal-window mean absolute official score; pooled leader separate, no auxiliary veto. Lock before new reused June diagnosis. No official-test predictions or push. New code/evidence is separate; historical files preserved.

Run `run_ablation.py --stage prepare`, `train`, `select`, `finalize`; then `verify_ablation.py` and `run_ablation.py --stage refresh`. All stages complete before consolidated interpretation. MD/JSON/CSV, no plots.
