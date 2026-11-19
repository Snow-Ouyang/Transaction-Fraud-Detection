# Ablation of the35 new context features

User retained the unweighted baseline after cost30 failed to improve development mean, then requested new-feature deletion tests. This directory freezes a complete35-single +4-natural-group removal experiment per model. Exactly78 candidate configurations /234 fits, reusing existing complete CB61/XGB60 baseline scores and original feature caches.

Other inputs, hyperparameters, loss/class weights, seeds, data row order, fit-only vocabularies, previous forward windows and threshold rule stay fixed. Each candidate independently removes columns from the same complete baseline. This is not sequential selection and does not recompute other remaining feature columns. No mechanical union of individually positive/neutral removals; that would need separate joint confirmation. No official test access or uploads.

Primary: equal-window mean absolute score/10000. Report per-window changes, pooled score and positive-window count. Prespecified practical near-zero tolerance: abs(mean gain)<=5 and every abs(window gain)<=10 per10000. This is not a statistical equivalence claim. Stable improvement: mean gain>5 with at least2/3 improved windows. Report small positive gains too.

Model weights stay1:1, CatBoost no class/auto weights and XGBoost scale_pos_weight1. The original26/25 fields are retained; only the35 later context fields can be removed. Natural groups are global frequency20, category amount2, personal history10 and geography3.

Run `C:/ProgramData/anaconda3/python.exe models/context_ablation/run_ablation.py` from root. Four local workers, each model's original4 threads. Resume per completed fold/configuration; no refit of successful existing folds. Full protocol/source/cache hashes frozen before training, progress.json tracks counts only. Results are evaluated/read after all training completes. No new native model copies or duplicated feature caches; compact scores permit exact threshold/utility/ID audits. June remains a reused diagnosis after development selection lock, never reselecting.

Outputs: RESULTS.md, results.json, selection_lock.json, ablation_scores.csv, qa/verification.json and per-fold records/compact scores. Original experiments remain untouched.
