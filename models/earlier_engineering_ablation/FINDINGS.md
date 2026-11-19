# Earlier two engineering rounds: conditional ablation

38 configurations /114 fits; six worker processes. Current CB41/XGB40 remain the comparison baselines. All newest15 contextual fields retained. Hyperparameters and validation unchanged.

## catboost

Baseline 3540.08/10000; best tested catboost__single__amount_excess_personal, 40 inputs.

Stable positive single removals: amount_excess_personal, amount_excess_recent7d, hour_cos, category_mean_to_personal_mean, hour_sin, distinct_merchants_1h.

Near-zero single removals: none.

## xgboost

Baseline 3552.85/10000; best tested xgboost__single__category_mean_to_personal_mean, 39 inputs.

Stable positive single removals: category_mean_to_personal_mean, amount_excess_personal, amount_to_shrunk_category_mean.

Near-zero single removals: category_history_count.

See RESULTS.md for all per-window changes. Near-zero means abs(mean)<=5 and every abs(window)<=10 score/10000, a practical tolerance, not equivalence. Single deletions cannot be mechanically combined. Removal is of input columns, not all derived information. No public score, submission or native weights generated.
