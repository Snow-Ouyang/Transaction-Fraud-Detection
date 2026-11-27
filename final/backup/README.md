# Backup final submission: bagged 36-feature model (model only)

> **Status (2026-11-27):** model-only file scored **158,580** public (single model 158,465). The rules-on-bagged variant (`submission_bagged36_rules_ready.csv`, see bottom) scored **158,750** and is **final submission 1**; 158,745 is final submission 2. This model-only file is kept as a record, not selected.


`submission_bagged36_ready.csv`: 469,843 rows, 10,689 flagged, threshold 0.01. SHA256 `caa43cc6b7dfda1da9d056df79ddafd8520b07ea73a379f57dacf4d2dd35fb4b`. Public score not yet known.

## Why this is the second final
Kaggle scores the better of the two selected finals on the hidden 70%. The primary (158,745) is the structural model plus a chain of person-level rules. Several of those rules were chosen while public scores were visible. This backup hedges that risk: it uses **no hand rules**, only the model, made more stable by bagging.

- Same 36 features and HGB parameters as `structural_model/pipeline.py` (158,465).
- 3 fits, each on a random 80% of training rows (seeds 100–102), averaged in log-odds.
- Threshold 0.01, the same pre-set value as before, not re-tuned.

## Evidence (6-fold leave-one-quarter-out on train, perfect = 529,650)

| Model | Utility @0.01 | FN | FP | Best threshold |
|---|---:|---:|---:|---:|
| Single 36-feature HGB (public 158,465) | 527,715 | 6 | 207 | 528,030 |
| **Bagged ×3** | **528,365** | **3** | **167** | 528,395 |

- +650 at the fixed threshold, above the pre-registered +300 bar.
- Per-quarter change: +40, +80, +175, −15, +345, +25 (5 of 6 better).
- Also tried as a complementary model: ExtraTrees on the same features, 519,130 alone, no blend gain. Rejected.

## Disagreement with the submitted files
- vs 158,745 (primary): 103 rows flagged only here, 4 only there. Mostly rows the rule chain revoked.
- vs 158,465 (single model): 35 / 32 rows. Bagging only moves borderline rows.

## Optional third variant: rules on top of bagged probabilities
`probabilities/` holds the bagged test probabilities and quarterly OOF in the exact format of `final/probability_exports/`. To run Codex's full rule chain on them:

```powershell
python -B final/reproduce.py --work .repro-bagged --refitted-probabilities final/backup/probabilities
```

Result: `submission_bagged36_rules_ready.csv`, public **158,750** (final 1). It differs from 158,745 on 9 IDs: 7 removed, including 4 single small "episode-starter" purchases ≥22h before the rest (bagged p 0.0001–0.03 vs single-fit 0.19–0.85), and 2 added. Replaying the same command with the historical probabilities reproduces 158,745 with 0 differences, so the rule chain is unchanged.

## Reproduce
`python final/backup/bagged36.py` (add `--cv` for the OOF folds). It rebuilds features from the raw CSVs. Verified to reproduce the committed submission byte-for-byte in a Python 3.13 / pandas 3.0 / scikit-learn 1.9 environment. Older library versions can move a handful of borderline rows (see `final/verification_refitted.json` for the same effect on the single model).
