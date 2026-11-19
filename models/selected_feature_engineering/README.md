# Selected-feature engineering

Fixed retuned CBT01/XGT02 parameters and existing CB16/XGB15 inputs. Only transformations of predictors already selected in both models are constructed; no third-tier raw fields are used.

Five independent groups plus all eleven engineered columns: 12 branches / 36 fits. At most one union of mean-positive natural groups per family, deduplicated against existing branches: at most 42 fits. Mean score and pooled leaders locked before reused June diagnosis. See `protocol.json` for exact definitions; `RESULTS.md` for complete results.

Run `run_features.py --stage prepare`, `train`, `select`, `finalize`; then `verify_features.py` and `run_features.py --stage refresh`. `feature_definitions.py` accepts an exact predictor whitelist and audits literal strict-past histories, same-second exclusion, cold starts and prefix invariance. Historical baselines are reused, not retrained. Models, caches and predictions stay local. No official-test scoring or GitHub push.
