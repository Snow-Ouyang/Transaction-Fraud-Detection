# New context increment

User authorized new feature experiments after workspace cleanup. This is an independent local extension of our CB26/XGB25 models, not reproduction of the teammate pipeline, validation or Kaggle submission.

Fixed parameters and baseline metrics: `../fine_grid_26_25/selected_models.json`. Same three forward fit/calibration/development windows; tied probabilities grouped for preceding calibration utility maximization. Seed7406, natural prevalence, fit-only categorical vocabulary. Baseline row order and existing inputs preserved.

Four groups (35 new numeric inputs), each added independently and all jointly to each family: 10 branches / 30 fits. No adaptive subset search, raw category restoration, hyperparameter tuning, official-test access, upload or push.

| Group | Features | Meaning |
|---|---:|---|
| Global frequency | 20 | category/merchant/hour/state/job × past1/7days × smoothed same-value share and log1p(count). Share=(count+.5)/(all prior window rows+1). |
| Global category amount | 2 | Same-category past7day mean log1p(amount), current log1p(amount) minus that reference. |
| Personal history | 10 | Past24h amount sum; all-prior max and current/max; population standard deviation and (current−mean)/(std+1); past24h distinct merchants/categories; gap since same category; fraction of past amounts strictly smaller; fraction of prior transactions at hours22–3. |
| Geography | 3 | Haversine home-to-merchant distance; distance from preceding distinct timestamp's mean merchant coordinates; distance divided by hours since preceding timestamp. |

All historical inputs are label-free with strict windows `[t−window,t)`. All same-second transactions are excluded. Current geographic location is allowed. When multiple earlier transactions share the preceding timestamp, their merchant-coordinate centroid defines the reference, so ID ordering does not change the feature. Cold missing history retains NaN; count/distinct-count/sum use zero. No fallback using future samples or labels. Personal rank/std/max are new historical summaries, not new algebraic transformations alone.

Run: `C:/ProgramData/anaconda3/python.exe models/new_context/run.py` from project root. Independent brute-force, synthetic same-second/window/prefix checks run before fitting. Scores and IDs retained as compact NPZ for independent threshold/utility verification; no new native model copies. This keeps disk use modest. Historical native baselines remain untouched.

Protocol, source/data hashes, feature checks, paired scores, development selection lock, diagnostic June scores and metric checks are written locally. June is repeatedly observed, evaluated only after development ranking is locked; no June reselection. Development windows are also reused research data, not an independent estimate of leaderboard performance.

The teammate idea source is the locally reviewed notebook at commit `b7861562d167e752a25d7728740ce6c1a4bdbc7a`; our implementation preserves stricter same-second handling and current forward validation rather than copying its training/OOF strategy. No claim that our new scores reproduce the user-reported149210.
