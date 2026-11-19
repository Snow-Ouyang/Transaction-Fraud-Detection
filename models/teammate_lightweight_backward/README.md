# CatBoost teammate lightweight comparison and iterative single deletion

After priority round completes and audit, compare d8/800 baseline vs d7/800, d6/800, d6/600, d5/600 with same 3x4 concurrency and 6-block OOF. Default value rule: score loss <=200 and median fit-time improvement >=15%, choose fastest; otherwise retain original. Full greedy one-by-one deletions, accept step gain >=-200, full remaining pool every round. Repeated-selection local score, not independent or public.
