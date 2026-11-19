# Probability exports for the 36-feature model (public LB 158,465)

## te_abl36_probabilities.csv
- Columns `ID,p`, 469,843 rows. Exported from `te_abl36.pkl` in the original run directory, the same probabilities that produced `submission_structural36_ready.csv`.
- Values written with `%.17g`, bit-exact (verified by re-reading with `float_precision='round_trip'`; pandas' default parser loses the last bit).
- Check: all 469,843 IDs match the submission; `p >= 0.01` disagrees with the submission on 0 rows. Submission SHA256 14abf11c85e0001f5a1dfe3242624384e8551aa92bde5c0599df735d72e1a726.
- Row order is the original pkl order (by person, then time), not sorted by ID.

## oof_abl_G2_offprox_train.csv.gz (gzip of the CSV; `pd.read_csv` reads it directly)
- Columns `ID,is_fraud,oof_p`, 1,402,996 rows (train IDs are unique).
- 6-fold quarterly-block OOF for the same 36-feature config (44 features minus the 8 "off-window proximity" features, 800 iter / lr .04 / 63 leaves / min_leaf 30 / L2 1). Fold k = all train rows in calendar quarter k (2024Q1 = 0, …, 2025Q2 = 5); fold sizes 182306/242250/258435/296575/181801/241629.
- Score at threshold 0.01 = 527,715 (log: 0.01 → 527,715; best threshold .00506 → 528,010).
- Same feature definitions as the test probabilities, but each row was predicted by a model that did not see its quarter, whereas the test probabilities come from a model fit on all of train.

`oof_abl36.npy` from `fit36.py` is an all-zero placeholder (CV loop skipped) and was not exported.
