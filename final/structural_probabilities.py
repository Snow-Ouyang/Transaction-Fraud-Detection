"""Regenerate keyed probabilities using the unchanged structural model."""
import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "structural_model"))
import pipeline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--test-only", action="store_true", help="Skip the six quarterly fits.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = pipeline.load(ROOT / "fraudTrain.csv", ROOT / "fraudTest.csv")
    for step in (pipeline.category_density, pipeline.person_counts, pipeline.basic_features,
                 pipeline.person_rhythm, pipeline.episode_features):
        rows = step(rows)
    train = rows.loc[rows.src.eq("tr")]
    test = rows.loc[rows.src.eq("te")]
    features = pipeline.FEATURES
    x_train = train[features].to_numpy(dtype=np.float32)
    y_train = train.is_fraud.to_numpy()
    x_test = test[features].to_numpy(dtype=np.float32)
    del rows
    fitted = pipeline.model(features).fit(x_train, y_train)
    p_test = fitted.predict_proba(x_test)[:, 1]
    pd.DataFrame({"ID": test.ID, "p": p_test}).to_csv(
        args.out / "te_abl36_probabilities.csv", index=False, float_format="%.17g")
    print("Full fit and test probabilities complete", flush=True)
    if not args.test_only:
        quarters = pd.to_datetime(train.ts, unit="s").dt.to_period("Q")
        oof = np.empty(len(train))
        for quarter in sorted(quarters.unique()):
            valid = quarters.eq(quarter).to_numpy()
            fitted = pipeline.model(features).fit(x_train[~valid], y_train[~valid])
            oof[valid] = fitted.predict_proba(x_train[valid])[:, 1]
            print(f"Completed {quarter}", flush=True)
        pd.DataFrame({"ID": train.ID, "is_fraud": y_train, "oof_p": oof}).to_csv(
            args.out / "oof_abl_G2_offprox_train.csv.gz", index=False, float_format="%.17g")


if __name__ == "__main__":
    main()
