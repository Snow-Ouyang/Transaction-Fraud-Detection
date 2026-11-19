"""Run the handoff implementation unchanged and capture its probabilities with row IDs."""
import os
os.environ.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
from pathlib import Path
import sys
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
root = here.parents[1]
sys.path.insert(0, str(root / "structural_model"))
import pipeline

a = pipeline.load(root/"fraudTrain.csv",root/"fraudTest.csv")
for step in (pipeline.category_density,pipeline.person_counts,pipeline.basic_features,pipeline.person_rhythm,pipeline.episode_features):
    a = step(a)
for src, split in [("tr","Train"),("te","Test")]:
    g=a.loc[a.src==src]
    x=g[pipeline.FEATURES].values.astype(np.float32)
    keys=pd.read_pickle(here/f"{split}_keys.pkl")
    print(split,"same IDs",np.array_equal(g.ID,keys.ID),"same features",np.array_equal(x,np.load(here/f"{split}.npy",mmap_mode="r"),equal_nan=True),flush=True)
    if src=="tr":
        model=pipeline.model(pipeline.FEATURES).fit(x,g.is_fraud.values)
    else:
        p=model.predict_proba(x)[:,1]
        result=pd.DataFrame({"ID":g.ID.values,"p":p})
        result.to_pickle(here/"handoff_pipeline_test.pkl")
        baseline=pd.read_csv(root/"structural_model/submission_structural36_ready.csv").set_index("ID")
        print("champion mismatches",np.count_nonzero((p>=pipeline.THRESHOLD)!=baseline.loc[g.ID,"is_fraud"].values))
