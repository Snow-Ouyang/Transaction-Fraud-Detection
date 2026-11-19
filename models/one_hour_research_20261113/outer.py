from pathlib import Path
import os
os.environ.update(OMP_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"day_consistency36_20261113"
def fit_period(period):
    keys=pd.read_pickle(OLD/"Train_keys.pkl")
    d=pd.to_datetime(keys.ts,unit="s")
    half=d.dt.year.astype(str)+"H"+((d.dt.month-1)//6+1).astype(str)
    mask=half.eq(period).values
    x=np.load(OLD/"Train.npy",mmap_mode="r")
    names=json.loads((OLD/"features.json").read_text())
    model=HistGradientBoostingClassifier(max_iter=800,learning_rate=.04,max_leaf_nodes=63,min_samples_leaf=30,l2_regularization=1.,categorical_features=[names.index("cat")],random_state=0,early_stopping=False)
    model.fit(x[~mask],keys.is_fraud[~mask])
    out=keys.loc[mask,["ID"]].copy()
    out["fresh_p"]=model.predict_proba(x[mask])[:,1]
    out.to_parquet(HERE/f"outer_{period}.parquet",index=False)
    print(period,len(out),flush=True)
if __name__=="__main__":
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(fit_period,[p for p in ["2024H1","2024H2","2025H1"] if not (HERE/f"outer_{p}.parquet").exists()]))
