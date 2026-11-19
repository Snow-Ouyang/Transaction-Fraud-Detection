"""Replay historical feature code in memory and checkpoint six out-of-fold predictions."""
from pathlib import Path
import os
os.environ.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
import ast
from concurrent.futures import ProcessPoolExecutor
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / "outputs/submission_structural_episode_20261110/code"
def section(filename, begin, end):
    src = (OLD / filename).read_text()
    return src[src.index(begin):src.index(end,src.index(begin))]

def prepare():
    cols = "ID unix_time first last dob street category amt lat long merch_lat merch_long city_pop gender".split()
    frames = []
    for split in ["Train","Test"]:
        f = pd.read_csv(ROOT / f"fraud{split}.csv",usecols=cols+(["is_fraud"] if split=="Train" else []))
        f["src"] = split
        frames.append(f)
    a = pd.concat(frames,ignore_index=True)
    del frames
    a["ts"] = a.unix_time.astype(np.int64)
    env = dict(a=a,np=np,pd=pd)
    for filename,begin,end in [
        ("dens.py","for c,g in a.groupby","a.to_pickle"),
        ("burst.py","a['pid']=","a.to_pickle"),
        ("feats.py","a['hour']=","a.to_pickle"),
        ("feats2.py","N=len(a)","a.to_pickle")]:
        exec(section(filename,begin,end),env)
        env = dict(a=env["a"],np=np,pd=pd)
    a = env["a"]
    spec = {}
    exec(section("fit36.py","EP=","sys.argv="),spec)
    base = ast.literal_eval(section("cv.py","F=[","F=[f for").split("=",1)[1].strip())
    names = [v for v in base if v not in spec["G2"]]+spec["EP"]
    assert len(set(names))==len(names)==36
    (HERE/"features.json").write_text(json.dumps(names))
    for split,g in a.groupby("src"):
        np.save(HERE/f"{split}.npy",g[names].to_numpy(dtype=np.float32))
        g[["ID","ts","pid","is_fraud"]].reset_index(drop=True).to_pickle(HERE/f"{split}_keys.pkl")
    print("features ready",flush=True)

def run_fold(b):
    keys=pd.read_pickle(HERE/"Train_keys.pkl")
    x=np.load(HERE/"Train.npy",mmap_mode="r")
    quarters=pd.to_datetime(keys.ts,unit="s").dt.to_period("Q")
    fold=pd.factorize(quarters,sort=True)[0]
    assert np.unique(fold).size==6
    sel=fold!=b
    xt=x[~sel] if b<6 else np.load(HERE/"Test.npy",mmap_mode="r")
    names=json.loads((HERE/"features.json").read_text())
    model=HistGradientBoostingClassifier(max_iter=800,learning_rate=.04,max_leaf_nodes=63,min_samples_leaf=30,l2_regularization=1.,categorical_features=[names.index("cat")],random_state=0,early_stopping=False)
    model.fit(x[sel],keys.is_fraud[sel])
    p=model.predict_proba(xt)[:,1]
    assert np.isfinite(p).all()
    temp=HERE/f"partial_{b}.npy"
    np.save(temp,p)
    temp.replace(HERE/f"prob_{b}.npy")
    print("completed",b,flush=True)

if __name__=="__main__":
    if not (HERE/"Train_keys.pkl").exists() or not (HERE/"Test_keys.pkl").exists():
        prepare()
    with ProcessPoolExecutor(max_workers=3) as pool:
        list(pool.map(run_fold,[b for b in range(7) if not (HERE/f"prob_{b}.npy").exists()]))
