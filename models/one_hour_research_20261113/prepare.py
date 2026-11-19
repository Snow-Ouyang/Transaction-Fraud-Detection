"""Reconstruct 158725 for fixed calendar windows and cache a narrow keyed research table."""
from pathlib import Path
import json, sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
source=HERE.parent/"main_episode_envelope_20261113/experiment.py"
env={"__file__":str(source)}
exec(source.read_text(encoding="utf-8-sig").split('train=previous["load"]')[0],env)
load=env["previous"]["load"]
def prepare():
    tr=load("Train")
    fraud=tr[tr.export_label.eq(1)]
    periods=pd.to_datetime(tr.ts,unit="s")
    halves=periods.dt.year.astype(str)+"H"+((periods.dt.month-1)//6+1).astype(str)
    quarters=periods.dt.to_period("Q").astype(str)
    expected=json.loads((source.parent/"results.json").read_text())
    for axis,partition in [("half",halves),("quarter",quarters)]:
        tr[axis]=partition
        for period,g in tr.groupby(axis):
            r,old,d=env["inspect"](g,fraud[partition.loc[fraud.index].ne(period)],[])
            flag=old & ~g.ID.isin(d.ID)
            assert r["full"]["score"]==expected["halves" if axis=="half" else "quarters"][period]["full"]["score"]
            tr.loc[g.index,"flag_"+axis]=flag
    te=load("Test")
    _,old,d=env["inspect"](te,fraud,[])
    flag=old & ~te.ID.isin(d.ID)
    champion=pd.read_csv(ROOT/"outputs/submission_main_episode_envelope_20261113/submission_full_ready.csv").set_index("ID").is_fraud
    assert te.ID.is_unique and len(te)==len(champion) and np.array_equal(flag,champion.loc[te.ID])
    te["half"]="2025H2";te["quarter"]="test";te["flag_half"]=te["flag_quarter"]=flag
    for split,g in [("Train",tr),("Test",te)]:
        g=g.copy()
        for col in ["flag_half","flag_quarter"]:g[col]=g[col].astype(bool)
        g["category"]=g.category.astype("category")
        g["y"]=g["is_fraud"].fillna(-1).astype("int8")
        g[["ID","person","ts","day","category","amt","p","half","quarter","flag_half","flag_quarter","y"]].to_parquet(HERE/f"{split}.parquet",index=False)

if __name__=="__main__":prepare()
