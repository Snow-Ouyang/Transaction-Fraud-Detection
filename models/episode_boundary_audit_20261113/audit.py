"""Compare label-free boundary evidence with labeled category ranges and saved decisions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[2]
folder = root / "outputs/submission_structural_episode_20261110"
parts = []
for name in ("Train", "Test"):
    cols = ["ID","unix_time","category","first","last","street","dob"] + (["is_fraud"] if name == "Train" else [])
    a = pd.read_csv(root / f"fraud{name}.csv", usecols=cols)
    a["split"] = name
    parts.append(a)
a = pd.concat(parts, ignore_index=True)
a["pid"] = a.groupby(["first","last","street","dob"]).ngroup()
a["cd"] = 0
for _, g in a.groupby("category"):
    t = g.unix_time.to_numpy()
    s = np.sort(t)
    a.loc[g.index,"cd"] = np.searchsorted(s,t+86400,"right")-np.searchsorted(s,t-86400)-1

def counts(df, mask):
    return [int((mask & (df.is_fraud == y)).sum()) for y in (1,0)]

def proximity(df, mask):
    res = pd.Series(False,index=df.index)
    for _,g in df.groupby("pid"):
        s = np.sort(g.loc[mask.loc[g.index],"unix_time"])
        t = g.unix_time.to_numpy()
        res.loc[g.index] = np.searchsorted(s,t+172800,"right") > np.searchsorted(s,t-172800)
    return res

out = {}
for split,g in a.groupby("split"):
    g=g.copy()
    # Each split has its own category cycle. Infer its dense interval without labels.
    for k in (5,10,20):
        g[f"outside{k}"] = False
        for _,c in g.groupby("category"):
            s=np.sort(c.unix_time.to_numpy())
            dense=s[k-1:] - s[:1-k] <= 3600
            if not dense.any():
                raise ValueError("No dense interval")
            left=s[:1-k][dense][0]
            right=s[k-1:][dense][-1]
            g.loc[c.index,f"outside{k}"] = ~c.unix_time.between(left,right)
    off=g.cd<50
    d={}
    if split=="Train":
        normal=g[g.is_fraud==0].groupby("category").unix_time.agg(["min","max"])
        oracle=~g.unix_time.between(g.category.map(normal["min"]),g.category.map(normal["max"]))
        for label,mask in [("normal_label_range",oracle),("cd24",off)]+[(f"dense{k}",g[f"outside{k}"]) for k in (5,10,20)]:
            near=proximity(g,mask)
            d[label]=dict(outside=counts(g,mask), inside=counts(g,~mask), inside_near=counts(g,~mask & near))
        q=pd.to_datetime(g.unix_time,unit="s").dt.to_period("Q")
        d["new_vs_cd_by_quarter"]={}
        for period, ix in g.groupby(q).groups.items():
            sub=g.loc[ix]
            d["new_vs_cd_by_quarter"][str(period)] = dict(added=counts(sub,sub.outside10 & ~off.loc[ix]),removed=counts(sub,~sub.outside10 & off.loc[ix]))
    else:
        pred={}
        for variant in ("episode","36","36_long"):
            token = "_episode" if variant=="episode" else variant
            f=pd.read_csv(folder/f"submission_structural{token}_ready.csv").set_index("ID").is_fraud
            assert f.index.is_unique and set(f.index)==set(g.ID) and f.isin([0,1]).all()
            pred[variant]=g.ID.map(f).astype(bool)
        d["decisions"]={n:int(p.sum()) for n,p in pred.items()}
        d["long_vs_36"]=[int((pred["36_long"] & ~pred["36"]).sum()),int((~pred["36_long"] & pred["36"]).sum())]
        for k in (5,10,20):
            outside=g[f"outside{k}"]
            d[f"dense{k}"]=dict(added_vs_cd=int((outside & ~off).sum()), removed_vs_cd=int((~outside & off).sum()), unflagged_outside=int((outside & ~pred["36"]).sum()),flagged_removed=int((~outside & off & pred["36"]).sum()))
    out[split]=d
print(json.dumps(out,indent=2))
Path(__file__).with_name("results.json").write_text(json.dumps(out,indent=2)+"\n")
