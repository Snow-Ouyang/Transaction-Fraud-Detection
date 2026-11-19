"""Out-of-quarter person-day classification, weighted by number of transactions."""
import os
os.environ["OMP_NUM_THREADS"]="4"
from audit import a, folder, Path, np, pd, json
from sklearn.ensemble import HistGradientBoostingClassifier

a["day"]=a.unix_time//86400
a["hour"]=a.unix_time//3600%24
a["night"]=a.hour.isin([0,1,2,3,22,23])
a["off"]=a.cd.lt(50)
for name in ("Train","Test"):
    raw=pd.read_csv(folder.parents[1]/f"fraud{name}.csv",usecols=["ID","amt"]).set_index("ID")
    mask=a.split.eq(name)
    a.loc[mask,"amt"]=a.loc[mask,"ID"].map(raw.amt)
keys=["split","pid","day"]
d=a.groupby(keys).agg(n=("ID","size"),fraud=("is_fraud","sum"),cats=("category","nunique"),off=("off","sum"),cdmin=("cd","min"),cdmax=("cd","max"),night=("night","sum"),minamt=("amt","min"),maxamt=("amt","max"),minhr=("hour","min"),maxhr=("hour","max"))
features=list(d.columns.drop("fraud"))
for delta in (-1,1):
    ix=d.index.to_frame(index=False)
    ix["day"]+=delta
    for col in ["n","cats","off","cdmin","night","maxamt"]:
        k=f"{col}_{delta}"
        d[k]=d[col].reindex(pd.MultiIndex.from_frame(ix)).to_numpy()
        features.append(k)
tr=d.loc["Train"].copy()
te=d.loc["Test"]
assert ((tr.fraud==0)|(tr.fraud==tr.n)).all()
q=pd.to_datetime(tr.index.get_level_values("day"),unit="D").to_period("Q")
tr["p"]=0.
def model():
    return HistGradientBoostingClassifier(max_iter=140,max_leaf_nodes=15,min_samples_leaf=16,learning_rate=.08,early_stopping=False,random_state=42)
for b in q.unique():
    fit=q!=b
    m=model().fit(tr.loc[fit,features],tr.loc[fit,"fraud"].gt(0),sample_weight=tr.loc[fit,"n"])
    tr.loc[~fit,"p"]=m.predict_proba(tr.loc[~fit,features])[:,1]
def metrics(t):
    f=t.p>=1/31
    fp=int(t.loc[f,"n"].sum()-t.loc[f,"fraud"].sum())
    fn=int(t.loc[~f,"fraud"].sum())
    return dict(fn=fn,fp=fp,score=int(50*t.fraud.sum()-150*fn-5*fp))
out={"pooled":metrics(tr),"quarters":{str(b):metrics(tr[q==b]) for b in q.unique()}}
base=pd.read_csv(folder/"submission_structural36_ready.csv").set_index("ID").is_fraud
tt=a[a.split.eq("Test")].copy()
tt["flag"]=tt.ID.map(base)
gr=tt.groupby(["pid","day"]).flag.agg(["sum","size"])
mixed=gr[(gr["sum"]>0)&(gr["sum"]<gr["size"])]
out["mixed_test"]={"groups":len(mixed),"rows":int(mixed["size"].sum()),"flagged":int(mixed["sum"].sum()),"unflagged":int((mixed["size"]-mixed["sum"]).sum())}
print(out,flush=True)
Path(__file__).with_name("day_model_results.json").write_text(json.dumps(out,indent=2)+"\n")
