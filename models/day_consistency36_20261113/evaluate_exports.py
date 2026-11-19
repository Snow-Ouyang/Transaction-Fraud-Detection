from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from evaluate import decide, score
from replay import ROOT, HERE

src=ROOT/"outputs/submission_structural_episode_20261110/probability_exports"
out=ROOT/"outputs/submission_structural36_day_20261113"
out.mkdir(exist_ok=True)
def events(split):
    cols=["ID","first","last","dob","street","unix_time"]
    if split=="Train":
        cols.append("is_fraud")
    rows=pd.read_csv(ROOT/f"fraud{split}.csv",usecols=cols).rename(columns={"unix_time":"ts"})
    rows["pid"]=rows.groupby(["first","last","dob","street"]).ngroup()
    assert rows.pid.notna().all() and rows.ID.is_unique
    return rows.drop(columns=["first","last","dob","street"])

def align(left,right):
    assert len(left)==len(right) and left.ID.is_unique and right.ID.is_unique
    joined=left.merge(right,on="ID",validate="one_to_one",sort=False)
    assert joined.ID.equals(left.ID)
    return joined

export=pd.read_csv(src/"oof_abl_G2_offprox_train.csv.gz",float_precision="round_trip").rename(columns={"oof_p":"p","is_fraud":"export_label"})
g=align(events("Train"),export)
assert g.is_fraud.equals(g.export_label) and len(g)==1402996 and g.p.between(0,1).all()
dec=decide(g)
y=g.is_fraud.eq(1)
quarter=pd.to_datetime(g.ts,unit="s").dt.to_period("Q")
pooled={k:score(v,y,dec["base"]) for k,v in dec.items()}
quarters={}
for q in sorted(quarter.unique()):
    ix=quarter==q
    quarters[str(q)]={k:score(v[ix],y[ix],dec["base"][ix]) for k,v in dec.items()}
for k in dec:
    assert sum(m[k]["delta"] for m in quarters.values())==pooled[k]["score"]-pooled["base"]["score"]==pooled[k]["delta"]
order=np.argsort(g.p)
labels=y.to_numpy()[order]
thresholds=np.unique(np.quantile(g.p,np.linspace(.97,.9995,600)))
idx=np.searchsorted(g.p.to_numpy()[order],thresholds)
fn=np.r_[0,labels.cumsum()][idx]
tp=labels.sum()-fn
sc=50*tp-100*fn-5*(len(g)-idx-tp)
assert max(sc)==528010 and pooled["base"]["score"]==527715
winner=max(pooled,key=lambda k:pooled[k]["score"])
t=align(events("Test"),pd.read_csv(src/"te_abl36_probabilities.csv",float_precision="round_trip"))
old=pd.read_csv(ROOT/"structural_model/submission_structural36_ready.csv")
t=align(old,t)
td=decide(t)
assert len(t)==469843 and t.p.between(0,1).all() and (td["base"]==t.is_fraud).all()
new=td[winner].astype(int)
changed=t.is_fraud.ne(new)
candidate=t[["ID"]].assign(is_fraud=new)
dest=out/"submission_structural36_day_ready.csv"
candidate.to_csv(dest,index=False)
changes=t.loc[changed,["ID","p","is_fraud"]].rename(columns={"is_fraud":"old_is_fraud"}).copy()
changes["new_is_fraud"]=new[changed]
changes["rule"]=np.where(new[changed],"add","drop")
changes.to_csv(out/"changed_ids.csv",index=False)
check=pd.read_csv(dest)
pd.testing.assert_frame_equal(check,candidate)
assert check.ID.equals(old.ID) and set(check.is_fraud)=={0,1} and set(changes.ID)==set(check.ID[check.is_fraud!=old.is_fraud])
r=dict(selected=winner,pooled=pooled,quarters=quarters,historical_scan=int(max(sc)),best_threshold=float(thresholds[sc.argmax()]),test_baseline_mismatches=0,changes=changes.rule.value_counts().to_dict(),flagged=int(new.sum()),sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
(out/"results.json").write_text(json.dumps(r,indent=2))
print(winner,pooled, {q:m[winner]["delta"] for q,m in quarters.items()},r["changes"],r["flagged"],r["sha256"])
