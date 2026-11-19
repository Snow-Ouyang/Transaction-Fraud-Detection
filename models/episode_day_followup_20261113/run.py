from pathlib import Path
import sys, json, hashlib
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"day_consistency36_20261113"))
from evaluate import decide, score
EXPORT=ROOT/"outputs/submission_structural_episode_20261110/probability_exports"

def load(split):
    table=pd.read_pickle(HERE.parent/"day_consistency36_20261113"/f"{split}_keys.pkl")
    name="oof_abl_G2_offprox_train.csv.gz" if split=="Train" else "te_abl36_probabilities.csv"
    probs=pd.read_csv(EXPORT/name,float_precision="round_trip").rename(columns={"oof_p":"p","is_fraud":"export_label"})
    assert table.ID.is_unique and probs.ID.is_unique and set(table.ID)==set(probs.ID)
    g=table.merge(probs,on="ID",validate="one_to_one")
    assert g.p.between(0,1).all()
    if split=="Train":
        assert g.is_fraud.eq(g.export_label).all()
    g["day"]=g.ts//86400
    g["base"]=decide(g)["both"].values
    return g

def rules(g):
    g=g.copy()
    group=[g.pid,g.day]
    count=g.base.groupby(group).transform("sum")
    mixed=count.gt(0)&count.lt(g.base.groupby(group).transform("size"))
    p=g.p.clip(1e-15,1-1e-15)
    logodds=np.log(p/(1-p)).groupby(group).transform("mean")
    add=mixed & logodds.ge(-np.log(30)) & ~g.base
    anchors=g[g.p.ge(.99)]
    daily=anchors.groupby(["pid","day"]).size().rename("hits").reset_index()
    prior=daily.copy()
    prior.day-=1
    pairs=pd.concat([daily,prior]).groupby(["pid","day"],as_index=False).hits.sum()
    top=pairs[pairs.hits.eq(pairs.groupby("pid").hits.transform("max")) & pairs.hits.ge(3)]
    top=top[~top.pid.duplicated(keep=False)].set_index("pid")
    start=g.pid.map(top.day)
    anchored=anchors[anchors.day.sub(anchors.pid.map(top.day)).isin([0,1])]
    bounds=anchored.groupby("pid").ts.agg(["min","max"])
    offset=g.day-start
    peak=g.p.groupby(group).transform("max")
    far=((offset < -7)|(offset > 8)) & peak.lt(.99)
    times=g.ts.where(g.base)
    left=(offset.eq(-1) & (g.pid.map(bounds["max"])-times.groupby(group).transform("max")).gt(60*3600))
    right=(offset.eq(2) & (times.groupby(group).transform("min")-g.pid.map(bounds["min"])).gt(60*3600))
    edge=(left|right)&peak.lt(.50)
    return pd.DataFrame(dict(base=g.base,event=g.base&~(far|edge),aggregate=g.base|add,both=(g.base|add)&~(far|edge),far=g.base&far,edge=g.base&edge),index=g.index)

def summarize(d,g):
    return {k:score(d[k],g.is_fraud.eq(1),d.base) for k in ["base","event","aggregate","both"]}

g=load("Train")
quarters=pd.to_datetime(g.ts,unit="s").dt.to_period("Q")
qresults={}
pieces=[]
for q,idx in quarters.groupby(quarters).groups.items():
    subset=g.loc[idx]
    d=rules(subset)
    qresults[str(q)]=summarize(d,subset)
    pieces.append(d)
oof=pd.concat(pieces).reindex(g.index)
pooled=summarize(oof,g)
assert pooled["base"]["score"]==528600
for k in pooled:
    assert pooled[k]["delta"]==sum(v[k]["delta"] for v in qresults.values())
sensitivity=summarize(rules(g),g)
best=max(pooled,key=lambda k:pooled[k]["score"])
t=load("Test")
old=pd.read_csv(ROOT/"outputs/submission_structural36_day_20261113/submission_structural36_day_ready.csv")
assert old.ID.is_unique and set(old.ID)==set(t.ID)
old_flags=old.set_index("ID").is_fraud
assert t.ID.map(old_flags).eq(t.base).all()
td=rules(t)
test={k:{"added":int((td[k]&~t.base).sum()),"removed":int((~td[k]&t.base).sum())} for k in pooled}
detail={k:{"removed_fp":int((oof[k]&g.is_fraud.eq(0)).sum()),"new_fn":int((oof[k]&g.is_fraud.eq(1)).sum()),"test_removed":int(td[k].sum())} for k in ["far","edge"]}
out=dict(selected=best,pooled=pooled,quarters=qresults,whole_period=sensitivity,test=test,event_parts=detail)
if best!="base":
    folder=ROOT/"outputs/submission_episode_day_followup_20261113"
    folder.mkdir(exist_ok=True)
    flag=td[best].astype(int).set_axis(t.ID)
    new=old.assign(is_fraud=old.ID.map(flag))
    dest=folder/"submission_episode_day_ready.csv"
    new.to_csv(dest,index=False)
    pd.testing.assert_frame_equal(pd.read_csv(dest),new)
    changes=new[new.is_fraud.ne(old.is_fraud)].copy()
    changes["previous"]=old.loc[changes.index,"is_fraud"]
    changes.to_csv(folder/"changed_ids.csv",index=False)
    assert len(changes)==sum(test[best].values())
    out["sha256"]=hashlib.sha256(dest.read_bytes()).hexdigest()
(HERE/"results.json").write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k!="quarters"},indent=2))
print({q:v[best]["delta"] for q,v in qresults.items()})
