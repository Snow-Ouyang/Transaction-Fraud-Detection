from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
source=HERE.parent/"main_episode_envelope_20261113/experiment.py"
env={"__file__":str(source)}
exec(source.read_text(encoding="utf-8-sig").split('train=previous["load"]')[0],env)
load=env["previous"]["load"]
score=env["previous"]["previous"].baseline["score"]

def evaluate(g,ref):
    _,old,deleted=env["inspect"](g,ref,[])
    base=old & ~g.ID.isin(deleted.ID)
    a=g[g.p.ge(.99)].groupby(["pid","day"]).size().rename("n").reset_index()
    c=pd.concat([a,a.assign(day=a.day-1)]).groupby(["pid","day"]).n.sum().reset_index()
    top=c[c.n.ge(3)&c.n.eq(c.groupby("pid").n.transform("max"))]
    peaks=top.groupby("pid").day.agg(["size","min","max"])
    n=g.pid.map(peaks["size"]).fillna(0)
    first=g.pid.map(peaks["min"])
    adj=n.eq(2)&g.pid.map(peaks["max"]).sub(first).eq(1)
    outside=adj & ~g.day.sub(first).between(0,2)
    removed=base & outside & g.p.lt(.5)
    groups={"too_few":n.eq(0),"adjacent_tie":adj,"other_tie":n.gt(1)&~adj}
    report={"groups":{k:int((base&m).sum()) for k,m in groups.items()},
            "outside_flagged":int((base&outside).sum()),"removed":int(removed.sum())}
    if "export_label" in g:
        report.update(score(base&~removed,g.export_label.eq(1),base))
    changed=g.loc[removed,["ID","p","day"]].assign(first_day=first[removed].astype(int),previous=1,new=0)
    return report,base,changed

train=load("Train")
fraud=train[train.export_label.eq(1)]
dates=pd.to_datetime(train.ts,unit="s")
historical=json.loads((source.parent/"results.json").read_text())
result={}
for name,period in [("halves",dates.dt.year.astype(str)+"H"+((dates.dt.month-1)//6+1).astype(str)),("quarters",dates.dt.to_period("Q").astype(str))]:
    result[name]={}
    for k,g in train.groupby(period):
        r,_,_=evaluate(g,fraud[period.loc[fraud.index].ne(k)])
        assert r["score"]-r["delta"]==historical[name][k]["full"]["score"]
        result[name][k]=r

t=load("Test")
result["test"],base,changes=evaluate(t,fraud)
old=pd.read_csv(ROOT/"outputs/submission_main_episode_envelope_20261113/submission_full_ready.csv")
assert old.ID.is_unique and set(old.ID)==set(t.ID) and np.array_equal(old.set_index("ID").loc[t.ID,"is_fraud"],base)
assert sum(result["test"]["groups"].values())==236
gain=sum(v["delta"] for v in result["halves"].values())
if len(changes) and gain>0:
    folder=ROOT/"outputs/submission_adjacent_ties_20261113"
    folder.mkdir(exist_ok=True)
    dest=folder/"submission_adjacent_ties_ready.csv"
    out=old.copy()
    out.loc[out.ID.isin(changes.ID),"is_fraud"]=0
    assert set(out.ID[out.is_fraud.ne(old.is_fraud)])==set(changes.ID)
    out.to_csv(dest,index=False)
    pd.testing.assert_frame_equal(pd.read_csv(dest),out)
    changes.to_csv(folder/"changed_ids.csv",index=False)
    result["sha256"]=hashlib.sha256(dest.read_bytes()).hexdigest()
(HERE/"results.json").write_text(json.dumps(result,indent=2))
print("windows",[(k,v["removed_fp"],v["new_fn"],v["delta"]) for group in ["halves","quarters"] for k,v in result[group].items()])
print("test",result["test"])
