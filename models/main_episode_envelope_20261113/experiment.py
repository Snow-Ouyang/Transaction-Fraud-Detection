from pathlib import Path
import json
import hashlib
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
source=HERE.parent/"dual_amount_20261113/experiment.py"
previous={"__file__":str(source)}
exec(source.read_text(encoding="utf-8-sig").split('train=load("Train")')[0],previous)

def inspect(g,ref,special):
    _,flags=previous["evaluate"](g,ref)
    base=flags["edge"]
    anchors=g[g.p.ge(.99)]
    counts=anchors.groupby(["pid","day"]).size().rename("n").reset_index()
    pairs=pd.concat([counts,counts.assign(day=counts.day-1)]).groupby(["pid","day"]).n.sum().reset_index()
    top=pairs[pairs.n.eq(pairs.groupby("pid").n.transform("max")) & pairs.n.ge(3)]
    start=g.pid.map(top[~top.pid.duplicated(False)].set_index("pid").day)
    offset=g.day-start
    inside=offset.isin([0,1])
    bounds=g[inside & g.p.ge(.99)].groupby("pid").ts.agg(["min","max"])
    span=(np.maximum(g.ts,g.pid.map(bounds["max"]))-np.minimum(g.ts,g.pid.map(bounds["min"])))/3600
    full=base & start.notna() & ~inside
    protect=full & offset.isin([-1,2]) & span.le(72)
    border=(g.day-g.day.min()<3)|(g.day.max()-g.day<3)|start.eq(g.day.min())|(start+1).eq(g.day.max())
    result={}
    for key,removed in [("full",full),("guard",full & ~protect)]:
        stats=dict(removed=int(removed.sum()),persons=int(g.loc[removed,"pid"].nunique()),border_removed=int((removed&border).sum()))
        if "export_label" in g:
            stats.update(previous["previous"].baseline["score"](base&~removed,g.export_label.eq(1),base))
            stats["border_new_fn"]=int((removed&border&g.export_label.eq(1)).sum())
        result[key]=stats
    result["protected"]=int(protect.sum())
    if "export_label" in g:
        sample=g.person.isin(special)&g.export_label.eq(1)
        result["three_day"]=[dict(person=str(pid),frauds=len(ix),baseline_flagged=int(base.loc[ix].sum()),located=int(start.loc[ix].notna().sum()),full_removed=int(full.loc[ix].sum()),guard_removed=int((full&~protect).loc[ix].sum())) for pid,ix in g[sample].groupby("person").groups.items()]
    detail=g.loc[full,["ID","p"]].assign(day_offset=offset[full].astype(int),span_hours=span[full],protected=protect[full],observation_edge=border[full])
    return result,base,detail

train=previous["load"]("Train")
fraud=train[train.export_label.eq(1)]
days=fraud.groupby("person").day.agg(["min","max"])
special=days.index[days["max"]-days["min"]==2]
assert len(special)==4
dt=pd.to_datetime(train.ts,unit="s")
out={}
historical=json.loads((source.parent/"results.json").read_text())
for name,groups in [("halves",dt.dt.year.astype(str)+"H"+((dt.dt.month-1)//6+1).astype(str)),("quarters",dt.dt.to_period("Q").astype(str))]:
    out[name]={}
    for k,g in train.groupby(groups):
        r,_,_=inspect(g,fraud[groups.loc[fraud.index].ne(k)],special)
        assert r["full"]["score"]-r["full"]["delta"]==historical[name][k]["edge"]["score"]
        out[name][k]=r
test=previous["load"]("Test")
out["test"],base,detail=inspect(test,fraud,special)
old=pd.read_csv(ROOT/"outputs/submission_dual_amount_20261113/submission_dual_amount_ready.csv")
assert old.ID.is_unique and test.ID.is_unique and set(old.ID)==set(test.ID) and np.array_equal(old.set_index("ID").loc[test.ID,"is_fraud"],base)
dest=ROOT/"outputs/submission_main_episode_envelope_20261113"
dest.mkdir(exist_ok=True)
detail.to_csv(dest/"changed_ids.csv",index=False)
hashes={}
for key,changes in [("full",detail),("guard",detail[~detail.protected])]:
    new=old.copy()
    new.loc[new.ID.isin(changes.ID),"is_fraud"]=0
    assert set(new.ID[new.is_fraud.ne(old.is_fraud)])==set(changes.ID)
    file=dest/f"submission_{key}_ready.csv"
    new.to_csv(file,index=False)
    pd.testing.assert_frame_equal(pd.read_csv(file),new)
    hashes[key]=hashlib.sha256(file.read_bytes()).hexdigest()
out["sha256"]=hashes
(HERE/"results.json").write_text(json.dumps(out,indent=2))
for name in ("halves","quarters"):
    print(name,[(k,[(v[b]["removed"],v[b]["delta"],v[b]["new_fn"],v[b]["border_removed"]) for b in ["full","guard"]]) for k,v in out[name].items()])
print("three_day",[a for v in out["halves"].values() for a in v["three_day"]])
print("test",out["test"])
