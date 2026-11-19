"""Paired retrospective evaluation of the single preregistered edge correction."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
source = HERE.parent / "episode_day_followup_20261113/run.py"
# Load the historical definitions without running their top-level experiment.
baseline = {"__file__": str(source)}
exec(source.read_text(encoding="utf-8-sig").split('g=load("Train")')[0], baseline)
champion_path = ROOT / "outputs/submission_episode_day_followup_20261113/submission_episode_day_ready.csv"

def load(split):
    g = baseline["load"](split)
    raw = pd.read_csv(ROOT / f"fraud{split}.csv", usecols=["ID","amt","category"])
    g = g.merge(raw,on="ID",validate="one_to_one")
    assert len(g)==len(raw) and g.amt.gt(0).all()
    g["clock"] = g.ts % 86400
    return g

def matches(row, reference):
    dt = (reference.clock-row.clock).abs()
    return (reference.category.eq(row.category)
            & reference.amt.between(row.amt/1.5,row.amt*1.5)
            & (np.minimum(dt,86400-dt)<=7200))

def evaluate_window(g):
    flags = baseline["rules"](g)["both"]
    revised = flags.copy()
    n_edge = n_routine = veto = 0
    for _,p in g.groupby("pid",sort=False):
        high = p[p.p.ge(.99)]
        counts = high.day.value_counts()
        if counts.empty:
            continue
        starts = np.union1d(counts.index,counts.index-1)
        hits = counts.reindex(starts,fill_value=0).values+counts.reindex(starts+1,fill_value=0).values
        best = starts[hits==hits.max()]
        if len(best)!=1 or hits.max()<3:
            continue
        offset = p.day-best[0]
        candidate = p[offset.isin([-1,2]) & flags.loc[p.index] & p.p.groupby(p.day).transform("max").lt(.5)]
        if candidate.empty:
            continue
        n_edge+=len(candidate)
        routine = p[p.p.lt(.01) & ((offset < -7)|(offset > 8))]
        anchors = high[high.day.between(best[0],best[0]+1)]
        for row in candidate.itertuples():
            if routine.loc[matches(row,routine),"day"].nunique()<2:
                continue
            n_routine+=1
            if matches(row,anchors).any():
                veto+=1
                continue
            revised.at[row.Index]=False
    removed = flags & ~revised
    r=dict(eligible=n_edge,routine_match=n_routine,anchor_veto=veto,removed=int(removed.sum()),
           changed_days=len(g.loc[removed,["pid","day"]].drop_duplicates()))
    assert r["removed"]==n_routine-veto
    if "export_label" in g:
        y=g.export_label.eq(1)
        r["baseline"]=baseline["score"](flags,y,flags)
        r["candidate"]=baseline["score"](revised,y,flags)
    return flags,revised,r

def partition(g,period):
    t=pd.to_datetime(g.ts,unit="s")
    groups=t.dt.to_period("Q").astype(str) if period=="quarters" else t.dt.year.astype(str)+"H"+((t.dt.month-1)//6+1).astype(str)
    return {str(k):evaluate_window(v)[2] for k,v in g.groupby(groups)}

if __name__=="__main__":
    train=load("Train")
    result={key:partition(train,key) for key in ("halves","quarters")}
    assert sum(r["baseline"]["score"] for r in result["quarters"].values())==528820
    gain=sum(r["candidate"]["delta"] for r in result["halves"].values())
    test=load("Test")
    base,new,diag=evaluate_window(test)
    old=pd.read_csv(champion_path)
    oldflags=old.set_index("ID").is_fraud
    assert old.ID.is_unique and set(old.ID)==set(test.ID) and oldflags.loc[test.ID].eq(base.values).all()
    result["test"]=diag
    if gain>0 and diag["removed"]:
        folder=ROOT/"outputs/submission_episode_routine_edge_20261113"
        folder.mkdir(exist_ok=True)
        candidate=old.assign(is_fraud=new.astype(int).set_axis(test.ID).loc[old.ID].values)
        dest=folder/"submission_routine_edge_ready.csv"
        candidate.to_csv(dest,index=False)
        pd.testing.assert_frame_equal(candidate,pd.read_csv(dest))
        changes=candidate.loc[candidate.is_fraud.ne(old.is_fraud)].copy()
        assert len(changes)==diag["removed"]
        changes.assign(previous=1).to_csv(folder/"changed_ids.csv",index=False)
        result["candidate_sha256"]=hashlib.sha256(dest.read_bytes()).hexdigest()
    (HERE/"results.json").write_text(json.dumps(result,indent=2))
    for key in ("halves","quarters"):
        for k,v in result[key].items():
            print(k,v["eligible"],v["routine_match"],v["anchor_veto"],v["candidate"])
    print("test",diag)
