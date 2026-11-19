from pathlib import Path
import sys,json,hashlib
import pandas as pd
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(HERE.parent/"episode_routine_edge_20261113"))
import run as previous

def load(split):
    g=previous.load(split)
    raw=pd.read_csv(ROOT/f"fraud{split}.csv",usecols=["ID","first","last","street","dob"])
    raw["dob"]=pd.to_datetime(raw.dob,format="mixed").dt.strftime("%Y-%m-%d")
    raw["person"]=pd.util.hash_pandas_object(raw[["first","last","street","dob"]],index=False)
    return g.merge(raw[["ID","person"]],on="ID",validate="one_to_one")

def edge_candidates(g,base):
    high=g[g.p.ge(.99)].groupby(["pid","day"]).size().rename("hits").reset_index()
    shifted=high.assign(day=high.day-1)
    pairs=pd.concat([high,shifted]).groupby(["pid","day"]).hits.sum().reset_index()
    top=pairs[pairs.hits.ge(3)&pairs.hits.eq(pairs.groupby("pid").hits.transform("max"))]
    start=top[~top.pid.duplicated(False)].set_index("pid").day
    peak=g.groupby(["pid","day"]).p.transform("max")
    return base & peak.lt(.5) & (g.day-g.pid.map(start)).isin([-1,2])

def evaluate(g,frauds):
    base=previous.baseline["rules"](g)["both"]
    keys=[g.pid,g.day]
    gr=base.groupby(keys)
    pos=g.p.ge(.01)
    seed=gr.transform("all") & gr.transform("size").ge(2) & pos.groupby(keys).transform("sum").eq(1) & pos & g.p.lt(.99)
    edge=edge_candidates(g,base)
    match=pd.Series(False,index=g.index)
    normal={c:t.sort_values("day") for c,t in g[g.p.lt(.01)].groupby("category")}
    for row in g[seed|edge].itertuples():
        ref=normal.get(row.category)
        if ref is None: continue
        dates=ref.day.values
        sub=ref.iloc[dates.searchsorted(row.day-7):dates.searchsorted(row.day+7,side="right")]
        n=sub.loc[sub.person.ne(row.person),"amt"]
        f=frauds.loc[frauds.category.eq(row.category)&frauds.person.ne(row.person),"amt"]
        if len(n)<100 or len(f)<30: continue
        rank=(n.lt(row.amt).sum()+.5*n.eq(row.amt).sum())/len(n)
        def mass(values):
            return (values.between(row.amt/1.25,row.amt*1.25).sum()+.5)/(len(values)+1)
        match.at[row.Index]=.1<=rank<=.9 and mass(n)>=4*mass(f)
    a=(match&seed).groupby(keys).transform("any")
    b=match&edge
    flags={"base":base,"day":base&~a,"edge":base&~b,"both":base&~(a|b)}
    report={"eligible_day_seeds":int(seed.sum()),"eligible_edges":int(edge.sum())}
    for name,v in flags.items():
        removed=base&~v
        m={"removed":int(removed.sum()),"days":len(g.loc[removed,["pid","day"]].drop_duplicates())}
        if "export_label" in g:
            y=g.export_label.eq(1)
            m.update(previous.baseline["score"](v,y,base))
            m["lost_fraud_days"]=len(g.loc[removed&y,["pid","day"]].drop_duplicates())
        report[name]=m
    return report,flags

train=load("Train")
fraud=train[train.export_label.eq(1)]
dt=pd.to_datetime(train.ts,unit="s")
out={}
for name,partition in [("halves",dt.dt.year.astype(str)+"H"+((dt.dt.month-1)//6+1).astype(str)),("quarters",dt.dt.to_period("Q").astype(str))]:
    out[name]={}
    for period,sub in train.groupby(partition):
        ref=fraud[partition.loc[fraud.index].ne(period)]
        out[name][period]=evaluate(sub,ref)[0]
assert sum(r["base"]["score"] for r in out["quarters"].values())==528820
gains={k:sum(r[k]["delta"] for r in out["halves"].values()) for k in ["base","day","edge","both"]}
winner=max(gains,key=gains.get)
t=load("Test")
out["test"],flags=evaluate(t,fraud)
old=pd.read_csv(previous.champion_path)
assert old.ID.is_unique and set(old.ID)==set(t.ID) and np.array_equal(old.set_index("ID").loc[t.ID,"is_fraud"],flags["base"])
out["selected"]=winner
if gains[winner]>0 and out["test"][winner]["removed"]:
    folder=ROOT/"outputs/submission_dual_amount_20261113"
    folder.mkdir(exist_ok=True)
    dest=folder/"submission_dual_amount_ready.csv"
    new=old.assign(is_fraud=flags[winner].astype(int).set_axis(t.ID).loc[old.ID].values)
    new.to_csv(dest,index=False)
    pd.testing.assert_frame_equal(pd.read_csv(dest),new)
    changes=new[new.is_fraud.ne(old.is_fraud)].assign(previous=1)
    assert len(changes)==out["test"][winner]["removed"]
    changes.to_csv(folder/"changed_ids.csv",index=False)
    out["sha256"]=hashlib.sha256(dest.read_bytes()).hexdigest()
(HERE/"results.json").write_text(json.dumps(out,indent=2))
for group in ["halves","quarters"]:
    print(group,{p:[(r[k]["removed_fp"],r[k]["new_fn"],r[k]["lost_fraud_days"],r[k]["delta"]) for k in ["day","edge","both"]] for p,r in out[group].items()})
print(winner,out["test"])
