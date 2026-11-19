"""Audit consecutive calendar-day support using only unlabeled anchor counts to pick dates."""
from audit import a, folder, Path, np, pd, json
out = {}
for split,g in a.groupby("split"):
    g=g.copy()
    g["day"]=g.unix_time//86400
    g["anchor"]=g.cd.lt(50)
    pred=pd.read_csv(folder/"submission_structural36_ready.csv").set_index("ID").is_fraud if split=="Test" else None
    chosen=pd.Series(False,index=g.index)
    decisive=chosen.copy()
    for _,person in g.groupby("pid"):
        v=person.loc[person.anchor,"day"].value_counts()
        if v.empty:
            continue
        starts=np.union1d(v.index,v.index-1)
        n=v.reindex(starts,fill_value=0).values+v.reindex(starts+1,fill_value=0).values
        best=starts[n==n.max()]
        chosen.loc[person.index]=person.day.isin(np.union1d(best,best+1))
        decisive.loc[person.index]=len(best)==1 and n.max()>=3
    outside=~chosen & decisive & ~g.anchor
    if split=="Train":
        pos=g[g.is_fraud==1].groupby("pid").day
        out[split]={"true_day_span":(pos.max()-pos.min()).value_counts().to_dict(),"outside_decisive_fraud":int(g.loc[outside,"is_fraud"].sum()),"outside_decisive_normal":int((outside & g.is_fraud.eq(0)).sum()),"outside_decisive_near":{}}
        from audit import proximity,counts
        near=proximity(g,g.anchor)
        out[split]["outside_decisive_near"]=counts(g,outside & near)
        by=g[g.is_fraud==1].groupby("pid").day
        lo=g.pid.map(by.min());hi=g.pid.map(by.max())
        on=g.day.between(lo,hi)
        out[split]["on_true_days"]=counts(g,on)
    else:
        out[split]={"flagged_outside_decisive":int((outside & g.ID.map(pred).eq(1)).sum())}
print(out)
Path(__file__).with_name("day_results.json").write_text(json.dumps(out,indent=2)+"\n")
