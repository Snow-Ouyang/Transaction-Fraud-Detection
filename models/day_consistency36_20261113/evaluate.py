"""Evaluate predeclared rules against the paired baseline, with row-level OOF alignment."""
from replay import HERE, ROOT, np, pd, json

def decide(g):
    base=g.p.ge(.01)
    day=[g.pid,g.ts//86400]
    count=base.groupby(day).transform("sum")
    size=base.groupby(day).transform("size")
    peak=g.p.groupby(day).transform("max")
    mixed=count.gt(0) & count.lt(size)
    add=mixed & peak.ge(.50) & ~base
    drop=mixed & count.eq(1) & peak.lt(.10) & base
    return {"base":base,"add":base|add,"drop":base&~drop,"both":(base|add)&~drop}

def score(f,y,base):
    tp=int((f&y).sum())
    fn=int((~f&y).sum())
    fp=int((f&~y).sum())
    masks=[f&~base&y,f&~base&~y,~f&base&~y,~f&base&y]
    saved,added,removed,lost=[int(m.sum()) for m in masks]
    delta=150*(saved-lost)+5*(removed-added)
    return dict(score=50*tp-100*fn-5*fp,fn=fn,fp=fp,saved_fn=saved,added_fp=added,removed_fp=removed,new_fn=lost,delta=delta)

def main():
    g=pd.read_pickle(HERE/"Train_keys.pkl")
    q=pd.to_datetime(g.ts,unit="s").dt.to_period("Q")
    g["p"]=np.nan
    for b,quarter in enumerate(sorted(q.unique())):
        g.loc[q==quarter,"p"]=np.load(HERE/f"prob_{b}.npy")
    raw=pd.read_csv(ROOT/"fraudTrain.csv",usecols=["ID","unix_time","is_fraud"]).set_index("ID")
    assert g.ID.is_unique and len(raw)==len(g)==1402996
    assert np.array_equal(raw.loc[g.ID,"is_fraud"],g.is_fraud) and np.array_equal(raw.loc[g.ID,"unix_time"],g.ts)
    assert g.p.between(0,1).all() and g.is_fraud.sum()==10593
    dec=decide(g)
    y=g.is_fraud.eq(1)
    pooled={k:score(v,y,dec["base"]) for k,v in dec.items()}
    quarters={}
    for quarter in sorted(q.unique()):
        ix=q==quarter
        quarters[str(quarter)]={k:score(v[ix],y[ix],dec["base"][ix]) for k,v in dec.items()}
    for k,m in pooled.items():
        assert m["delta"]==m["score"]-pooled["base"]["score"]==sum(v[k]["delta"] for v in quarters.values())
    thresholds=np.unique(np.quantile(g.p,np.linspace(.97,.9995,600)))
    order=np.argsort(g.p.to_numpy())
    labels=y.to_numpy()[order]
    prefix=np.r_[0,labels.cumsum()]
    index=np.searchsorted(g.p.to_numpy()[order],thresholds)
    fn=prefix[index]
    tp=labels.sum()-fn
    fp=len(g)-index-tp
    scores=50*tp-100*fn-5*fp
    i=int(scores.argmax())
    best=max(pooled,key=lambda k:pooled[k]["score"])
    result=dict(pooled=pooled,quarters=quarters,selected=best,historical_scan_score=int(scores[i]),historical_scan_threshold=float(thresholds[i]),recorded_scan_score=528010)
    g[["ID","p"]].to_pickle(HERE/"oof_by_id.pkl")
    t=pd.read_pickle(HERE/"Test_keys.pkl")
    t["p"]=np.load(HERE/"prob_6.npy")
    td=decide(t)
    old=pd.read_csv(ROOT/"outputs/submission_structural_episode_20261110/submission_structural36_ready.csv")
    assert t.ID.is_unique and old.ID.is_unique and set(t.ID)==set(old.ID) and len(t)==469843
    aligned=old.set_index("ID").loc[t.ID,"is_fraud"].to_numpy()
    mismatch=int((aligned!=td["base"].to_numpy()).sum())
    result["test_baseline_disagreement"]=mismatch
    result["test_changes"]={k:{"add":int((v&~td["base"]).sum()),"drop":int((~v&td["base"]).sum())} for k,v in td.items()}
    if mismatch==0 and best!="base":
        old["is_fraud"]=td[best].set_axis(t.ID).loc[old.ID].to_numpy(dtype=int)
        dest=HERE/"submission_structural36_day_ready.csv"
        old.to_csv(dest,index=False)
        pd.testing.assert_frame_equal(pd.read_csv(dest),old)
    (HERE/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
if __name__=="__main__":
    main()
