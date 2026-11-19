import numpy as np
import pandas as pd
import json
from envelope import HERE,augment,day_table,candidates
from evaluate_envelope import metrics
from scipy.special import logsumexp

def truth_events(reference):
    events=reference[reference.y.eq(1)].groupby("person").agg(first=("day","min"),last=("day","max"),n=("day","size"))
    events["span"]=events["last"]-events["first"]+1
    return events

def prior_table(events):
    counts=np.zeros((3,30),int)
    np.add.at(counts,(events.span.to_numpy()-1, np.minimum(events.n,30)-1),1)
    return counts

def prep(g):
    days=day_table(g)
    prepared=[]
    for pid,d in days.groupby("person",sort=False):
        d=d.reset_index(drop=True)
        opts=np.array(candidates(d),dtype=int).reshape(-1,2)
        if len(opts)==0:raise ValueError("No feasible solution")
        s,e=opts.T;inc=s>=0
        dates=d.day.to_numpy()
        spans=np.zeros(len(opts),int); spans[inc]=dates[e[inc]]-dates[s[inc]]+1
        c=np.r_[0,np.cumsum(d.n.values)]
        ns=np.zeros(len(opts),int);ns[inc]=c[e[inc]+1]-c[s[inc]]
        l=np.r_[0,np.cumsum(d.total.values)]
        z=np.zeros(len(opts));z[inc]=l[e[inc]+1]-l[s[inc]]
        prepared.append((pid,d,opts,spans,ns,z))
    return prepared

def marg(opts,z,length):
    inc=opts[:,0]>=0
    s,e=opts[inc].T
    a=np.zeros(length+1)
    w=np.exp(z-logsumexp(z))[inc]
    np.add.at(a,s,w);np.add.at(a,e+1,-w)
    return np.clip(a.cumsum()[:-1],0,1)

def models(g,reference,axis):
    prepared=prep(g)
    counts=prior_table(reference)
    records=[]
    for pid,d,opts,spans,ns,z in prepared:
        # Reference personal fraud data excluded even if same person occurs outside window.
        local=counts
        if pid in reference.index:
            r=reference.loc[pid]
            local=counts.copy()
            local[int(r.span)-1,min(int(r.n),30)-1]-=1
        mandatory=(spans>0).all()
        base=marg(opts,z,len(d))
        weights={"baseprob":z}
        if mandatory:
            weights["duration"]=z+np.log(local.sum(axis=1)[spans-1]+1.)
            weights["joint"]=z+np.log(local[spans-1,np.minimum(ns,30)-1]+1.)
        else:
            weights["duration"]=weights["joint"]=z
        parts={k:marg(opts,w,len(d)) for k,w in weights.items()}
        parts["compulsory"]=mandatory
        records.append(d[["person","day"]].assign(**parts))
    out=g.merge(pd.concat(records,ignore_index=True),on=["person","day"],validate="many_to_one")
    for k in ["duration","joint","baseprob"]:
        out[k+"_score"]=out[k]
        out[k]=out[k]>=1/31
    return out

def run():
    tr=augment(pd.read_parquet(HERE/"Train.parquet"))
    te=augment(pd.read_parquet(HERE/"Test.parquet"))
    results={}
    for axis,ds in [("half",tr),("quarter",tr),("half",te)]:
        for period,g in ds.groupby(axis):
            ref=truth_events(tr[tr[axis].ne(period)] if ds is tr else tr)
            f=models(g,ref,axis)
            en=pd.read_parquet(HERE/f"envelope_{period}.parquet",columns=["ID","cost_rule","mandatory"]).set_index("ID")
            assert np.array_equal(f.baseprob,en.loc[f.ID,"cost_rule"])
            f["prune"]=f.baseprob & (f["flag_"+axis] | f.ID.map(en.mandatory))
            res={}
            for k in ["duration","joint","prune","baseprob"]:
                if ds is tr:
                    res[k]=metrics(f,k,"flag_"+axis)
                    res[k]["vs_envelope"]=metrics(f,k,"baseprob")["delta"]
                else:
                    res[k]={"added":int((f[k]&~f.flag_half).sum()),"removed":int((~f[k]&f.flag_half).sum()),"vs_envelope_rows":int((f[k]!=f.baseprob).sum())}
            results[period]=res
            f[["ID","person","day","y","p","flag_"+axis,"baseprob","duration","joint","prune","duration_score","joint_score"]].to_parquet(HERE/f"prior_{period}.parquet",index=False)
            print(period,{k:(v.get("delta",v),v.get("lost")) for k,v in res.items()},flush=True)
    (HERE/"prior_results.json").write_text(json.dumps(results,indent=2))
if __name__=="__main__":run()
