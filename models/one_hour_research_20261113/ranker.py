"""Conditional logit on feasible per-person intervals, with fixed exposure scales."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from envelope import HERE,augment
from priors import prep,marg
from evaluate_envelope import metrics

@dataclass
class Unit:
    person: int
    days: pd.DataFrame
    opts: np.ndarray
    offset: np.ndarray
    x: np.ndarray
    target: int

def make(g,score_col=None):
    g=g.copy()
    if score_col is not None:g["logit"]=g.logit+.5*g[score_col]
    g["night"]=(g.ts%86400<=4*3600-1)|(g.ts%86400>=22*3600)
    g["hi"]=g.p.ge(.99);g["weak"]=g.p.lt(.01)
    agg=g.groupby(["person","day"],sort=True).agg(t0=("ts","min"),t1=("ts","max"),night=("night","sum"),high=("hi","sum"),weak=("weak","sum"),catn=("rank","nunique"),maxp=("p","max"))
    units=[]
    for pid,d,opt,span,n,offset in prep(g):
        s,e=opt.T;inc=s>=0
        a=agg.loc[pid].loc[d.day]
        si=s[inc];ei=e[inc]
        dur=(a.t1.values[ei]-a.t0.values[si])/3600
        x=np.zeros((len(opt),19))
        x[inc,0]=1
        x[inc,1:4]=np.eye(3)[span[inc]-1]
        x[inc,4]=n[inc]/10
        x[inc,5]=np.abs(n[inc]-10)/5
        x[inc,6]=dur/48
        x[inc,7]=np.minimum(np.abs(dur-46),48)/8
        x[inc,8]=np.minimum(np.abs(dur-46),8)/2
        x[inc,9]=(a.t0.values[si]%86400)/86400
        x[inc,10]=(a.t1.values[ei]%86400)/86400
        for j,col in [(11,"night"),(12,"high"),(13,"weak"),(14,"catn")]:
            cs=np.r_[0,np.cumsum(a[col].values)]
            x[inc,j]=(cs[ei+1]-cs[si])/np.maximum(n[inc],1)
        x[inc,15]=(d.hi.values[si]-d.lo.values[si])/7
        x[inc,16]=(d.hi.values[ei]-d.lo.values[ei])/7
        x[inc,17]=(a.t0.values[si]%86400<4*3600)
        x[inc,18]=(a.t1.values[ei]%86400>=22*3600)
        truth=np.flatnonzero(d.y.values==1)
        z=(truth[0],truth[-1]) if len(truth) else (-1,-1)
        matches=np.flatnonzero((s==z[0])&(e==z[1]))
        units.append(Unit(pid,d,opt,offset,x,matches[0] if len(matches) else -1))
    return units

def fit(units):
    us=[u for u in units if len(u.opts)>1 and u.target>=0]
    sizes=[len(u.opts) for u in us];ix=np.r_[0,np.cumsum(sizes)[:-1]]
    x=np.concatenate([u.x for u in us]);z=np.concatenate([u.offset for u in us]);target=ix+np.array([u.target for u in us])
    xtarget=x[target].sum(axis=0)
    def objective(w):
        v=z+x@w
        shift=np.maximum.reduceat(v,ix)
        expv=np.exp(v-np.repeat(shift,sizes))
        total=np.add.reduceat(expv,ix)
        val=np.sum(np.log(total)+shift-v[target])+5*w@w
        grad=(expv/np.repeat(total,sizes))@x-xtarget+10*w
        return val,grad
    with threadpool_limits(limits=1):
        sol=minimize(objective,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options={"maxiter":120,"ftol":1e-11})
    assert sol.success,sol.message
    return sol.x

def apply(units,w):
    out=[]
    for u in units:
        post=marg(u.opts,u.offset+u.x@w,len(u.days))
        out.append(u.days[["person","day"]].assign(conditional_p=post))
    return pd.concat(out,ignore_index=True)

def run_axis(tr,te,axis,prefix="ranker",custom=None):
    sets={p:make(g) for p,g in tr.groupby(axis)}
    perf={}
    for period,g in list(tr.groupby(axis))+([("2025H2",te)] if axis=="half" else []):
        if period=="2025H2":
            train=[u for vs in sets.values() for u in vs]
            days=apply(make(g),fit(train))
        else:
            pool=[u for k,lst in sets.items() if k!=period for u in lst]
            tiles=[]
            for fold in range(4):
                w=fit([u for u in pool if int(u.person)%4!=fold])
                tiles.append(apply([u for u in sets[period] if int(u.person)%4==fold],w))
            days=pd.concat(tiles,ignore_index=True)
        f=g.merge(days,on=["person","day"],validate="many_to_one")
        f["conditional_rule"]=f.conditional_p.ge(1/31)
        if period!="2025H2":r=metrics(f,"conditional_rule","flag_"+axis)
        else:r={"added":int((f.conditional_rule&~f.flag_half).sum()),"removed":int((~f.conditional_rule&f.flag_half).sum())}
        perf[period]=r
        f[["ID","person","day","y","flag_"+axis,"conditional_p","conditional_rule"]].to_parquet(HERE/f"{prefix}_{period}.parquet",index=False)
        print(prefix,period,r,flush=True)
    return perf

if __name__=="__main__":
    tr=augment(pd.read_parquet(HERE/"Train.parquet"));te=augment(pd.read_parquet(HERE/"Test.parquet"))
    result=run_axis(tr,te,"half")
    result.update(run_axis(tr,te,"quarter"))
    (HERE/"ranker_results.json").write_text(json.dumps(result,indent=2))
