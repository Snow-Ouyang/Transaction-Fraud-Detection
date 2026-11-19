"""Validate optimized enumeration against a deliberately simple brute-force implementation."""
import json
import numpy as np
import pandas as pd
from envelope import HERE,candidates,day_table,augment
from priors import marg

def valid(normal,event):
    def ordered(d):
        return all((d.hi.values[:-1]<=d.lo.values[1:]) & (d.mx.values[:-1]<=d.mn.values[1:]))
    return (normal.hi-normal.lo<=1).all() and ordered(normal) and ordered(event)

def brute(d):
    options=[]
    for start in range(-1,len(d)):
        for end in ([-1] if start<0 else range(start,len(d))):
            if start>=0 and d.day.iat[end]-d.day.iat[start]>2:break
            mask=np.zeros(len(d),bool)
            if start>=0:mask[start:end+1]=1
            if valid(d[~mask],d[mask]):options.append((start,end))
    return options

def build():
    rng=np.random.default_rng(7406);ncheck=0;weights=0
    for it in range(500):
        n=rng.integers(1,13);date=np.cumsum(rng.integers(1,5,n))
        mi=rng.integers(0,4,n);ma=mi+rng.integers(0,3,n)
        if it%2==0:
            mi=np.sort(mi);ma=mi.copy()
        mn=rng.integers(0,2,n);mx=np.maximum(mn,rng.integers(0,2,n))
        if it%3==0:mn=np.sort(mn);mx=mn.copy()
        d=pd.DataFrame(dict(day=date,lo=mi,hi=ma,mn=mn,mx=mx))
        assert set(candidates(d))==set(brute(d))
        opts=np.array(candidates(d))
        if len(opts):
            v=rng.normal(size=len(opts))*20
            w=np.exp(v-v.max());w/=w.sum()
            explicit=np.zeros(n)
            for (s,e),value in zip(opts,w):
                if s>=0:explicit[s:e+1]+=value
            assert np.allclose(marg(opts,v,n),explicit,atol=1e-12,rtol=1e-12)
            weights+=1
        ncheck+=1
    for split in ["Train","Test"]:
        g=augment(pd.read_parquet(HERE/f"{split}.parquet"))
        t=day_table(g);small=t.groupby("person").filter(lambda d:len(d)<=12)
        for _,d in small.groupby("person"):
            assert set(candidates(d))==set(brute(d))
            ncheck+=1
    out=dict(total_timelines=ncheck,synthetic=500,weighted_examples=weights)
    (HERE/"solver_qa.json").write_text(json.dumps(out,indent=2))
    print(out)
if __name__=="__main__":build()
