"""Enumerate calendar events whose removal restores the normal person's category/clock trajectory."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit,logsumexp

HERE=Path(__file__).resolve().parent
ORDER="gas_transport grocery_net grocery_pos misc_net misc_pos shopping_net shopping_pos entertainment food_dining health_fitness home kids_pets personal_care travel".split()

def augment(g):
    g=g.copy()
    inferred=g[g.p.lt(.01)].groupby("category",observed=True).ts.median().sort_values().index.tolist()
    assert inferred==ORDER,inferred
    g["rank"]=g.category.astype(str).map(dict(zip(ORDER,range(14))))
    g["pm"]=(g.ts%86400>=43200).astype(int)
    p=g.p.clip(1e-12,1-1e-12)
    g["logit"]=np.log(p/(1-p))
    return g

def day_table(g):
    return g.groupby(["person","day"],sort=True,observed=True).agg(
        n=("ID","size"),lo=("rank","min"),hi=("rank","max"),mn=("pm","min"),mx=("pm","max"),
        total=("logit","sum"),peak=("p","max"),pos=("p",lambda x:0) if False else ("logit","max"),
        y=("y","max")).reset_index()

def candidates(d):
    # Checking adjacent surviving dates is sufficient to prove global monotonicity.
    date=d.day.values
    lo,hi,mn,mx=(d[c].values for c in ["lo","hi","mn","mx"])
    bad=hi-lo>1
    reversal=(hi[:-1]>lo[1:])|(mx[:-1]>mn[1:])
    ok0=not (bad.any() or reversal.any())
    first=np.arange(len(d))
    result=[(-1,-1)] if ok0 else []
    b=np.r_[0,bad.cumsum()]
    r=np.r_[0,reversal.cumsum()]
    for step in range(min(3,len(d))):
        start=first[:len(d)-step]
        end=start+step
        keep=(date[end]-date[start]<=2)
        keep&=(b[start]+b[-1]-b[end+1]==0)
        keep&=(r[np.maximum(start-1,0)]+r[-1]-r[np.minimum(end+1,len(r)-1)]==0)
        mid=(start>0)&(end<len(d)-1)
        j=start[mid]-1; k=end[mid]+1
        keep[mid]&=(hi[j]<=lo[k])&(mx[j]<=mn[k])
        # Fraud day ranges may be broad, but successive dates must respect both orders.
        keep&=(r[end]-r[start]==0)
        result.extend(zip(start[keep].tolist(),end[keep].tolist()))
    return result

def infer(days):
    records=[]
    for person,d in days.groupby("person",sort=False):
        d=d.reset_index(drop=True)
        choices=candidates(d)
        m=len(d)
        lo=np.zeros(m,dtype=bool);hi=np.ones(m,dtype=bool);best=np.zeros(m,dtype=bool);prob=np.full(m,np.nan)
        if choices:
            starts,ends=np.array(choices).T
            cs=np.r_[0,np.cumsum(d.total.values)]
            valid=starts>=0
            sums=np.zeros(len(choices))
            sums[valid]=cs[ends[valid]+1]-cs[starts[valid]]
            w=np.exp(sums-logsumexp(sums))
            bounds=np.zeros(m+1,int);mass=np.zeros(m+1)
            np.add.at(bounds,starts[valid],1);np.add.at(bounds,ends[valid]+1,-1)
            np.add.at(mass,starts[valid],w[valid]);np.add.at(mass,ends[valid]+1,-w[valid])
            membership=bounds.cumsum()[:-1]
            lo=membership==len(choices);hi=membership>0
            prob=np.clip(mass.cumsum()[:-1],0,1)
            s,e=choices[np.argmax(sums)]
            if s>=0:best[s:e+1]=True
        truth=np.flatnonzero(d.y.values==1)
        target=(int(truth[0]),int(truth[-1])) if len(truth) else (-1,-1)
        compatible=target in choices and (not len(truth) or truth[-1]-truth[0]+1==len(truth))
        records.append(pd.DataFrame(dict(person=d.person,day=d.day,mandatory=lo,possible=hi,map=best,prob=prob,
                    feasible=len(choices),truth_feasible=compatible)))
    return pd.concat(records,ignore_index=True)

def predictions(g,axis):
    pred=infer(day_table(g))
    frame=g.merge(pred,on=["person","day"],validate="many_to_one")
    base=frame["flag_"+axis].to_numpy()
    ok=frame.feasible.gt(0)
    frame["consensus"]=np.where(ok,np.where(frame.mandatory,True,np.where(frame.possible,base,False)),base)
    frame["map_rule"]=np.where(ok,frame["map"],base)
    frame["cost_rule"]=np.where(ok,frame.prob.ge(1/31),base)
    gr=frame.groupby("person",sort=False)
    short=gr.day.transform("max").sub(gr.day.transform("min")).le(2)&gr.p.transform("size").ge(3)&gr.p.transform("max").ge(.99)&gr.category.transform("nunique").ge(2)
    frame["short_rule"]=base|short
    return frame
