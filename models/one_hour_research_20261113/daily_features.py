"""Person-day features with no labels, and no teacher probabilities."""
from pathlib import Path
import numpy as np
import pandas as pd
from numba import njit
from envelope import HERE,augment

@njit(cache=False)
def subtract_local(amt,day,total_below):
    n=len(day);out=np.zeros(n);support=np.zeros(n,np.int32)
    left=0;right=0
    for i in range(n):
        while day[left]<day[i]-3:left+=1
        while right<n and day[right]<=day[i]+3:right+=1
        inside=0.
        for j in range(left,right):
            if amt[j]<amt[i]:inside+=1.
            elif amt[j]==amt[i]:inside+=.5
        support[i]=n-(right-left)
        out[i]=(total_below[i]-inside+.5)/(support[i]+1)
    return out,support

def history_percentiles(g,by):
    result=np.empty(len(g));counts=np.empty(len(g),np.int32)
    for _,indices in g.groupby(by,observed=True,sort=False).indices.items():
        vals=g.amt.to_numpy()[indices];ds=g.day.to_numpy()[indices]
        ref=np.sort(vals)
        rank=(np.searchsorted(ref,vals,"left")+np.searchsorted(ref,vals,"right"))/2
        result[indices],counts[indices]=subtract_local(vals,ds,rank)
    return result,counts

def generate(g):
    g=g.sort_values(["person","ts"]).reset_index(drop=True)
    for tag,by in [("own",["person"]),("owncat",["person","category"])]:
        g[tag],cnt=history_percentiles(g,by)
        g[tag+"sup"]=np.log1p(cnt)
        g[tag+"tail"]=np.minimum(g[tag],1-g[tag])
    g["logamt"]=np.log1p(g.amt)
    g["clock"]=g.ts%86400/3600
    g["night"]=g.clock.lt(4)|g.clock.ge(22)
    day=g.groupby(["person","day"],sort=True).agg(n=("ID","size"),lo=("rank","min"),hi=("rank","max"),cats=("rank","nunique"),
        merchants=("merchant","nunique"),minhr=("clock","min"),maxhr=("clock","max"),avghr=("clock","mean"),night=("night","sum"),pm=("pm","sum"),
        amtmin=("logamt","min"),amtmax=("logamt","max"),amtavg=("logamt","mean"),amtstd=("logamt","std"),
        own_min=("own","min"),own_max=("own","max"),own_tail=("owntail","min"),cat_min=("owncat","min"),cat_max=("owncat","max"),
        cat_tail=("owncattail","min"),catsup=("owncatsup","mean"),sup=("ownsup","mean"),
        age=("age","first"),sex=("sex","first"),y=("y","max")).reset_index()
    xx=day.groupby("person")
    day["prev_day_gap"]=xx.day.diff()
    day["next_day_gap"]=-xx.day.diff(-1)
    day["prev_rank_step"]=day.lo-xx.hi.shift()
    day["next_rank_step"]=xx.lo.shift(-1)-day.hi
    day["prev_clock_step"]=day.minhr-xx.maxhr.shift()
    day["next_clock_step"]=xx.minhr.shift(-1)-day.maxhr
    day["prev_n"]=xx.n.shift()
    day["next_n"]=xx.n.shift(-1)
    day["span"]=day.maxhr-day.minhr
    return day

def read(split):
    g=augment(pd.read_parquet(HERE/f"{split}.parquet"))
    raw=pd.read_csv(HERE.parents[1]/f"fraud{split}.csv",usecols=["ID","gender","dob","merchant"])
    g=g.merge(raw,on="ID",validate="one_to_one")
    g["sex"]=g.gender.eq("M").astype(int)
    g["age"]=(pd.to_datetime(g.ts,unit="s")-pd.to_datetime(g.dob,format="mixed")).dt.days/365.25
    return g
if __name__=="__main__":
    for split in ["Train","Test"]:
        g=read(split)
        for axis in (["half","quarter"] if split=="Train" else ["half"]):
            for period,sub in g.groupby(axis):
                d=generate(sub)
                d.to_parquet(HERE/f"daily_{period}.parquet",index=False)
                print(period,len(d),flush=True)

