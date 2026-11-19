from pathlib import Path
import json
import pandas as pd,numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import expit
from envelope import HERE,augment,day_table,candidates
from priors import prep,marg
from evaluate_envelope import metrics

N=192
BIN_MAX=9.
def inputs(ds,split):
    raw=pd.read_csv(HERE.parents[1]/f"fraud{split}.csv",usecols=["ID","gender"])
    g=augment(ds).merge(raw,on="ID",validate="one_to_one")
    g["hour"]=(g.ts//3600%24).astype(int)
    g["band"]=np.minimum((np.log1p(g.amt)/BIN_MAX*N).astype(int),N-1)
    g["sex"]=g.gender.eq("M").astype(int)
    g["person_fold"]=(g.person%np.uint64(4)).astype(int)
    return g

def kde(ref,target):
    # Compare probabilities of amount and hour under each class within category.
    # The class/category frequency term is intentionally omitted: support rotates with calendar.
    scores=[]
    for label in [0,1]:
        r=ref[ref.y.eq(label)]
        c=r["rank"].values;sex=r.sex.values;pm=r.pm.values;h=r.hour.values
        ix=(c*2+sex)*2+pm
        hist=np.bincount(ix*N+r.band.values,minlength=56*N).reshape(14,2,2,N)
        hist=gaussian_filter1d(hist.astype(float),sigma=2,axis=3,mode="nearest")
        globalhist=hist.sum(axis=(0,1,2))+.01
        parent=hist.sum(axis=(1,2)) + 30*(globalhist/globalhist.sum())
        parent/=parent.sum(axis=1,keepdims=True)
        prob=hist+30*parent[:,None,None,:]
        prob/=prob.sum(axis=3,keepdims=True)
        hour=np.bincount(c*24+h,minlength=14*24).reshape(14,24).astype(float)
        parenthr=hour.sum(axis=0)+.5
        hour+=24*parenthr/parenthr.sum()
        hour/=hour.sum(axis=1,keepdims=True)
        c=target["rank"].values
        scores.append(np.log(prob[c,target.sex,target.pm,target.band])+np.log(hour[c,target.hour]))
    return np.clip(scores[1]-scores[0],-8,8)

def decide(g,axis):
    q=g.copy()
    q["logit"]=q.logit+.5*q.emission
    output=[]
    for pid,d,opts,_,_,z in prep(q):
        prob=marg(opts,z,len(d))
        output.append(d[["person","day"]].assign(emitprob=prob))
    f=g.merge(pd.concat(output,ignore_index=True),on=["person","day"],validate="many_to_one")
    f["emission_rule"]=f.emitprob.ge(1/31)
    return f

def main():
    tr=inputs(pd.read_parquet(HERE/"Train.parquet"),"Train")
    te=inputs(pd.read_parquet(HERE/"Test.parquet"),"Test")
    result={}
    for axis,ds in [("half",tr),("quarter",tr),("half",te)]:
        for period,g in ds.groupby(axis):
            g=g.copy()
            if ds is tr:
                for fold,idx in g.groupby("person_fold").groups.items():
                    ref=tr[tr[axis].ne(period)&tr.person_fold.ne(fold)]
                    g.loc[idx,"emission"]=kde(ref,g.loc[idx])
            else:
                g["emission"]=kde(tr,g)
            assert np.isfinite(g.emission).all()
            f=decide(g,axis)
            anchor=pd.read_parquet(HERE/f"envelope_{period}.parquet",columns=["ID","cost_rule"]).set_index("ID")
            f["cost_rule"]=f.ID.map(anchor.cost_rule)
            res=metrics(f,"emission_rule","flag_"+axis) if ds is tr else dict(added=int((f.emission_rule&~f.flag_half).sum()),removed=int((~f.emission_rule&f.flag_half).sum()))
            res["vs_cost_rows"]=int((f.emission_rule!=f.cost_rule).sum())
            result[period]=res
            f[["ID","person","day","p","y","flag_"+axis,"emission","emitprob","emission_rule","cost_rule"]].to_parquet(HERE/f"emissions_{period}.parquet",index=False)
            print(period,res,flush=True)
    (HERE/"emission_results.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()
