import os
os.environ.update(OMP_NUM_THREADS="3",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import json
import pandas as pd,numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from priors import prep,marg
from envelope import HERE,augment
from evaluate_envelope import metrics

def day_model(ref,target):
    features=[c for c in ref if c not in ["person","day","y","period","fold"]]
    model=HistGradientBoostingClassifier(max_iter=160,min_samples_leaf=30,max_leaf_nodes=15,l2_regularization=10.,learning_rate=.06,random_state=42,early_stopping=False)
    model.fit(ref[features],ref.y)
    p=np.clip(model.predict_proba(target[features])[:,1],1e-10,1-1e-10)
    rate=ref.y.mean()
    return np.clip(np.log(p/(1-p))-np.log(rate/(1-rate)),-8,8)

def infer(g,evidence):
    frame=[]
    for pid,d,opts,_,ns,z in prep(g):
        ev=evidence.loc[pid].loc[d.day].values
        cs=np.r_[0,ev.cumsum()]
        s,e=opts.T
        add=np.zeros(len(opts));valid=s>=0;add[valid]=cs[e[valid]+1]-cs[s[valid]]
        raw=marg(opts,z+.5*add,len(d))
        # Prior odds that a day is fraud in training are removed in LR. Normalize interval-vs-empty prior separately.
        z_only=add.copy()
        if (~valid).any():
            z_only[valid]-=np.log(max(1,valid.sum()))
        alone=marg(opts,z_only,len(d))
        frame.append(d[["person","day"]].assign(dailyprob=raw,aloneprob=alone))
    f=g.merge(pd.concat(frame,ignore_index=True),on=["person","day"],validate="many_to_one")
    f["daily_rule"]=f.dailyprob.ge(1/31);f["alone_rule"]=f.aloneprob.ge(1/31)
    return f

def main():
    tr=augment(pd.read_parquet(HERE/"Train.parquet"));te=augment(pd.read_parquet(HERE/"Test.parquet"))
    result={}
    for axis in ["half","quarter"]:
        periods=sorted(tr[axis].unique())
        days=pd.concat([pd.read_parquet(HERE/f"daily_{p}.parquet").assign(period=p) for p in periods],ignore_index=True)
        days["fold"]=(days.person%np.uint64(4)).astype(int)
        for p in periods+(["2025H2"] if axis=="half" else []):
            sub=days[days.period==p].copy() if p!="2025H2" else pd.read_parquet(HERE/f"daily_{p}.parquet")
            path=HERE/f"daily_evidence_{p}.parquet"
            if path.exists():pred=pd.read_parquet(path)
            else:
                if p=="2025H2":sub["evidence"]=day_model(days,sub)
                else:
                    for k,v in sub.groupby("fold"):
                        sub.loc[v.index,"evidence"]=day_model(days[(days.period!=p)&(days.fold!=k)],v)
                pred=sub[["person","day","evidence"]]
                pred.to_parquet(path,index=False)
            f=infer(tr[tr[axis].eq(p)] if p!="2025H2" else te,pred.set_index(["person","day"]).evidence)
            res={k:metrics(f,k,"flag_"+axis) if p!="2025H2" else {"added":int((f[k]&~f.flag_half).sum()),"removed":int((~f[k]&f.flag_half).sum())} for k in ["daily_rule","alone_rule"]}
            result[p]=res
            f[["ID","person","day","y","flag_"+axis,"daily_rule","alone_rule","dailyprob","aloneprob"]].to_parquet(HERE/f"daily_predictions_{p}.parquet",index=False)
            print(p,res,flush=True)
    (HERE/"daily_results.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()
