import json
from pathlib import Path
import pandas as pd,numpy as np
from emissions import inputs,kde,decide
from envelope import HERE
from evaluate_envelope import metrics
from priors import models,truth_events

source=HERE.parent/"main_episode_envelope_20261113/experiment.py"
env={"__file__":str(source)}
exec(source.read_text(encoding="utf-8-sig").split('train=previous["load"]')[0],env)
old=env["previous"]
tr=inputs(pd.read_parquet(HERE/"Train.parquet"),"Train")
tr["pid"]=tr.person
tr["export_label"]=tr.y
from evaluate import decide as first_stage
for period,g in tr.groupby("half"):
    p=pd.read_parquet(HERE/f"outer_{period}.parquet").set_index("ID").fresh_p
    tr.loc[g.index,"p"]=g.ID.map(p)
tr["base"]=first_stage(tr)["both"]
tr["logit"]=np.log(tr.p.clip(1e-12,1-1e-12)/(1-tr.p.clip(1e-12,1-1e-12)))
tr["clock"]=tr.ts%86400
results={}
for period,s in tr.groupby("half"):
    g=s.copy();ref=tr[tr.half.ne(period)]
    _,b,removed=env["inspect"](g,ref[ref.y.eq(1)],[])
    g["flag_half"]=b&~g.ID.isin(removed.ID)
    for fold,idx in g.groupby("person_fold").groups.items():
        g.loc[idx,"emission"]=kde(ref[ref.person_fold.ne(fold)],g.loc[idx])
    f=decide(g,"half")
    prior=models(g,truth_events(ref),"half").set_index("ID")
    for k in ["baseprob","duration","joint"]:f[k]=f.ID.map(prior[k])
    from envelope import predictions
    cons=predictions(g,"half").set_index("ID")
    f["prune"]=f.baseprob & (f.flag_half|f.ID.map(cons.mandatory))
    f["consensus"]=f.ID.map(cons.consensus)
    f.to_parquet(HERE/f"fresh_eval_{period}.parquet",index=False)
    results[period]={k:metrics(f,k,"flag_half") for k in ["flag_half","baseprob","duration","joint","prune","consensus","emission_rule"]}
    print(period,results[period],flush=True)
(HERE/"fresh_results.json").write_text(json.dumps(results,indent=2))
