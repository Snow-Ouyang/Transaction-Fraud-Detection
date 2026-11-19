from pathlib import Path
import json,hashlib
import pandas as pd,numpy as np
from envelope import augment,predictions,HERE

RULES=["short_rule","consensus","map_rule","cost_rule"]
def metrics(frame,flag,base):
    y=frame.y.eq(1)
    a=frame[flag]
    b=frame[base]
    miss=int((~a&y).sum());fp=int((a&~y).sum())
    return dict(score=int(50*y.sum()-150*miss-5*fp),fn=miss,fp=fp,
                added=int((a&~b).sum()),removed=int((~a&b).sum()),
                saved=int((a&~b&y).sum()),lost=int((~a&b&y).sum()),
                delta=int(150*((a&~b&y).sum()-(~a&b&y).sum())+5*((~a&b&~y).sum()-(a&~b&~y).sum())))

def main():
    result={}
    for split in ["Train","Test"]:
        ds=augment(pd.read_parquet(HERE/f"{split}.parquet"))
        for axis in (["half","quarter"] if split=="Train" else ["half"]):
            for period,g in ds.groupby(axis):
                f=predictions(g,axis)
                person=f.drop_duplicates("person")
                r=dict(n=len(f),persons=len(person),no_solution=int(person.feasible.eq(0).sum()),inconsistent_truth=int((~person.truth_feasible).sum()) if split=="Train" else None)
                for k in RULES:
                    r[k]=metrics(f,k,"flag_"+axis) if split=="Train" else dict(added=int((f[k]&~f.flag_half).sum()),removed=int((~f[k]&f.flag_half).sum()))
                result[period]=r
                f[["ID","person","day","y","p","flag_"+axis,"mandatory","possible","prob","feasible","truth_feasible"]+RULES].to_parquet(HERE/f"envelope_{period}.parquet",index=False)
                print(period,r,flush=True)
    (HERE/"envelope_results.json").write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()
