"""Export only audited differences against the user-reported public champion."""
from pathlib import Path
import json,hashlib
import pandas as pd
import numpy as np
from envelope import HERE
ROOT=HERE.parents[1]
DEST=ROOT/"outputs/submission_trajectory_20261113"
def save(name,frame,rule):
    champion=pd.read_csv(ROOT/"outputs/submission_main_episode_envelope_20261113/submission_full_ready.csv")
    assert champion.ID.is_unique and frame.ID.is_unique and len(frame)==469843 and set(champion.ID)==set(frame.ID)
    aligned=frame.set_index("ID").loc[champion.ID]
    assert np.array_equal(champion.is_fraud,aligned.flag_half)
    new=champion.assign(is_fraud=aligned[rule].astype(int).values)
    DEST.mkdir(exist_ok=True)
    path=DEST/f"submission_{name}_ready.csv"
    new.to_csv(path,index=False)
    pd.testing.assert_frame_equal(new,pd.read_csv(path))
    changes=new[new.is_fraud.ne(champion.is_fraud)].assign(previous=champion.is_fraud)
    changes.to_csv(DEST/f"changes_{name}.csv",index=False)
    return dict(rows=len(new),positive=int(new.is_fraud.sum()),added=int(changes.is_fraud.sum()),removed=int((changes.is_fraud==0).sum()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
if __name__=="__main__":
    test=pd.read_parquet(HERE/"envelope_2025H2.parquet")
    print(save("trajectory_cost",test,"cost_rule"))
