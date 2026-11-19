from run import load, evaluate_window, HERE
import json, pandas as pd
from pathlib import Path
from unittest.mock import patch
import run
t=load("Test")
rows=[]
original=run.matches
def trace(row,ref):
    same=ref[ref.category.eq(row.category)]
    amt=same[same.amt.between(row.amt/1.5,row.amt*1.5)]
    mask=original(row,ref)
    rows.append([ref.day.nunique(),same.day.nunique(),amt.day.nunique(),ref.loc[mask,"day"].nunique()])
    return mask
with patch.object(run,"matches",trace):
    evaluate_window(t)
assert len(rows)==19
counts=(pd.DataFrame(rows,columns=["any","category","category_amount","category_amount_clock"])>=2).sum().to_dict()
print(counts)
(HERE/"test_reference_coverage.json").write_text(json.dumps(counts,indent=2))
