"""Apply locked person-day rules to an ID,p export from the original 36-feature fit."""
import argparse
from evaluate import decide
from replay import HERE, ROOT, np, pd

def apply_export(path, out):
    key = pd.read_pickle(HERE/"Test_keys.pkl").loc[:, ["ID","pid","ts"]]
    champion = pd.read_csv(ROOT/"structural_model/submission_structural36_ready.csv")
    export = pd.read_csv(path, usecols=["ID","p"], float_precision="round_trip")
    if not export.p.between(0,1).all() or not export.ID.is_unique or set(export.ID)!=set(champion.ID):
        raise ValueError("Invalid probabilities or ID coverage")
    g = champion.merge(key,on="ID",validate="one_to_one").merge(export,on="ID",validate="one_to_one")
    decisions = decide(g)
    mismatch = int((decisions["base"]!=g.is_fraud).sum())
    if mismatch:
        raise ValueError(f"Original baseline differs on {mismatch} transactions")
    selected = decisions["both"].astype(int)
    assert np.array_equal(g.ID,champion.ID)
    candidate = g[["ID"]].assign(is_fraud=selected)
    changes = g.loc[selected.ne(g.is_fraud),["ID","is_fraud","p"]].copy()
    changes["new_is_fraud"] = selected.loc[changes.index]
    out.mkdir(exist_ok=True,parents=True)
    changes.to_csv(out/"changed_ids.csv",index=False)
    candidate.to_csv(out/"submission_structural36_day_ready.csv",index=False)
    return len(changes)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("probabilities")
    from pathlib import Path
    parser.add_argument("--out",type=Path,default=HERE/"original_export_result")
    args=parser.parse_args()
    print("Changed rows:",apply_export(args.probabilities,args.out))
