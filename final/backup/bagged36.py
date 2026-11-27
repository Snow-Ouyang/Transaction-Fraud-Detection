"""Backup final submission: bagged 36-feature structural HGB (model only, no hand rules).

Run from the repo root:
    python final/backup/bagged36.py                 # test probabilities + submission (~10 min)
    python final/backup/bagged36.py --cv            # also 6 quarterly OOF folds (~25 more min)
Same features/parameters as structural_model/pipeline.py; 3 fits, each on a random 80% of
training rows (seeds 100-102), averaged in log-odds; threshold 0.01.
Outputs (in final/backup/): submission_bagged36_ready.csv and probabilities/ in the format
read by `final/reproduce.py --refitted-probabilities final/backup/probabilities`.
"""
import argparse, os, sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier as HGB
ROOT=Path(__file__).resolve().parents[2]; HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'structural_model')); import pipeline as P
B,FRAC,THRESHOLD=3,0.8,0.01

def bag(X,y,Xp,F):
    z=np.zeros(len(Xp))
    for s in range(B):
        r=np.random.default_rng(100+s).random(len(y))<FRAC
        p=HGB(**P.PARAMS,categorical_features=[F.index('cat')],random_state=s,early_stopping=False).fit(X[r],y[r]).predict_proba(Xp)[:,1]
        p=np.clip(p,1e-9,1-1e-9); z+=np.log(p/(1-p))
    return 1/(1+np.exp(-z/B))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--cv',action='store_true'); a_=ap.parse_args()
    a=P.load(ROOT/'fraudTrain.csv',ROOT/'fraudTest.csv')
    for step in (P.category_density,P.person_counts,P.basic_features,P.person_rhythm,P.episode_features): a=step(a)
    F=P.FEATURES; t=a[a.src=='tr']; te=a[a.src=='te']
    X=t[F].values.astype(np.float32); y=t.is_fraud.values; Xt=te[F].values.astype(np.float32)
    out=HERE/'probabilities'; out.mkdir(exist_ok=True)
    pt=bag(X,y,Xt,F)
    pd.DataFrame({'ID':te.ID.values,'p':pt}).to_csv(out/'te_abl36_probabilities.csv',index=False,float_format='%.17g')
    sub=pd.DataFrame({'ID':te.ID.values,'is_fraud':(pt>=THRESHOLD).astype(int)})
    order=pd.read_csv(ROOT/'final'/'submission_structural36_ready.csv',usecols=['ID'])   # keep the sample-submission row order
    order.merge(sub,on='ID',how='left').to_csv(HERE/'submission_bagged36_ready.csv',index=False)
    print('test done, flagged',int(sub.is_fraud.sum()),flush=True)
    if a_.cv:
        m=pd.to_datetime(t.ts,unit='s'); blk=(((m.dt.year-2024)*12+m.dt.month-1)//3).values; oof=np.zeros(len(t))
        for b in np.unique(blk):
            v=blk==b; oof[v]=bag(X[~v],y[~v],X[v],F); print('quarter fold',b,'done',flush=True)
        f=oof>=THRESHOLD; print('OOF utility @0.01 =',int(P.score(y,f)),'| perfect',50*int(y.sum()))
        pd.DataFrame({'ID':t.ID.values,'is_fraud':y,'oof_p':oof}).to_csv(out/'oof_abl_G2_offprox_train.csv.gz',index=False,float_format='%.17g')

if __name__=='__main__': main()
