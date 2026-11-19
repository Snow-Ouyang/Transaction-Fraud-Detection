import pandas as pd,numpy as np
from pathlib import Path
from envelope import HERE,augment
def audit():
    g=augment(pd.read_parquet(HERE/'Train.parquet'))
    symbols=g['rank'].values+14*g.pm.values
    g['symbol']=symbols
    for label,s in g.groupby('y'):
        day=s.groupby(['person','day']).agg(mi=('symbol','min'),ma=('symbol','max'),nr=('symbol','nunique'),nm=('ID','size'),catmin=('rank','min'),catmax=('rank','max'),pmmin=('pm','min'),pmmax=('pm','max')).reset_index()
        distinct=day.groupby(['mi','ma','nr']).size().sort_values(ascending=False)
        print('class',label,'patterns',len(distinct),'#rare',int(distinct[distinct<3].sum()))
        conflict=(day.groupby('person').ma.transform(lambda z:z.cummax().shift())>day.mi)
        print('symbol monotonic conflicts',conflict.sum())
        mix=day[day.pmmax!=day.pmmin]
        print('mixed half-day rank width counts',(mix.catmax-mix.catmin).value_counts().to_dict())
        print('mixed half-day categories',mix.groupby(['catmin','catmax']).size().head(40).to_dict())
        # For a person, same category in morning/evening? Does it cross once, is there a cat-specific map by sex?
    n=g[g.y==0].copy()
    am=n[n.pm==0].groupby('person')['rank'].max()
    pm=n[n.pm==1].groupby('person')['rank'].min()
    print('switch symbols',pd.crosstab(am,pm).to_string())
    n['week']=n.day//7
    print('within-day category mixtures',n.groupby(['person','day']).agg(n=('rank','nunique'),min=('rank','min'),max=('rank','max')).groupby(['min','max']).size().to_string())
if __name__=='__main__':audit()
