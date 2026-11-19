import sys, json, numpy as np, pandas as pd
sys.path.insert(0,'/home/claude/repo/structural_model'); import pipeline as P
var=sys.argv[1]
a=P.load('/home/claude/data/fraudTrain.csv','/home/claude/data/test.csv')
a=P.category_density(a)
d=pd.to_datetime(a.ts,unit='s'); a['pm']=(d.dt.hour>=12).astype(int)
for h in [6,24]:
    r=np.zeros(len(a))
    for (c,p),g in a.groupby(['category','pm']):
        ts=np.sort(g.ts.values); v=g.ts.values
        r[g.index]=np.searchsorted(ts,v+h*3600,'right')-np.searchsorted(ts,v-h*3600,'left')-1
    a[f'cdb{h}']=r
a=P.person_counts(a)
if var=='B': a['off']=((a.cd24<50)|(a.cdb24<10)).astype(np.int8)
a=P.basic_features(a); a=P.person_rhythm(a); a=P.episode_features(a)
F=P.FEATURES+(['cdb6','cdb24'] if var in 'AB' else [])
t=a[a.src=='tr']; X=t[F].values.astype(np.float32); y=t.is_fraud.values
m=pd.to_datetime(t.ts,unit='s'); blk=(((m.dt.year-2024)*12+m.dt.month-1)//3).values
oof=np.zeros(len(t))
for b in np.unique(blk):
    tr=blk!=b; oof[~tr]=P.model(F).fit(X[tr],y[tr]).predict_proba(X[~tr])[:,1]
def sc(th): f=oof>=th; return int(P.score(y,f)),int(((~f)&(y==1)).sum()),int((f&(y==0)).sum())
ths=np.unique(np.quantile(oof,np.linspace(0.97,0.9995,600))); s=[sc(h)[0] for h in ths]; i=int(np.argmax(s))
print(var,'@0.01',sc(0.01),'best',s[i],'th',round(ths[i],5),flush=True)
pd.DataFrame({'ID':t.ID.values,'oof':oof}).to_pickle(f'oof_block{var}.pkl')
md=P.model(F).fit(X,y); te=a[a.src=='te']
pd.DataFrame({'ID':te.ID.values,'p':md.predict_proba(te[F].values.astype(np.float32))[:,1]}).to_pickle(f'te_block{var}.pkl')
print(var,'done',flush=True)
