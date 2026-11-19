import pandas as pd, numpy as np, json
from sklearn.ensemble import HistGradientBoostingClassifier as H
ORDER="gas_transport grocery_net grocery_pos misc_net misc_pos shopping_net shopping_pos entertainment food_dining health_fitness home kids_pets personal_care travel".split()
a=pd.read_pickle('feat2.pkl')
tri=(a.src=='tr').values; p=np.full(len(a),np.nan)
p[tri]=np.load('oof_abl_G2_offprox.npy')
pt=pd.read_pickle('te_abl36.pkl').set_index('ID').p; p[~tri]=a.loc[~tri,'ID'].map(pt).values
a['p']=p; a['lp']=np.log(np.clip(p,1e-9,1-1e-9)/(1-np.clip(p,1e-9,1-1e-9)))
a['rank']=a.category.map({c:i for i,c in enumerate(ORDER)}); a['pm']=((a.ts%86400)>=43200).astype(int); a['day']=a.ts//86400
N=len(a); K=['n_day','maxlp_day','nhi_day','rk_lo_day','rk_hi_day','pm_mix_day','prev_hi','prev_pm','next_lo','next_pm','gap_prev_nd','gap_next_nd','viol_prev','viol_next','day_viol','mc_dist','mc_span_if','mc_n','mc_member','n_hi_person']
C={k:np.full(N,np.nan) for k in K}
for pid,g in a.groupby('pid',sort=False):
    g=g.sort_values('ts'); idx=g.index.values; ts=g.ts.values; day=g.day.values; rk=g['rank'].values; pm=g.pm.values; pp=g.p.values; lp=g.lp.values
    ud,inv=np.unique(day,return_inverse=True); nd=len(ud)
    nday=np.bincount(inv); mx=np.full(nd,-99.); np.maximum.at(mx,inv,lp); nhi=np.bincount(inv,weights=(pp>=.5))
    lo=np.full(nd,99); np.minimum.at(lo,inv,rk); hi=np.full(nd,-1); np.maximum.at(hi,inv,rk)
    pmn=np.full(nd,9); np.minimum.at(pmn,inv,pm); pmx=np.full(nd,-1); np.maximum.at(pmx,inv,pm)
    C['n_day'][idx]=nday[inv]; C['maxlp_day'][idx]=mx[inv]; C['nhi_day'][idx]=nhi[inv]; C['rk_lo_day'][idx]=lo[inv]; C['rk_hi_day'][idx]=hi[inv]; C['pm_mix_day'][idx]=(pmx>pmn)[inv]
    # "normal days": every row p<0.01; their rank/pm envelope
    pmax_day=np.full(nd,0.); np.maximum.at(pmax_day,inv,pp); normal=pmax_day<0.01
    nidx=np.where(normal)[0]
    if len(nidx)==0: nidx=np.array([-10**6])
    j=np.searchsorted(nidx,np.arange(nd),'left')   # first normal day >= d
    prv=np.where((j>0)&(nidx[0]>=0),nidx[np.maximum(j-1,0)],-1)
    # previous normal day strictly before d
    jn=np.searchsorted(nidx,np.arange(nd),'right'); nxt=np.where((jn<len(nidx))&(nidx[0]>=0),nidx[np.minimum(jn,len(nidx)-1)],-1)
    pv=prv[inv]; nx=nxt[inv]
    ph=np.where(pv>=0,hi[np.maximum(pv,0)],-1); ppm=np.where(pv>=0,pmx[np.maximum(pv,0)],0)
    nl=np.where(nx>=0,lo[np.maximum(nx,0)],99); npm=np.where(nx>=0,pmn[np.maximum(nx,0)],1)
    C['prev_hi'][idx]=ph; C['prev_pm'][idx]=ppm; C['next_lo'][idx]=nl; C['next_pm'][idx]=npm
    C['gap_prev_nd'][idx]=np.where(pv>=0,day-ud[np.maximum(pv,0)],99); C['gap_next_nd'][idx]=np.where(nx>=0,ud[np.maximum(nx,0)]-day,99)
    C['viol_prev'][idx]=(rk<ph)|(pm<ppm); C['viol_next'][idx]=(rk>nl)|(pm>npm)
    C['day_viol'][idx]=((hi-lo)>1)[inv]
    # main cluster of p>=.5 rows
    h=pp>=.5; C['n_hi_person'][idx]=h.sum()
    if h.any():
        ht=ts[h]; cid=np.cumsum(np.r_[True,np.diff(ht)>72*3600])-1; sm=np.bincount(cid,weights=pp[h]); m=sm.argmax()
        s,e=ht[cid==m].min(),ht[cid==m].max()
        C['mc_dist'][idx]=np.where(ts<s,s-ts,np.where(ts>e,ts-e,0))/3600
        C['mc_span_if'][idx]=(np.maximum(e,ts)-np.minimum(s,ts))/3600; C['mc_n'][idx]=(cid==m).sum()
        C['mc_member'][idx]=(ts>=s)&(ts<=e)
for k,v in C.items(): a[k]=v.astype(float)
F=['lp','off','hour','logamt','amt_pc_dev','ep_in']+K
t=a[tri].copy(); te=a[~tri].copy(); y=t.is_fraud.values
half=np.where(t.ts<pd.Timestamp('2024-07-01').timestamp(),0,np.where(t.ts<pd.Timestamp('2025-01-01').timestamp(),1,2))
X=t[F].values.astype(np.float32)
P=dict(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,min_samples_leaf=50,l2_regularization=1.0,random_state=0,early_stopping=False)
oof=np.zeros(len(t))
for hv in range(3):
    m=half!=hv; oof[~m]=H(**P).fit(X[m],y[m]).predict_proba(X[~m])[:,1]
def stat(f):
    return dict(score=int(50*(f&(y==1)).sum()-100*((~f)&(y==1)).sum()-5*(f&(y==0)).sum()),FN=int(((~f)&(y==1)).sum()),FP=int((f&(y==0)).sum()))
base=t.p.values>=0.01
print('base36 @.01',stat(base))
for th in [0.01,0.03,0.05,0.1,0.2,0.3,0.5]:
    f=oof>=th; s=stat(f); s['per_half']=[stat(f&(half==h)|False)['FP'] for h in range(3)]; print('unified',th,s)
print('Codex trajectory (reported): FN 0, FP 14 -> score',50*y.sum()-70)
np.save('oof_unified.npy',oof)
md=H(**P).fit(X,y); te['pu']=md.predict_proba(te[F].values.astype(np.float32))[:,1]
te[['ID','pu','p']].to_pickle('te_unified.pkl'); print('done')
