"""Label-free peer/category context and distance-history interactions.
All windows are [t-7days,t); all same-second rows are excluded.
"""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
PEERS=['demographic','job','state','population','hour_band']
GROUPS={p+'_category':[f'cross_{p}_{s}' for s in ['category_share_7d','category_logcount_7d','logamt_deviation_7d','peer_vs_personal_7d']] for p in PEERS}
GROUPS['geographic_habit']=['cross_home_logdistance_excess','cross_home_logdistance_z','cross_trip_logdistance_excess','cross_speed_activity']
ALL=sum(GROUPS.values(),[])
INPUTS=['ID','unix_time','amt','category','customer_key','past_mean_amt','count_1h','home_merchant_km','previous_merchant_km','merchant_speed_kmh','global_category_logmean_7d']+PEERS
ALPHA=20.

def _moments(values,hi):
    valid=np.isfinite(values);x=np.where(valid,values,0.)
    n=np.r_[0,np.cumsum(valid)][hi];s=np.r_[0.,np.cumsum(x)][hi];sq=np.r_[0.,np.cumsum(x*x)][hi]
    mean=np.divide(s,n,out=np.full(len(hi),np.nan),where=n>0)
    var=np.divide(sq,n,out=np.full(len(hi),np.nan),where=n>0)-mean*mean
    return mean,np.sqrt(np.maximum(0,var))

def build(frame):
    assert set(frame.columns)==set(INPUTS),'Only declared label-free inputs accepted'
    d=frame.reset_index(drop=True);t=d.unix_time.to_numpy(dtype='int64');assert np.all(t[1:]>=t[:-1])
    logs=np.log1p(d.amt.to_numpy(dtype=float));global_mean=d.global_category_logmean_7d.to_numpy(dtype=float)
    out=pd.DataFrame(index=d.index,columns=ALL,dtype=float)
    for peer in PEERS:
        parent_n=np.zeros(len(d),dtype='int64')
        for ix in d.groupby(peer,sort=False,observed=True).indices.values():
            tt=t[ix];parent_n[ix]=np.searchsorted(tt,tt,side='left')-np.searchsorted(tt,tt-7*86400,side='left')
        for ix in d.groupby([peer,'category'],sort=False,observed=True).indices.values():
            tt=t[ix];hi=np.searchsorted(tt,tt,side='left');lo=np.searchsorted(tt,tt-7*86400,side='left');n=hi-lo
            cs=np.r_[0.,np.cumsum(logs[ix])];mu=(cs[hi]-cs[lo]+ALPHA*global_mean[ix])/(n+ALPHA)
            out.loc[ix,f'cross_{peer}_category_share_7d']=(n+.5)/(parent_n[ix]+1.)
            out.loc[ix,f'cross_{peer}_category_logcount_7d']=np.log1p(n)
            out.loc[ix,f'cross_{peer}_logamt_deviation_7d']=logs[ix]-mu
            out.loc[ix,f'cross_{peer}_peer_vs_personal_7d']=mu-np.log1p(d.past_mean_amt.to_numpy()[ix])
    home=np.log1p(d.home_merchant_km.to_numpy(dtype=float));trip=np.log1p(d.previous_merchant_km.to_numpy(dtype=float))
    for ix in d.groupby('customer_key',sort=False,observed=True).indices.values():
        tt=t[ix];hi=np.searchsorted(tt,tt,side='left');mean,std=_moments(home[ix],hi);trip_mean,_=_moments(trip[ix],hi)
        out.loc[ix,'cross_home_logdistance_excess']=home[ix]-mean
        out.loc[ix,'cross_home_logdistance_z']=(home[ix]-mean)/(std+.1)
        out.loc[ix,'cross_trip_logdistance_excess']=trip[ix]-trip_mean
    out['cross_speed_activity']=np.log1p(d.merchant_speed_kmh.to_numpy(dtype=float))*np.log1p(d.count_1h.to_numpy(dtype=float))
    assert not np.isinf(out.to_numpy()).any()
    return out

def reference(d,i):
    r=d.iloc[i];past=d.loc[d.unix_time.lt(r.unix_time)];w=past.loc[past.unix_time.ge(r.unix_time-7*86400)];v={}
    for peer in PEERS:
        parent=w.loc[w[peer].eq(r[peer])];joint=parent.loc[parent.category.eq(r.category)];n=len(joint)
        mu=(np.log1p(joint.amt.astype(float)).sum()+ALPHA*float(r.global_category_logmean_7d))/(n+ALPHA)
        v[f'cross_{peer}_category_share_7d']=(n+.5)/(len(parent)+1.)
        v[f'cross_{peer}_category_logcount_7d']=np.log1p(n)
        v[f'cross_{peer}_logamt_deviation_7d']=np.log1p(float(r.amt))-mu
        v[f'cross_{peer}_peer_vs_personal_7d']=mu-np.log1p(float(r.past_mean_amt))
    person=past.loc[past.customer_key.eq(r.customer_key)]
    home=np.log1p(person.home_merchant_km.astype(float)).dropna();trip=np.log1p(person.previous_merchant_km.astype(float)).dropna()
    delta=np.log1p(float(r.home_merchant_km))-home.mean()
    v['cross_home_logdistance_excess']=delta;v['cross_home_logdistance_z']=delta/(home.std(ddof=0)+.1)
    v['cross_trip_logdistance_excess']=np.log1p(float(r.previous_merchant_km))-trip.mean()
    v['cross_speed_activity']=np.log1p(float(r.merchant_speed_kmh))*np.log1p(float(r.count_1h))
    return np.array([v[c] for c in ALL])

def synthetic_audit():
    n=12;d=pd.DataFrame({c:np.ones(n) for c in INPUTS})
    d.ID=np.arange(n);d.unix_time=[0,0,1,100,3600,86400,86400,86401,604800,604800,604801,700000]
    d.customer_key=[1,1,1,2,1,1,1,2,1,1,1,2];d.amt=[10,20,10,40,80,10,30,60,2,900,10,15]
    d.category=['a','b','a','b','a','a','b','b','a','b','a','b']
    for peer in PEERS:d[peer]=['x','x','x','y','x','x','x','y','x','x','x','y']
    d.loc[[0,1],'previous_merchant_km']=np.nan
    # Keep already-computed global/personal inputs fixed: audit the new builder itself.
    out=build(d)
    for i in range(n):np.testing.assert_allclose(out.iloc[i],reference(d,i),rtol=1e-8,atol=1e-7,equal_nan=True)
    np.testing.assert_allclose(build(d.iloc[:8]),out.iloc[:8],rtol=1e-8,atol=1e-7,equal_nan=True)
    order=[1,0,2,3,4,6,5,7,9,8,10,11]
    shuffled=build(d.iloc[order].reset_index(drop=True));np.testing.assert_allclose(shuffled.to_numpy()[np.argsort(order)],out,rtol=1e-8,atol=1e-7,equal_nan=True)
    try:build(d.assign(is_fraud=0))
    except AssertionError:pass
    else:raise AssertionError('Labels accepted by builder')
    return dict(all_passed=True,synthetic_points=n,features=24,checks='Brute force, cold start, same-second exclusion/order, exact7day boundaries, prefix invariance, label whitelist.')

def construct():
    HERE.mkdir(exist_ok=True);(HERE/'qa').mkdir(exist_ok=True)
    sources=[HERE/'feature_builder.py',ROOT/'fraudTrain.csv',ROOT/'models/selected_feature_engineering/feature_cache.pkl',ROOT/'models/new_context/new_features.pkl']
    hashes={str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in sources}
    qa=synthetic_audit()
    base=pd.read_pickle(sources[2]);context=pd.read_pickle(sources[3]);assert np.array_equal(base.ID,context.ID)
    raw=pd.read_csv(ROOT/'fraudTrain.csv',usecols=['ID','dob','gender','job','state','city_pop']).set_index('ID').loc[base.ID]
    d=base[[c for c in INPUTS if c in base.columns]].copy()
    for c in ['home_merchant_km','previous_merchant_km','merchant_speed_kmh','global_category_logmean_7d']:d[c]=context[c].to_numpy()
    birth=pd.to_datetime(raw.dob,format='mixed',errors='raise').to_numpy();age=(base.timestamp.to_numpy()-birth)/np.timedelta64(1,'D')/365.2425
    age=np.where((age>=0)&(age<=120),age,np.nan)
    age_band=pd.Series(pd.cut(age,[-1,25,40,55,70,np.inf],right=False)).astype('string').fillna('__MISSING__')
    gender=raw.gender.astype('string').fillna('__MISSING__').reset_index(drop=True)
    d['demographic']=age_band+'|'+gender
    d['job']=raw.job.astype('string').fillna('__MISSING__').to_numpy()
    d['state']=raw.state.astype('string').fillna('__MISSING__').to_numpy()
    d['population']=pd.Series(pd.cut(raw.city_pop.to_numpy(dtype=float),[-1,2500,50000,250000,np.inf],right=False)).astype('string').fillna('__MISSING__')
    d['hour_band']=(base.hour.astype(int)//6).astype(str)
    d=d[INPUTS];out=build(d)
    rng=np.random.default_rng(7406);ties=np.flatnonzero(d.unix_time.duplicated(False))
    points=np.unique(np.r_[0,1,2,rng.choice(len(d),18,replace=False),ties[:6]])
    for i in points:np.testing.assert_allclose(out.iloc[i],reference(d,int(i)),rtol=1e-8,atol=1e-7,equal_nan=True)
    np.testing.assert_allclose(build(d.iloc[:4000]),out.iloc[:4000],rtol=1e-8,atol=1e-7,equal_nan=True)
    qa.update(real_points=len(points),same_second_points=int(d.unix_time.duplicated(False).iloc[points].sum()),prefix_rows=4000,rows=len(d),hashes=hashes)
    out=out.astype('float32');out.insert(0,'ID',base.ID.to_numpy());out.to_pickle(HERE/'features.pkl')
    qa['feature_cache_sha256']=hashlib.sha256((HERE/'features.pkl').read_bytes()).hexdigest()
    assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest()==h for path,h in hashes.items())
    (HERE/'qa/features.json').write_text(json.dumps(qa,ensure_ascii=False,indent=2),encoding='utf-8')
    print('CROSS_FEATURES_COMPLETE_QA_PASSED',flush=True)

if __name__=='__main__':construct()
